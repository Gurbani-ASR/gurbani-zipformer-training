"""Plan step 1: split good kirtan clips over 30 s into 6-25 s pieces at word gaps, using v5.

For each long clip: v5 (int8 ONNX, raw audio in) hears it in 25 s windows with 2.5 s of audio on each side
(v5 never trained on clips over 30 s), the clip's own label is force-aligned to the CTC output (Viterbi), and the
clip is cut between words, preferring the widest gap. Every piece keeps its label words, so no text is guessed.

Each piece is written with two checks so a threshold can be chosen afterwards:
  cer      character error of v5's own greedy decode of the piece against the piece's label (spaces ignored)
  align_lp mean log-probability of the forced path inside the piece (higher = the label fits the audio better)

usage: python zf_split_long.py LONG_CLIPS.jsonl SETS_DIR MODEL.onnx TOKENIZER.model OUT.jsonl [WORKERS] [LIMIT]
"""
import collections
import io
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch  # noqa: F401  (loads the CUDA/cuDNN libraries onnxruntime-gpu needs)
import onnxruntime as ort
import pyarrow.parquet as pq
import sentencepiece as spm
import soundfile as sf
from scipy.signal import resample_poly

LONG, SETS, MODEL, TOK, OUT = sys.argv[1:6]
WORKERS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
LIMIT = int(sys.argv[7]) if len(sys.argv) > 7 else 0
REPO = {"kirtan-v3": "gurbani-kirtan-v3", "kirtan-v2": "gurbani-kirtan-v2",
        "kirtan-v4s": "gurbani-kirtan-v4-sgpc", "kirtan-v4m": "gurbani-kirtan-v4-mixed"}
SR, BLANK = 16000, 256
WIN, CTX = 25.0, 2.5
MIN_S, MAX_S, PAD = 6.0, 25.0, 0.25

_sess = _sp = None


def init():
    global _sess, _sp
    o = ort.SessionOptions()
    o.intra_op_num_threads = max(1, (os.cpu_count() or 8) // WORKERS)
    prov = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}), "CPUExecutionProvider"] if os.environ.get("ZF_GPU") else ["CPUExecutionProvider"]
    _sess = ort.InferenceSession(MODEL, o, providers=prov)
    _sp = spm.SentencePieceProcessor(model_file=TOK)


def load(ab: bytes) -> np.ndarray:
    a, sr = sf.read(io.BytesIO(ab), dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a


def logprobs(a: np.ndarray):
    """[T, 257] log-probs on one time grid for the whole clip, from 25 s windows with 2.5 s context each side."""
    dur = a.size / SR
    frames, times = [], []
    t = 0.0
    while t < dur:
        s0, s1 = max(0.0, t - CTX), min(dur, t + WIN + CTX)
        seg = a[int(s0 * SR): int(s1 * SR)]
        lp, n = _sess.run(None, {"audio": seg[None], "audio_len": np.array([seg.size], np.int64)})
        lp = lp[0][: int(n[0])]
        step = (s1 - s0) / max(1, lp.shape[0])
        ft = s0 + (np.arange(lp.shape[0]) + 0.5) * step
        keep = (ft >= t) & (ft < min(dur, t + WIN))
        frames.append(lp[keep])
        times.append(ft[keep])
        t += WIN
    return np.concatenate(frames), np.concatenate(times), step


def viterbi(lp: np.ndarray, y: list[int]):
    """CTC forced alignment: for each frame, the index of the label token it belongs to (-1 = blank)."""
    T, S = lp.shape[0], len(y)
    ext = np.full(2 * S + 1, BLANK)
    ext[1::2] = y
    L = ext.size
    if T < S:
        return None, None
    em = lp[:, ext]                                       # [T, L]
    skip = np.zeros(L, bool)
    skip[3::2] = ext[3::2] != ext[1:-2:2]
    NEG = -1e30
    dp = np.full(L, NEG)
    dp[0], dp[1] = em[0, 0], em[0, 1]
    back = np.zeros((T, L), np.int8)
    for t in range(1, T):
        a = dp
        b = np.concatenate([[NEG], dp[:-1]])
        c = np.where(skip, np.concatenate([[NEG, NEG], dp[:-2]]), NEG)
        stack = np.stack([a, b, c])
        arg = stack.argmax(0)
        dp = stack[arg, np.arange(L)] + em[t]
        back[t] = arg
    l = L - 1 if dp[L - 1] >= dp[L - 2] else L - 2
    path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = l
        l -= int(back[t, l])
    score = em[np.arange(T), path]
    tok = np.where(path % 2 == 1, path // 2, -1)
    return tok, score


def edit(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def greedy(lp_rows: np.ndarray) -> str:
    ids, last = [], -1
    for k in lp_rows.argmax(1):
        if k != last and k != BLANK:
            ids.append(int(k))
        last = k
    return _sp.decode(ids)


def split_clip(rec: dict, a: np.ndarray) -> list[dict]:
    lp, ft, step = logprobs(a)
    dur = a.size / SR
    y = _sp.encode(rec["text"])
    if not y or 0 in y:
        return []
    tok, score = viterbi(lp, y)
    if tok is None:
        return []
    pieces = _sp.id_to_piece(y)
    word_of = np.cumsum([p.startswith("▁") for p in pieces]) - 1
    words = rec["text"].split()
    if word_of[-1] + 1 != len(words):
        return []
    w_start = np.full(len(words), np.inf)
    w_end = np.full(len(words), -np.inf)
    for f in np.nonzero(tok >= 0)[0]:
        w = word_of[tok[f]]
        w_start[w] = min(w_start[w], ft[f] - step / 2)
        w_end[w] = max(w_end[w], ft[f] + step / 2)
    if not np.isfinite(w_start).all():
        return []
    out, i, n = [], 0, len(words)
    begin = max(0.0, w_start[0] - PAD)
    while i < n:
        best = None
        for j in range(i, n - 1):                         # cut between word j and j+1
            cut = (w_end[j] + w_start[j + 1]) / 2
            length = cut - begin
            if length > MAX_S:
                break
            if length >= MIN_S:
                gap = w_start[j + 1] - w_end[j]
                if best is None or gap > best[0] + 1e-6 or (abs(gap - best[0]) < 1e-6 and j > best[1]):
                    best = (gap, j, cut)
        end_all = min(dur, w_end[n - 1] + PAD)
        if end_all - begin <= MAX_S + 5.0:                # the rest fits in one piece (up to 30 s)
            j, cut = n - 1, end_all
        elif best is None:
            break                                         # one word or alaap longer than 25 s: drop the rest
        else:
            _, j, cut = best
        m = (ft >= begin) & (ft < cut)
        ref = "".join(words[i: j + 1])
        hyp = greedy(lp[m]).replace(" ", "")
        out.append(dict(source=rec["audio_filepath"], set=rec["set"], file=rec["file"], row=rec["row"],
                        video_id=rec["video_id"], offset=round(begin, 3), duration=round(cut - begin, 3),
                        text=" ".join(words[i: j + 1]), cer=round(edit(ref, hyp) / max(1, len(ref)), 3),
                        align_lp=round(float(score[m & (tok >= 0)].mean()) if (m & (tok >= 0)).any() else -99.0, 3),
                        gap_after=round(float(w_start[j + 1] - w_end[j]), 3) if j + 1 < n else None))
        i, begin = j + 1, cut
    return out


def do_file(job):
    (s, f), want = job
    path = f"{SETS}/{REPO[s]}/data/{f}.parquet"
    res, i = [], 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=50, columns=["audio"]):
        for r in b.to_pylist():
            i += 1
            if i in want:
                rec = want[i]
                try:
                    res += [dict(p, source_duration=rec["duration"]) for p in split_clip(rec, load(r["audio"]["bytes"]))]
                except Exception as e:  # noqa: BLE001
                    res.append(dict(source=rec["audio_filepath"], error=str(e)[:200]))
    return len(want), res


if __name__ == "__main__":
    by = collections.defaultdict(dict)
    rows = [json.loads(x) for x in open(LONG)]
    if LIMIT:
        rows = rows[:LIMIT]
    for r in rows:
        by[(r["set"], r["file"])][r["row"]] = r
    done = 0
    with Pool(WORKERS, initializer=init) as p, open(OUT, "w") as fo:
        for n, res in p.imap_unordered(do_file, list(by.items())):
            for x in res:
                fo.write(json.dumps(x, ensure_ascii=False) + "\n")
            done += n
            fo.flush()
            print(f"clips {done}/{len(rows)}", flush=True)
    print("SPLIT_DONE")
