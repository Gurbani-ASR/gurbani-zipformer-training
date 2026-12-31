"""Second listen for the kirtan sets: decode each recording in 30 s windows that ignore the cuts (v3 model, CTC),
then flag good clips where a sung heading/jaikara is missing from the label or a cut falls inside a sung word.
usage: second_listen.py SET_DIR OUT.jsonl   (one line per flagged good clip: file, row, video_id, start_s, flags)"""
import sys, os, io, glob, json, re, difflib, unicodedata, collections, numpy as np, pyarrow.parquet as pq, soundfile as sf, torch
from concurrent.futures import ThreadPoolExecutor
import nemo.collections.asr as nemo_asr
SR = 16000; W, HOP = 30, 20
src, outp = sys.argv[1:3]
m = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(os.environ.get("MODEL", "/data/models/v3-pa.nemo"), map_location="cuda"); m.eval()
V = m.tokenizer.vocab_size; toks = m.tokenizer.ids_to_tokens(list(range(V))); FR = 0.04

def sk(s): return "".join(c for c in unicodedata.normalize("NFD", s) if "ਕ" <= c <= "ਹ" or c in "ੜਅੲੳ")
def close(a, b, th=0.6): return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= th
HEAD = re.compile(r"ਮਹਲਾ|ਮਹਲ|ਸਲੋਕ|ਸਲੋ$|ਪਉੜੀ|ਛੰਤ|ਪਹਿਲਾ|ਪਲਾ$|ਚਥਾ|ਚੌਥਾ|ਦੂਜਾ|ਤੀਜਾ|ਪੰਜਵਾ")

def words_of(x):
    """greedy CTC words with times over 30 s windows; the middle 20 s of each window is kept"""
    T = len(x) / SR; starts = np.arange(0, max(T - 5, 0.1), HOP); out = []
    for b0 in range(0, len(starts), 16):
        ss = starts[b0:b0 + 16]
        segs = [x[int(a * SR): int((a + W) * SR)] for a in ss]
        L = torch.tensor([len(s) for s in segs]); X = torch.zeros(len(segs), int(L.max()))
        for i, s in enumerate(segs): X[i, :len(s)] = torch.from_numpy(s)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            enc, el = m.forward(input_signal=X.cuda(), input_signal_length=L.cuda())
            ids = m.ctc_decoder(encoder_output=enc).argmax(-1).cpu().numpy(); el = el.cpu().numpy()
        for a, row, n in zip(ss, ids, el):
            cur, st, en, prev, ws = "", 0.0, 0.0, -1, []
            for f in range(int(n)):
                i = int(row[f])
                if i != prev and i != V:
                    t = toks[i]
                    if t.startswith("▁"):
                        if cur: ws.append((cur, st, en))
                        cur, st = t[1:], f * FR
                    else:
                        if not cur: st = f * FR
                        cur += t
                    en = (f + 1) * FR
                prev = i
            if cur: ws.append((cur, st, en))
            for t, s, e in ws:
                mid = (s + e) / 2
                if (a == 0 or mid >= 5) and (mid < 25 or a + W >= T):
                    out.append((t, a + s, a + e))
    out.sort(key=lambda w: w[1]); return out

def dec(b):
    y, sr = sf.read(io.BytesIO(b), dtype="float32"); return y.mean(1) if y.ndim > 1 else y

def do_video(vid, rows, fo, st):
    rows.sort(key=lambda r: r["start_s"]); t0 = rows[0]["start_s"]; n = int((max(r["end_s"] for r in rows) - t0) * SR) + SR
    x = np.zeros(n, np.float32)
    with ThreadPoolExecutor(4) as ex:
        for r, y in zip(rows, ex.map(dec, [r["audio"] for r in rows])):
            i = int(round((r["start_s"] - t0) * SR)); x[i:i + len(y)] = y[: n - i]
    words = [(t, t0 + s, t0 + e) for t, s, e in words_of(x)]
    for p, r in enumerate(rows):
        st["clips"] += 1
        if r["status"] != "good": continue
        st["good"] += 1; st["good_h"] += r["duration_s"] / 3600
        s, e = r["start_s"], r["end_s"]; lab = r["text"].split()
        ins = [w[0] for w in words if s + 0.3 <= (w[1] + w[2]) / 2 < e - 0.3]
        heads = [h for h in ins if HEAD.search(h) and not any(close(sk(h), sk(y)) for y in lab)]
        cut = []
        for w in words:
            if w[2] < s - 1 or w[1] > e + 1 or len(sk(w[0])) < 2: continue
            for edge, nb in ((s, rows[p - 1] if p else None), (e, rows[p + 1] if p + 1 < len(rows) else None)):
                if w[1] < edge - 0.3 and edge + 0.3 < w[2]:
                    nl = nb["text"].split() if nb is not None and abs((nb["end_s"] if edge == s else nb["start_s"]) - edge) < 0.05 else []
                    a, b = (nl[-1:], lab[:1]) if edge == s else (lab[-1:], nl[:1])
                    if a and b and close(sk(w[0]), sk(a[0]) + sk(b[0]), 0.75): continue
                    cut.append(w[0])
        if heads or cut:
            k = "heading" if heads else "cut"; st[k] += 1; st["flag_h"] += r["duration_s"] / 3600
            fo.write(json.dumps(dict(file=r["file"], row=r["row"], video_id=vid, start_s=s, duration=r["duration_s"], heads=heads, cut=cut, text=r["text"]), ensure_ascii=False) + "\n")
    fo.flush()

st = collections.Counter(); pend = {}; fo = open(outp, "w"); files = sorted(glob.glob(src + "/data/*.parquet"))[int(os.environ.get("A", 0)):int(os.environ.get("B", 10**6))]
for fi, f in enumerate(files):
    t = pq.read_table(f, columns=["video_id", "audio", "text", "status", "start_s", "end_s", "duration_s"]).to_pylist(); base = os.path.basename(f)[:-8]; seen = set()
    for i, r in enumerate(t):
        r["audio"] = r["audio"]["bytes"]; r["file"] = base; r["row"] = i + 1; pend.setdefault(r["video_id"], []).append(r); seen.add(r["video_id"])
    for vid in [v for v in pend if v not in seen or fi == len(files) - 1]:
        do_video(vid, pend.pop(vid), fo, st)
    print(fi + 1, len(files), dict((k, round(v, 2)) for k, v in st.items()), flush=True)
print("SECOND_LISTEN_DONE", json.dumps({k: round(v, 2) for k, v in st.items()}))
