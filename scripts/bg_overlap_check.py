"""Does baniguru/speech_data_recordings contain any of our dev/test recordings?

Kirtan in baniguru has no line IDs or YouTube IDs, so the check is by content:
1. Text: for each dev/test recording, the share of its word 3-grams found in each baniguru recording.
   The same shabad sung by someone else also scores high here, so text only picks candidates.
2. Audio: for the top candidates, clips whose text matches a baniguru section are compared on the sound itself
   (80-band log-mel, each band normalised, best correlation over a sliding offset). The same recording gives
   a high correlation (about 0.6 and up); a different performance of the same words stays low (about 0.2).

usage: python bg_overlap_check.py REPO_DIR OUT_JSON PARQUET [PARQUET ...]
"""
import collections
import glob
import io
import json
import os
import random
import sys
import unicodedata

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from lhotse import Fbank, FbankConfig
from scipy.signal import resample_poly

REPO, OUT, PARQ = sys.argv[1], sys.argv[2], sys.argv[3:]
V1 = set("ਾਿਰੁਹਨਸਮਤਗਕੇੀਵਪਜਆੂਲਦੈੋਬੰਭਖਇਉਣਅਧ੍ਚਈਟਏਡਥਐਛਘੜਓਂਠਫਝੑਊਢਯ਼ੱੵੌੴਞਃਙਔੲੳ ")
NUKTA = {c: unicodedata.normalize("NFD", c) for c in "ਸ਼ਖ਼ਗ਼ਜ਼ਫ਼ਲ਼"}
FB = Fbank(FbankConfig(num_mel_bins=80))
torch.set_num_threads(4)


def words(t):
    for k, v in NUKTA.items():
        t = t.replace(k, v)
    return "".join(ch if ch in V1 else " " for ch in t).split()


def grams(w, n=3):
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def to16k(a, sr):
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr == 16000:
        return a.astype(np.float32)
    g = np.gcd(sr, 16000)
    return resample_poly(a, 16000 // g, sr // g).astype(np.float32)


def mel(a):
    m = FB.extract(a, 16000)
    return (m - m.mean(0)) / (m.std(0) + 1e-5)


def best_corr(q, ref):
    """Highest mean per-frame correlation of q slid along ref (both band-normalised log-mel)."""
    if ref.shape[0] < q.shape[0]:
        q, ref = ref, q
    n = q.shape[0]
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-5)
    rn = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + 1e-5)
    best = -1.0
    for off in range(0, ref.shape[0] - n + 1, 2):
        best = max(best, float((qn * rn[off:off + n]).sum(1).mean()))
    return best


# dev/test clips, grouped by recording
tests = collections.defaultdict(list)
for f in PARQ:
    split = os.path.basename(f).split("-")[0]
    cols = [c for c in pq.ParquetFile(f).schema_arrow.names if c != "audio"]
    for i, r in enumerate(pq.read_table(f, columns=cols).to_pylist()):
        tests[(split, r.get("domain", "kirtan"), r["video_id"])].append((f, i, words(r["text"])))

# baniguru recordings
bg = {}
for js in glob.glob(f"{REPO}/**/aligned_transcript.json", recursive=True):
    d = json.load(open(js, encoding="utf-8"))
    secs = [(float(s["start_time"]), float(s["end_time"]), words(s.get("transcript") or "")) for s in d["sections"]]
    g = set()
    for _, _, w in secs:
        g |= grams(w)
    bg[os.path.relpath(os.path.dirname(js), REPO)] = (os.path.join(os.path.dirname(js), d["audio_file"]), secs, g)
print("test recordings", len(tests), "baniguru recordings", len(bg), flush=True)

tables, report = {}, []
for key, clips in sorted(tests.items()):
    tg = set()
    for _, _, w in clips:
        tg |= grams(w)
    scored = sorted(((len(tg & g) / max(1, len(tg)), rel) for rel, (_, _, g) in bg.items()), reverse=True)[:5]
    entry = {"split": key[0], "domain": key[1], "video_id": key[2], "clips": len(clips), "candidates": []}
    for frac, rel in scored[:3]:
        cand = {"baniguru": rel, "text_overlap": round(frac, 3), "audio": []}
        if frac >= 0.15:
            mp3, secs, _ = bg[rel]
            fh = sf.SoundFile(mp3)
            rng = random.Random(0)
            pool = [c for c in clips if len(c[2]) >= 3]
            rng.shuffle(pool)
            for f, i, w in pool:
                if len(cand["audio"]) >= 6:
                    break
                ws = set(w)
                st, en, sw = max(secs, key=lambda s: len(ws & set(s[2])) / max(1, len(ws | set(s[2]))))
                if len(ws & set(sw)) / max(1, len(ws | set(sw))) < 0.5:
                    continue
                if f not in tables:
                    tables[f] = pq.read_table(f, columns=["audio"])
                ab = tables[f].column("audio")[i].as_py()["bytes"]
                x, xsr = sf.read(io.BytesIO(ab), dtype="float32", always_2d=True)
                q = mel(to16k(x, xsr))
                fh.seek(int(max(0, st - 3) * fh.samplerate))
                ref = mel(to16k(fh.read(int((en - st + 6) * fh.samplerate), dtype="float32", always_2d=True),
                                fh.samplerate))
                cand["audio"].append(round(best_corr(q, ref), 3))
            if cand["audio"]:
                cand["audio_median"] = float(np.median(cand["audio"]))
        entry["candidates"].append(cand)
        print(key, rel[:70], round(frac, 3), cand.get("audio_median"), cand["audio"], flush=True)
    report.append(entry)
json.dump(report, open(OUT, "w"), ensure_ascii=False, indent=1)
print("OVERLAP_DONE")
