"""Zipformer v1: audio from the parquet sets -> 80-band fbank features at speeds 0.9 / 1.0 / 1.1 -> lhotse cuts.

Reads the parquet files directly (no audio files written). One task per parquet file; each task writes one
lilcom_chunky feature file and returns its cuts. Cuts are written per domain to cuts_<domain>.jsonl.gz.

Input lists (jsonl): rows with set, file, row (1-based row in the parquet file), text, domain, duration;
split pieces (zf_split_long.py output) also have offset and duration inside the source clip.

usage: python zf_prep_feats.py SETS_DIR OUT_DIR WORKERS LIST.jsonl [LIST.jsonl ...]
"""
import collections
import gzip
import io
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly

SETS, OUT, WORKERS = sys.argv[1], sys.argv[2], int(sys.argv[3])
LISTS = sys.argv[4:]
REPO = {"kirtan-v3": "gurbani-kirtan-v3", "kirtan-v2": "gurbani-kirtan-v2", "kirtan-v4s": "gurbani-kirtan-v4-sgpc",
        "kirtan-v4m": "gurbani-kirtan-v4-mixed", "sehaj-v3": "gurbani-sehaj-path-v3-pangati",
        "sehaj-v2": "gurbani-sehajpath-v2", "nitnem-v4": "gurbani-nitnem-bani-v4",
        "eval-dev": "gurbani-asr-v4-eval", "eval-test": "gurbani-asr-v4-eval"}
SR = 16000
SPEEDS = tuple(float(x) for x in os.environ.get("ZF_SPEEDS", "0.9,1.0,1.1").split(","))
_fb = None


def init():
    global _fb
    torch.set_num_threads(1)
    from lhotse import Fbank, FbankConfig
    _fb = Fbank(FbankConfig(num_mel_bins=80))


def load(ab: bytes) -> np.ndarray:
    a, sr = sf.read(io.BytesIO(ab), dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a


def speed(a: np.ndarray, f: float) -> np.ndarray:
    if f == 1.0:
        return a
    new = int(round(SR / f))                                  # as lhotse/kaldi speed perturbation
    g = np.gcd(SR, new)
    return resample_poly(a, new // g, SR // g).astype(np.float32)


def task(job):
    (s, f), items = job
    from lhotse import MonoCut, SupervisionSegment
    from lhotse.features import Features
    from lhotse.features.io import LilcomChunkyWriter
    want = collections.defaultdict(list)
    for it in items:
        want[it["row"]].append(it)
    path = f"{OUT}/feats/{s}/{f}.lca"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cuts, i, bad = [], 0, 0
    with LilcomChunkyWriter(path) as w:
        for b in pq.ParquetFile(f"{SETS}/{REPO[s]}/data/{f}.parquet").iter_batches(batch_size=64, columns=["audio"]):
            for r in b.to_pylist():
                i += 1
                if i not in want:
                    continue
                try:
                    a = load(r["audio"]["bytes"])
                except Exception:  # noqa: BLE001
                    bad += len(want[i])
                    continue
                for it in want[i]:
                    off = it.get("offset", 0.0)
                    seg = a[int(off * SR): int((off + it["duration"]) * SR)] if "offset" in it else a
                    if seg.size < SR * 0.3:
                        bad += 1
                        continue
                    for sp in SPEEDS:
                        x = speed(seg, sp)
                        feats = _fb.extract(x, SR)
                        cid = f'{it["id"]}_sp{sp}' if sp != 1.0 else it["id"]
                        key = w.write(cid, feats)
                        dur = round(x.size / SR, 4)
                        fe = Features(type="kaldi-fbank", num_frames=feats.shape[0], num_features=80, frame_shift=0.01,
                                      sampling_rate=SR, start=0.0, duration=dur, storage_type="lilcom_chunky",
                                      storage_path=path, storage_key=key, recording_id=cid, channels=0)
                        sup = SupervisionSegment(id=cid, recording_id=cid, start=0.0, duration=dur, channel=0,
                                                 text=it["text"], language="pa", custom={"domain": it["domain"]})
                        cuts.append(MonoCut(id=cid, start=0.0, duration=dur, channel=0, features=fe,
                                            supervisions=[sup], custom={"domain": it["domain"], "speed": sp}).to_dict())
    return it["domain"] if items else "", cuts, len(items), bad


if __name__ == "__main__":
    jobs = collections.defaultdict(list)
    n = 0
    for lst in LISTS:
        for line in open(lst):
            r = json.loads(line)
            if "error" in r:
                continue
            base = f'{r["set"]}-{r["file"]}-{r["row"]:06d}'
            rid = base + (f'-{int(round(r["offset"] * 1000)):07d}' if "offset" in r else "")
            dom = r.get("domain", "kirtan")
            jobs[(r["set"], r["file"])].append(dict(id=rid, set=r["set"], file=r["file"], row=r["row"], text=r["text"],
                                                   domain=dom, duration=r["duration"],
                                                   **({"offset": r["offset"]} if "offset" in r else {})))
            n += 1
    os.makedirs(OUT, exist_ok=True)
    outs = {}
    done = bad = 0
    order = sorted(jobs.items(), key=lambda kv: -len(kv[1]))
    with Pool(WORKERS, initializer=init) as p:
        for dom, cuts, k, b in p.imap_unordered(task, order):
            for c in cuts:
                d = c["custom"]["domain"]
                if d not in outs:
                    outs[d] = gzip.open(f"{OUT}/cuts_{d}.jsonl.gz", "wt")
                outs[d].write(json.dumps(c, ensure_ascii=False) + "\n")
            done += k
            bad += b
            print(f"items {done}/{n} unreadable {bad}", flush=True)
    for fo in outs.values():
        fo.close()
    print("FEATS_DONE", done, "unreadable", bad)
