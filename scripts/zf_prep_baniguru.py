"""Zipformer v1 continuation: baniguru/speech_data_recordings -> 80-band fbank at speeds 0.9 / 1.0 / 1.1 -> lhotse cuts.

Same features, speeds and text rules as zf_prep_feats.py (v1), so the cuts mix straight into the v1 epoch lists.
One task per recording: each aligned section is read from the mp3 on its own (low memory), resampled to 16 kHz and stored.
Every cut keeps custom.src (the recording's folder) so recordings can be left out later (test-set overlap).

Text: nukta letters split (NFD), characters outside the v1 set (digits, punctuation, *) become spaces.
Sections 0.4-30 s only. Domain: speech-data-sehaj-paath -> sehaj, every other folder -> kirtan.

usage: python zf_prep_baniguru.py REPO_DIR OUT_DIR WORKERS
"""
import glob
import gzip
import hashlib
import json
import os
import sys
import unicodedata
from multiprocessing import Pool

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

REPO, OUT, WORKERS = sys.argv[1], sys.argv[2], int(sys.argv[3])
SR = 16000
SPEEDS = (0.9, 1.0, 1.1)
V1 = set("ਾਿਰੁਹਨਸਮਤਗਕੇੀਵਪਜਆੂਲਦੈੋਬੰਭਖਇਉਣਅਧ੍ਚਈਟਏਡਥਐਛਘੜਓਂਠਫਝੑਊਢਯ਼ੱੵੌੴਞਃਙਔੲੳ ")
NUKTA = {c: unicodedata.normalize("NFD", c) for c in "ਸ਼ਖ਼ਗ਼ਜ਼ਫ਼ਲ਼"}
_fb = None


def norm(t: str) -> str:
    for k, v in NUKTA.items():
        t = t.replace(k, v)
    return " ".join("".join(ch if ch in V1 else " " for ch in t).split())


def init():
    global _fb
    torch.set_num_threads(1)
    from lhotse import Fbank, FbankConfig
    _fb = Fbank(FbankConfig(num_mel_bins=80))


def resample(a: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return a.astype(np.float32)
    g = np.gcd(sr_in, sr_out)
    return resample_poly(a, sr_out // g, sr_in // g).astype(np.float32)


def task(js: str):
    from lhotse import MonoCut, SupervisionSegment
    from lhotse.features import Features
    from lhotse.features.io import LilcomChunkyWriter
    rel = os.path.relpath(os.path.dirname(js), REPO)
    top = rel.split("/")[0]
    dom = "sehaj" if top == "speech-data-sehaj-paath" else "kirtan"
    rid = "bg-" + hashlib.md5(rel.encode()).hexdigest()[:10]
    d = json.load(open(js, encoding="utf-8"))
    try:
        f = sf.SoundFile(os.path.join(os.path.dirname(js), d["audio_file"]))
        sr0, nfr = f.samplerate, f.frames
    except Exception:  # noqa: BLE001
        return dom, [], 0, 1
    path = f"{OUT}/feats/{top}/{rid}.lca"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cuts, skipped = [], 0
    with LilcomChunkyWriter(path) as w:
        for s in d["sections"]:
            t = norm(s.get("transcript") or "")
            st, en = float(s["start_time"]), min(float(s["end_time"]), nfr / sr0)
            if not t or not 0.4 <= en - st <= 30:
                skipped += 1
                continue
            try:                                         # read only this section: whole files are up to 3 h
                f.seek(int(st * sr0))
                raw = f.read(int((en - st) * sr0), dtype="float32", always_2d=True)
            except Exception:  # noqa: BLE001
                skipped += 1
                continue
            seg = resample(raw.mean(axis=1), sr0, SR)
            base = f"{rid}-{s['section_id']}"
            for sp in SPEEDS:
                x = seg if sp == 1.0 else resample(seg, SR, int(round(SR / sp)))
                feats = _fb.extract(x, SR)
                cid = f"{base}_sp{sp}" if sp != 1.0 else base
                key = w.write(cid, feats)
                dur = round(x.size / SR, 4)
                fe = Features(type="kaldi-fbank", num_frames=feats.shape[0], num_features=80, frame_shift=0.01,
                              sampling_rate=SR, start=0.0, duration=dur, storage_type="lilcom_chunky",
                              storage_path=path, storage_key=key, recording_id=cid, channels=0)
                sup = SupervisionSegment(id=cid, recording_id=cid, start=0.0, duration=dur, channel=0, text=t,
                                         language="pa", custom={"domain": dom})
                cuts.append(MonoCut(id=cid, start=0.0, duration=dur, channel=0, features=fe, supervisions=[sup],
                                    custom={"domain": dom, "speed": sp, "src": rel}).to_dict())
    f.close()
    return dom, cuts, skipped, 0


if __name__ == "__main__":
    jsons = glob.glob(f"{REPO}/**/aligned_transcript.json", recursive=True)
    jsons.sort(key=lambda j: -os.path.getsize(j))          # long recordings first
    os.makedirs(OUT, exist_ok=True)
    outs, hours, skipped, bad = {}, {}, 0, 0
    with Pool(WORKERS, initializer=init, maxtasksperchild=50) as p:
        for i, (dom, cuts, sk, b) in enumerate(p.imap_unordered(task, jsons), 1):
            if dom not in outs:
                outs[dom] = gzip.open(f"{OUT}/cuts_{dom}.jsonl.gz", "wt")
            for c in cuts:
                outs[dom].write(json.dumps(c, ensure_ascii=False) + "\n")
                if c["custom"]["speed"] == 1.0:
                    hours[dom] = hours.get(dom, 0) + c["duration"] / 3600
            skipped += sk
            bad += b
            if i % 50 == 0 or i == len(jsons):
                print(f"recordings {i}/{len(jsons)} hours(1.0x) " + " ".join(f"{k}={v:.1f}" for k, v in hours.items())
                      + f" skipped_sections {skipped} unreadable {bad}", flush=True)
    for fo in outs.values():
        fo.close()
    print("FEATS_DONE", json.dumps({k: round(v, 1) for k, v in hours.items()}), "unreadable", bad)
