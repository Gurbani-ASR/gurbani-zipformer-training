"""Cleaned sets -> audio files + one manifest per set (good clips only; the six eval recordings are skipped)."""
import os, sys, json, glob, unicodedata, pyarrow.parquet as pq
from multiprocessing import Pool
S, A, M = "/data/sets", "/data/audio", "/data/manifests"
EVAL = {"2r4Jq-yNFD4", "cANTWzO5P4Y", "flLNIJyGoYM", "lIXI85hmTqk", "1CLCZ222uRc", "4MVbSGKAzzM"}
SETS = {"kirtan-v3": ("gurbani-kirtan-v3", "kirtan"), "kirtan-v2": ("gurbani-kirtan-v2", "kirtan"),
        "nitnem-v4": ("gurbani-nitnem-bani-v4", "nitnem"), "sehaj-v3": ("gurbani-sehaj-path-v3-pangati", "sehaj"),
        "sehaj-v2": ("gurbani-sehajpath-v2", "sehaj")}

def one(job):
    name, f = job; repo, dom = SETS[name]; base = os.path.basename(f)[:-8]
    d = f"{A}/{name}/{base}"; os.makedirs(d, exist_ok=True); out = []; n_eval = 0
    pf = pq.ParquetFile(f)
    cols = [c for c in pf.schema_arrow.names]
    i = 0
    for b in pf.iter_batches(batch_size=200):
        for r in b.to_pylist():
            i += 1
            if name == "sehaj-v2":
                r = dict(audio=r["audio"], text=r["gurmukhi_text"], status="good", duration_s=r["duration_sec"], video_id=r["speaker_id"] + "/" + (r["source_ang_range"] or ""), start_s=0.0, end_s=0.0)
            if r["video_id"] in EVAL:
                n_eval += 1; continue
            if r["status"] != "good" or not (r["text"] or "").strip():
                continue
            ab = r["audio"]["bytes"]; ext = "flac" if ab[:4] == b"fLaC" else "ogg" if ab[:4] == b"OggS" else "wav"
            p = f"{d}/{i:06d}.{ext}"
            with open(p, "wb") as fh: fh.write(ab)
            out.append(dict(audio_filepath=p, duration=round(float(r["duration_s"]), 3), text=unicodedata.normalize("NFC", " ".join(r["text"].split())),
                            domain=dom, set=name, video_id=r["video_id"], start_s=float(r["start_s"] or 0), end_s=float(r["end_s"] or 0), file=base,
                            hard_audio=bool(r.get("hard_audio") or False), minor=r.get("minor") or "", line_type=r.get("line_type") or ""))
    return name, out, n_eval

if __name__ == "__main__":
    os.makedirs(M, exist_ok=True); jobs = []
    for name, (repo, dom) in SETS.items():
        fs = sorted(glob.glob(f"{S}/{repo}/data/*.parquet"))
        if name == "sehaj-v2": fs = [f for f in fs if "validation" not in os.path.basename(f)]
        jobs += [(name, f) for f in fs]
    res = {}; ev = {}
    with Pool(14) as p:
        for name, out, n_eval in p.imap_unordered(one, jobs):
            res.setdefault(name, []).extend(out); ev[name] = ev.get(name, 0) + n_eval
    for name, rows in res.items():
        rows.sort(key=lambda r: r["audio_filepath"])
        with open(f"{M}/{name}.jsonl", "w") as fh:
            for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        h = sum(r["duration"] for r in rows) / 3600
        print(name, len(rows), "clips", round(h, 1), "h | <=20s", round(sum(r["duration"] for r in rows if r["duration"] <= 20) / 3600, 1), "20-30s", round(sum(r["duration"] for r in rows if 20 < r["duration"] <= 30) / 3600, 1), ">30s", round(sum(r["duration"] for r in rows if r["duration"] > 30) / 3600, 1), "| eval rows skipped", ev[name], flush=True)
    print("EXTRACT_DONE")
