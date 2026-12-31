"""v4 kirtan sets -> audio files + manifests; eval recordings skipped; three v4-mixed recordings held out as an unseen kirtan dev set"""
import os, json, glob, hashlib, unicodedata, collections, pyarrow.parquet as pq
from multiprocessing import Pool
S, A, M = "/data/sets", "/data/audio", "/data/manifests"
EVAL = {"2r4Jq-yNFD4", "cANTWzO5P4Y", "flLNIJyGoYM", "lIXI85hmTqk", "1CLCZ222uRc", "4MVbSGKAzzM"}
SETS = {"kirtan-v4s": "gurbani-kirtan-v4-sgpc", "kirtan-v4m": "gurbani-kirtan-v4-mixed"}
def scan(job):
    name, f = job; return name, [(r["video_id"], r["status"], r["duration_s"]) for r in pq.read_table(f, columns=["video_id", "status", "duration_s"]).to_pylist()]
def one(job):
    name, f, dev = job; base = os.path.basename(f)[:-8]; d = f"{A}/{name}/{base}"; os.makedirs(d, exist_ok=True); out = []; dv = []; i = 0
    for b in pq.ParquetFile(f).iter_batches(batch_size=200):
        for r in b.to_pylist():
            i += 1
            if r["video_id"] in EVAL or r["status"] != "good" or not (r["text"] or "").strip(): continue
            ab = r["audio"]["bytes"]; ext = "flac" if ab[:4] == b"fLaC" else "ogg" if ab[:4] == b"OggS" else "wav"; p = f"{d}/{i:06d}.{ext}"
            with open(p, "wb") as fh: fh.write(ab)
            row = dict(audio_filepath=p, duration=round(float(r["duration_s"]), 3), text=unicodedata.normalize("NFC", " ".join(r["text"].split())), domain="kirtan", set=name,
                       video_id=r["video_id"], start_s=float(r["start_s"] or 0), end_s=float(r["end_s"] or 0), file=base)
            (dv if r["video_id"] in dev else out).append(row)
    return name, out, dv
if __name__ == "__main__":
    jobs = [(n, f) for n, repo in SETS.items() for f in sorted(glob.glob(f"{S}/{repo}/data/*.parquet"))]
    vids = collections.defaultdict(lambda: collections.Counter()); where = collections.defaultdict(set)
    with Pool(14) as p:
        for name, rows in p.imap_unordered(scan, jobs):
            for v, st, d in rows:
                where[v].add(name)
                if st == "good": vids[v][name] += d / 3600
    known = set()
    for f in glob.glob(f"{M}/*.jsonl"):
        if any(x in f for x in ("kirtan-v3", "kirtan-v2", "nitnem-v4", "sehaj-v3")) and "train" not in f:
            for l in open(f): known.add(json.loads(l)["video_id"])
    print("recordings:", {n: sum(1 for v in where if n in where[v]) for n in SETS}, "| in both v4 sets:", sum(len(s) > 1 for s in where.values()),
          "| also in an eval set:", sorted(set(where) & EVAL), "| also in v3/v2/nitnem/sehaj:", len(set(where) & known), flush=True)
    dup = set(where) & known
    cand = sorted((v for v in vids if where[v] == {"kirtan-v4m"} and 0.4 <= vids[v]["kirtan-v4m"] <= 1.0 and v not in dup), key=lambda v: hashlib.md5(v.encode()).hexdigest())
    dev = set(cand[:3]); print("held-out kirtan dev recordings:", {v: round(vids[v]["kirtan-v4m"], 2) for v in dev}, flush=True)
    res = collections.defaultdict(list); dv = []
    with Pool(14) as p:
        for name, out, d in p.imap_unordered(one, [(n, f, dev) for n, f in jobs]): res[name] += [r for r in out if r["video_id"] not in dup]; dv += d
    for name, rows in res.items():
        rows.sort(key=lambda r: r["audio_filepath"])
        with open(f"{M}/{name}.jsonl", "w") as fh:
            for r in rows: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows), "clips", round(sum(r["duration"] for r in rows) / 3600, 1), "h | <=30s", round(sum(r["duration"] for r in rows if r["duration"] <= 30) / 3600, 1), flush=True)
    dv.sort(key=lambda r: r["audio_filepath"])
    with open(f"{M}/devnew-kirtan-all.jsonl", "w") as fh:
        for r in dv: fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("dev new kirtan", len(dv), "clips", round(sum(r["duration"] for r in dv) / 3600, 2), "h"); json.dump(sorted(dev), open(f"{M}/devnew-ids.json", "w")); print("EXTRACT2_DONE")
