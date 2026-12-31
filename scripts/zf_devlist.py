"""Dev = gurbani-asr-v4-eval dev split (kirtan 2r4Jq-yNFD4, sehaj flLNIJyGoYM, nitnem 1CLCZ222uRc), as decided.
Also lists the kirtan-v4m training cuts whose audio no longer matches the list (rows moved on HF)."""
import gzip, json, collections, unicodedata
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
DIG = set("੦੧੨੩੪੫੬੭੮੯")
def norm(t):
    t = unicodedata.normalize("NFD", t); t = "".join(c for c in t if c not in DIG); return " ".join(t.split())
p = hf_hub_download("Gurbani-AI-sevadaar/gurbani-asr-v4-eval", "data/dev-00000.parquet", repo_type="dataset",
                    local_dir="/work/sets/gurbani-asr-v4-eval")
pf = pq.ParquetFile(p); cols = [c for c in pf.schema_arrow.names if c != "audio"]
t = pf.read(columns=cols).to_pylist()
print("columns", cols)
dom_of = {"2r4Jq-yNFD4": "kirtan", "flLNIJyGoYM": "sehaj", "1CLCZ222uRc": "nitnem"}
c = collections.Counter(); n = 0
with open("/work/zf/lists/dev-eval.jsonl", "w") as fo:
    for i, r in enumerate(t, 1):
        if r.get("status", "good") != "good" or not (r.get("text") or "").strip():
            continue
        d = float(r.get("duration_s") or 0)
        if d > 30 or d < 0.4:
            continue
        dom = dom_of.get(r["video_id"], "kirtan")
        fo.write(json.dumps(dict(set="eval-dev", file="dev-00000", row=i, text=norm(r["text"]), domain=dom, duration=d,
                                 video_id=r["video_id"]), ensure_ascii=False) + "\n")
        c[dom] += 1; n += 1
print("dev clips", n, dict(c))
want = {}
for l in open("/work/zf/lists/zf-v1-kirtan.jsonl"):
    r = json.loads(l)
    if r["set"] == "kirtan-v4m":
        want["%s-%s-%06d" % (r["set"], r["file"], r["row"])] = r["duration"]
bad = set()
with gzip.open("/work/feats-main/cuts_kirtan.jsonl.gz", "rt") as fh:
    for l in fh:
        x = json.loads(l)
        if x["id"] in want and abs(x["duration"] - want[x["id"]]) > 0.05:
            bad.add(x["id"])
open("/work/zf/bad-v4m-ids.txt", "w").write("\n".join(sorted(bad)) + "\n")
print("mismatched v4m training clips", len(bad))
