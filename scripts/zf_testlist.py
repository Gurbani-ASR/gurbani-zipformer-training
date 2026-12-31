"""Final test = gurbani-asr-v4-eval test split (kirtan cANTWzO5P4Y, sehaj lIXI85hmTqk, nitnem 4MVbSGKAzzM).
Same filters and text rule as the dev list (zf_devlist.py)."""
import json, collections, unicodedata
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
DIG = set("੦੧੨੩੪੫੬੭੮੯")
def norm(t):
    t = unicodedata.normalize("NFD", t); t = "".join(c for c in t if c not in DIG); return " ".join(t.split())
p = hf_hub_download("Gurbani-AI-sevadaar/gurbani-asr-v4-eval", "data/test-00000.parquet", repo_type="dataset",
                    local_dir="/work/sets/gurbani-asr-v4-eval")
pf = pq.ParquetFile(p); cols = [c for c in pf.schema_arrow.names if c != "audio"]
t = pf.read(columns=cols).to_pylist()
dom_of = {"cANTWzO5P4Y": "kirtan", "lIXI85hmTqk": "sehaj", "4MVbSGKAzzM": "nitnem"}
c = collections.Counter(); vids = collections.Counter(r["video_id"] for r in t)
print("videos", dict(vids))
with open("/work/zf/lists/test-eval.jsonl", "w") as fo:
    for i, r in enumerate(t, 1):
        if r.get("status", "good") != "good" or not (r.get("text") or "").strip():
            continue
        d = float(r.get("duration_s") or 0)
        if d > 30 or d < 0.4:
            continue
        dom = dom_of[r["video_id"]]
        fo.write(json.dumps(dict(set="eval-test", file="test-00000", row=i, text=norm(r["text"]), domain=dom, duration=d,
                                 video_id=r["video_id"]), ensure_ascii=False) + "\n")
        c[dom] += 1
print("test clips", dict(c))
