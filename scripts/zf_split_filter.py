"""Keep the split pieces whose text matches what v5 hears (CER <= 0.25, 0.3-30 s). Run in the lists' parent folder.
Reads split-final.jsonl (all zf_split_long.py output), writes lists/split-keep.jsonl."""
import json, collections
rows=[json.loads(l) for l in open("split-final.jsonl")]
err=[r for r in rows if "error" in r]; ok=[r for r in rows if "error" not in r]
src={r["source"] for r in rows}
print("source clips", len(src), "pieces", len(ok), "errors", len(err), round(sum(r["duration"] for r in ok)/3600,1), "h")
for t in (0.15,0.2,0.25,0.3,0.4):
    k=[r for r in ok if r["cer"]<=t]; print("cer<=",t, len(k), round(sum(r["duration"] for r in k)/3600,1),"h")
keep=[r for r in ok if r["cer"]<=0.25 and 0.3<=r["duration"]<=30]
with open("lists/split-keep.jsonl","w") as fo:
    for r in keep: r["domain"]="kirtan"; fo.write(json.dumps(r,ensure_ascii=False)+"\n")
print("kept", len(keep), round(sum(r["duration"] for r in keep)/3600,1),"h")
