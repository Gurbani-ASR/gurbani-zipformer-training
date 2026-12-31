import gzip, json, os, random, re
# 1. trainer's dev file -> decided dev set (kirtan + sehaj + 300 nitnem), swapped atomically
rows = []
for d in ("kirtan", "sehaj"):
    with gzip.open(f"/work/feats-dev2/cuts_{d}.jsonl.gz", "rt") as f:
        rows += f.readlines()
with gzip.open("/work/feats-dev2/cuts_nitnem.jsonl.gz", "rt") as f:
    nit = f.readlines()
random.Random(0).shuffle(nit); rows += nit[:300]
tmp = "/work/feats-dev/.new.jsonl.gz"
with gzip.open(tmp, "wt") as fo:
    fo.writelines(rows)
os.replace(tmp, "/work/feats-dev/cuts_kirtan.jsonl.gz")
print("trainer dev set now", len(rows), "clips")
# 2. epochs 2-15: drop the 340 mismatched kirtan-v4m clips (all speeds, all repeats)
bad = set(open("/work/zf/bad-v4m-ids.txt").read().split())
pat = re.compile(r'"id": "([^"]+)"')
for e in range(2, 16):
    p = f"/work/epochs/cuts_epoch{e}.jsonl"; tmp = p + ".tmp"; n = k = 0
    with open(p) as fi, open(tmp, "w") as fo:
        for line in fi:
            cid = pat.search(line).group(1)
            base = re.sub(r"(_sp[0-9.]+)?(_r[0-9]+)?$", "", cid)
            if base in bad:
                k += 1
                continue
            fo.write(line); n += 1
    os.replace(tmp, p)
    print(f"epoch {e}: kept {n}, removed {k}", flush=True)
