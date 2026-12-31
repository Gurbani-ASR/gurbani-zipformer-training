"""Zipformer v1 training lists, built from the per-set lists (extract_v2_v3.py, extract_v4.py).

Second-listen flags, dev recordings and clips under 0.4 s are left out. Also:
  * test and benchmark recordings removed by video ID (EXCLUDE.json: {video_id: reason}),
  * text normalised for the character tokens: nukta letters split, verse numbers dropped,
  * Sukhmani Sahib cut to about SUKHMANI_H hours, spread evenly over every recording,
  * clips over 30 s go to long-clips.jsonl for splitting instead of being dropped.

usage: python zf_v1_lists.py MANIFESTS_DIR SL_DIR SL2_DIR EXCLUDE.json OUT_DIR
"""
import collections
import glob
import json
import os
import sys
import unicodedata

M, SL, SL2, EXCL, OUT = sys.argv[1:6]
SUKHMANI_H = 35.0
os.makedirs(OUT, exist_ok=True)

# characters of the v1 tokens (plus space)
CHARS = set("ਂਃਅਆਇਈਉਊਏਐਓਔਕਖਗਘਙਚਛਜਝਞਟਠਡਢਣਤਥਦਧਨਪਫਬਭਮਯਰਲਵਸਹ਼ਾਿੀੁੂੇੈੋੌ੍ੑੜੰੱੲੳੴੵ")
DIGITS = set("੦੧੨੩੪੫੬੭੮੯")


def norm(text: str) -> str:
    t = unicodedata.normalize("NFD", text)          # ਸ਼ ਖ਼ ਗ਼ ਜ਼ ਫ਼ ਲ਼ -> base letter + ਼
    t = "".join(c for c in t if c not in DIGITS)
    return " ".join(t.split())


flag = set()
for f in glob.glob(f"{SL}/*.jsonl") + glob.glob(f"{SL2}/*.jsonl"):
    name = os.path.basename(f).split(".")[0]
    for line in open(f):
        r = json.loads(line)
        flag.add((name, r["file"], r["row"]))
dev = set(json.load(open(f"{M}/devnew-ids.json")))
excl = json.load(open(EXCL))                          # video_id -> reason

report, long_rows = {}, []
for out, sets in (("kirtan", ("kirtan-v3", "kirtan-v2", "kirtan-v4s", "kirtan-v4m")),
                  ("sehaj", ("sehaj-v3", "sehaj-v2")), ("nitnem", ("nitnem-v4",))):
    c, h, kept = collections.Counter(), collections.Counter(), []
    for s in sets:
        for line in open(f"{M}/{s}.jsonl"):
            r = json.loads(line)
            d = r["duration"]
            row = int(os.path.basename(r["audio_filepath"]).split(".")[0])
            text = norm(r["text"])
            vid = r.get("video_id")
            why = ("held out for dev" if vid in dev else f"test recording ({excl[vid]})" if vid in excl
                   else "second listen" if (s, r["file"], row) in flag else "under 0.4 s" if d < 0.4
                   else "empty text" if not text else "character outside the set" if set(text) - CHARS - {" "}
                   else "over 30 s (to split)" if d > 30 else "kept")
            c[why] += 1
            h[why] += d / 3600
            rec = dict(audio_filepath=r["audio_filepath"], duration=d, text=text, domain=r["domain"], set=s,
                       video_id=vid, file=r["file"], row=row)
            if why == "kept":
                kept.append(rec)
            elif why == "over 30 s (to split)":
                long_rows.append(rec)
    if out == "nitnem":
        # Sukhmani Sahib cut: every k-th clip of every recording, so all readers and all of the text stay
        total = sum(r["duration"] for r in kept) / 3600
        step = max(1, round(total / SUKHMANI_H))
        by = collections.defaultdict(list)
        for r in kept:
            by[r["video_id"]].append(r)
        cut = [r for rows in by.values() for i, r in enumerate(sorted(rows, key=lambda x: x["audio_filepath"]))
               if i % step == 0]
        c["Sukhmani Sahib cut"] = len(kept) - len(cut)
        h["Sukhmani Sahib cut"] = total - sum(r["duration"] for r in cut) / 3600
        kept = cut
        c["kept"], h["kept"] = len(kept), sum(r["duration"] for r in kept) / 3600
    with open(f"{OUT}/zf-v1-{out}.jsonl", "w") as fo:
        for r in kept:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    report[out] = {k: [c[k], round(h[k], 1)] for k in c}
    print(out, json.dumps(report[out], ensure_ascii=False), flush=True)

with open(f"{OUT}/long-clips.jsonl", "w") as fo:
    for r in long_rows:
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
report["long_clips"] = [len(long_rows), round(sum(r["duration"] for r in long_rows) / 3600, 1)]
json.dump(report, open(f"{OUT}/zf-v1-report.json", "w"), ensure_ascii=False, indent=1)
print("long clips to split", report["long_clips"], "ZF_LISTS_DONE")
