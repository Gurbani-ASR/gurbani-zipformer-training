"""Zipformer v1: one shuffled cut list per epoch with the planned mix.

Epoch 1 (the warm-up, about the first 7 % of 15 epochs) samples 50 / 40 / 10 % of the hours from kirtan / sehaj path /
nitnem; later epochs 75 / 20 / 5 %. Every epoch has as many hours as all the cuts together (all three speeds).
A domain whose share is larger than what it holds is repeated (repeats get a new id: _rK); a smaller share takes a
different random part each epoch.

Cuts icefall would drop are left out here (0.3-33.5 s, and enough frames for the CTC path), because the
training script reads these lists indexed (needed to resume mid-epoch) and cannot filter them.
Lists are written uncompressed (cuts_epochN.jsonl) so lhotse can index them.

usage: python zf_epochs.py OUT_DIR EPOCHS TOKENIZER.model KIRTAN_CUTS [KIRTAN_CUTS ...] -- SEHAJ_CUTS -- NITNEM_CUTS
"""
import gzip
import json
import random
import sys

import sentencepiece as spm

OUT, EPOCHS, TOK = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sp = spm.SentencePieceProcessor(model_file=TOK)
groups, cur = [], []
for a in sys.argv[4:]:
    if a == "--":
        groups.append(cur)
        cur = []
    else:
        cur.append(a)
groups.append(cur)
names = ["kirtan", "sehaj", "nitnem"]
WARM, MAIN = (0.50, 0.40, 0.10), (0.75, 0.20, 0.05)

def keep(c: dict) -> bool:
    if not 0.3 <= c["duration"] <= 33.5:
        return False
    T = ((c["features"]["num_frames"] - 7) // 2 + 1) // 2
    tok = sp.encode(c["supervisions"][0]["text"])
    return T >= len(tok) + sum(a == b for a, b in zip(tok[1:], tok[:-1]))


data, dropped = {}, 0
for name, files in zip(names, groups):
    rows = []
    for f in files:
        with gzip.open(f, "rt") as fh:
            for line in fh:
                c = json.loads(line)
                if keep(c):
                    rows.append((c["duration"], line))
                else:
                    dropped += 1
    data[name] = rows
    print(name, len(rows), "cuts", round(sum(d for d, _ in rows) / 3600, 1), "h", flush=True)
print("left out (length or too many tokens):", dropped)
total = sum(d for rows in data.values() for d, _ in rows)


def renamed(line: str, k: int) -> str:
    c = json.loads(line)
    c["id"] = f'{c["id"]}_r{k}'
    for s in c["supervisions"]:
        s["id"] = c["id"]
    return json.dumps(c, ensure_ascii=False) + "\n"


for e in range(1, EPOCHS + 1):
    rng = random.Random(1000 + e)
    w = WARM if e == 1 else MAIN
    out, rep = [], {}
    for name, share in zip(names, w):
        rows = data[name]
        want, got, k = share * total, 0.0, 0
        while got < want:
            order = rows[:]
            rng.shuffle(order)
            for d, line in order:
                if got >= want:
                    break
                out.append(line if k == 0 else renamed(line, k))
                got += d
            k += 1
        rep[name] = round(got / 3600, 1)
    rng.shuffle(out)
    with open(f"{OUT}/cuts_epoch{e}.jsonl", "w") as fo:
        fo.writelines(out)
    print(f"epoch {e}: {len(out)} cuts, hours {rep}", flush=True)
print("EPOCHS_DONE")
