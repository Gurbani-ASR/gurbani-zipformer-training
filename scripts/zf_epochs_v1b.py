"""Zipformer v1 continuation (v1b): new cut lists for the remaining epochs, with the baniguru data added.

Same mix and rules as zf_epochs.py (75 / 20 / 5 % kirtan / sehaj path / nitnem after epoch 1), but:
  * only epochs FIRST..LAST are written (earlier epochs are already trained),
  * every epoch keeps the hours of an existing epoch list (HOURS_FROM), so epoch length, cost and the
    learning-rate schedule stay as planned; the bigger pools are simply sampled more thinly,
  * cut files may be given as PATH@OLD_PREFIX=NEW_PREFIX to rewrite feature storage paths (features copied
    from another machine).

usage: python zf_epochs_v1b.py OUT_DIR FIRST LAST HOURS_FROM.jsonl TOKENIZER.model KIRTAN... -- SEHAJ... -- NITNEM...

Original description (zf_epochs.py):
Zipformer v1: one shuffled cut list per epoch with the planned mix.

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

OUT, FIRST, LAST, HOURS_FROM, TOK = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
sp = spm.SentencePieceProcessor(model_file=TOK)
groups, cur = [], []
for a in sys.argv[6:]:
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
    for spec in files:
        f, _, sub = spec.partition("@")
        old, _, new = sub.partition("=")
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if old:
                    line = line.replace(old, new)
                c = json.loads(line)
                if keep(c):
                    rows.append((c["duration"], line))
                else:
                    dropped += 1
    data[name] = rows
    print(name, len(rows), "cuts", round(sum(d for d, _ in rows) / 3600, 1), "h", flush=True)
print("left out (length or too many tokens):", dropped)
total = 0.0
with open(HOURS_FROM) as fh:
    for line in fh:
        total += json.loads(line)["duration"]
print("hours per epoch (kept from", HOURS_FROM + "):", round(total / 3600, 1), flush=True)


def renamed(line: str, k: int) -> str:
    c = json.loads(line)
    c["id"] = f'{c["id"]}_r{k}'
    for s in c["supervisions"]:
        s["id"] = c["id"]
    return json.dumps(c, ensure_ascii=False) + "\n"


for e in range(FIRST, LAST + 1):
    rng = random.Random(2000 + e)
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
