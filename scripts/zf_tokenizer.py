"""Zipformer v1 character tokens: a SentencePiece char model over the v1 training text, laid out the way icefall
expects (0 = <blk>, 1 = <sos/eos>, 2 = <unk>), plus tokens.txt.

usage: python zf_tokenizer.py OUT_DIR LIST.jsonl [LIST.jsonl ...]
"""
import json
import os
import sys

import sentencepiece as spm

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
chars = set()
with open(f"{OUT}/text.txt", "w") as fo:
    for f in sys.argv[2:]:
        for line in open(f):
            t = json.loads(line).get("text")
            if t:
                fo.write(t + "\n")
                chars |= set(t)
    fo.write("ੳ\n")                                  # ura: not in the v1 text (Dasam Granth), kept so v2 needs no new token
chars.add("ੳ")
chars.discard(" ")
print("characters", len(chars), "".join(sorted(chars)))
spm.SentencePieceTrainer.train(input=f"{OUT}/text.txt", model_prefix=f"{OUT}/chars", model_type="char",
                               vocab_size=len(chars) + 4, character_coverage=1.0,
                               user_defined_symbols=["<blk>", "<sos/eos>"], unk_id=2, bos_id=-1, eos_id=-1,
                               input_sentence_size=100000000)
sp = spm.SentencePieceProcessor(model_file=f"{OUT}/chars.model")
with open(f"{OUT}/tokens.txt", "w") as fo:
    for i in range(sp.get_piece_size()):
        fo.write(f"{sp.id_to_piece(i)} {i}\n")
print("vocab", sp.get_piece_size(), [sp.id_to_piece(i) for i in range(6)])
