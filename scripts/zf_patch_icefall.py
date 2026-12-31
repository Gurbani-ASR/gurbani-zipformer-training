"""The changes made to icefall's zipformer recipe for Zipformer v1 (icefall commit bd32d395).

The patches used for the run, in the same order:
  train.py      one ready-made cut list per epoch ($ZF_EPOCH_DIR/cuts_epochN.jsonl), dev set from $ZF_DEV_CUTS
  decode.py     test sets from $ZF_TEST_SETS="name=cuts.jsonl.gz,name2=..."
  decode_bp.py  new file: decode.py plus a blank penalty from $ZF_BLANK_PENALTY

Run once on a fresh copy of the recipe (see zf_steps_v1.sh).
usage: python zf_patch_icefall.py ICEFALL/egs/gurbani/ASR/zipformer
"""
import sys

Z = sys.argv[1].rstrip("/") + "/"

# --- train.py: epoch lists and dev set
p = Z + "train.py"
s = open(p).read()
a = s.index("    if params.full_libri:\n        train_cuts = librispeech.train_all_shuf_cuts()")
b = s.index("        train_cuts = librispeech.train_clean_100_cuts()\n", a) + len("        train_cuts = librispeech.train_clean_100_cuts()\n")
s = s[:a] + '''    import os
    from lhotse import CutSet

    def epoch_cuts(e):
        # Gurbani v1: one shuffled, mixed list per epoch (zf_epochs.py)
        return CutSet.from_file(f"{os.environ['ZF_EPOCH_DIR']}/cuts_epoch{e}.jsonl.gz")

    train_cuts = epoch_cuts(params.start_epoch)
''' + s[b:]
s = s.replace("if c.duration < 1.0 or c.duration > 20.0:", "if c.duration < 0.3 or c.duration > 33.5:")
s = s.replace('''    valid_cuts = librispeech.dev_clean_cuts()
    valid_cuts += librispeech.dev_other_cuts()''', '''    valid_cuts = CutSet.from_file(os.environ["ZF_DEV_CUTS"])''')
s = s.replace('''    for epoch in range(params.start_epoch, params.num_epochs + 1):
        scheduler.step_epoch(epoch - 1)''', '''    for epoch in range(params.start_epoch, params.num_epochs + 1):
        if epoch != params.start_epoch:
            train_dl = librispeech.train_dataloaders(epoch_cuts(epoch).filter(remove_short_and_long_utt))
        scheduler.step_epoch(epoch - 1)''')
assert s.count("epoch_cuts(") == 3 and "ZF_DEV_CUTS" in s and "33.5" in s
open(p, "w").write(s)
print("PATCHED")

# --- train.py: indexed lists, so a run can resume in the middle of an epoch
p = Z + "train.py"
s = open(p).read()
s = s.replace('''return CutSet.from_file(f"{os.environ['ZF_EPOCH_DIR']}/cuts_epoch{e}.jsonl.gz")''', '''return CutSet.from_file(f"{os.environ['ZF_EPOCH_DIR']}/cuts_epoch{e}.jsonl", indexed=True)''')
s = s.replace("    train_cuts = train_cuts.filter(remove_short_and_long_utt)\n", "    # filtering done in zf_epochs.py (indexed lists cannot be filtered lazily)\n")
s = s.replace("train_dl = librispeech.train_dataloaders(epoch_cuts(epoch).filter(remove_short_and_long_utt))", "train_dl = librispeech.train_dataloaders(epoch_cuts(epoch))")
assert "indexed=True" in s and ".filter(remove_short_and_long_utt)" not in s
open(p, "w").write(s); print("PATCHED2")

# --- decode.py: our test sets
p = Z + "decode.py"
s = open(p).read()
a = s.index("    test_clean_cuts = librispeech.test_clean_cuts()")
b = s.index("    test_dl = [dev_clean_dl, dev_other_dl, test_clean_dl, test_other_dl]\n") + len("    test_dl = [dev_clean_dl, dev_other_dl, test_clean_dl, test_other_dl]\n")
s = s[:a] + '''    import os
    from lhotse import CutSet
    # Gurbani: ZF_TEST_SETS="name=path.jsonl.gz,name2=path2"
    test_sets, test_dl = [], []
    for item in os.environ["ZF_TEST_SETS"].split(","):
        name, path = item.split("=", 1)
        test_sets.append(name)
        test_dl.append(librispeech.test_dataloaders(CutSet.from_file(path)))
''' + s[b:]
open(p, "w").write(s); print("PATCHED_DECODE")

# the extra "import os" inside main() shadowed the module-level one
s = open(p).read().replace("\n    import os\n", "\n")
open(p, "w").write(s)

# --- decode_bp.py: blank penalty
p = Z
s = open(p + "decode.py").read()
a = """        hyp_tokens = greedy_search_batch(
            model=model,
            encoder_out=encoder_out,
            encoder_out_lens=encoder_out_lens,
        )"""
assert s.count(a) == 1
s = s.replace(a, a[:-10] + "    blank_penalty=float(os.environ.get('ZF_BLANK_PENALTY', '0')),\n        )")
b = """            beam=params.beam_size,
            context_graph=context_graph,
        )"""
assert s.count(b) == 1
s = s.replace(b, b[:-10] + "    blank_penalty=float(os.environ.get('ZF_BLANK_PENALTY', '0')),\n        )")
c = """        params.suffix += f"_left-context-{params.left_context_frames}\""""
assert s.count(c) == 1
s = s.replace(c, c + "\n    params.suffix += f\"_bp-{os.environ.get('ZF_BLANK_PENALTY', '0')}\"")
if "\nimport os\n" not in s:
    s = "import os\n" + s
open(p + "decode_bp.py", "w").write(s)
print("ok")
