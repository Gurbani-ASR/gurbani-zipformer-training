# Gurbani streaming Zipformer v1: training code and recipe

How the released model [Gurbani-AI-sevadaar/sttm-asr-zipformer-v1](https://huggingface.co/Gurbani-AI-sevadaar/sttm-asr-zipformer-v1)
was trained. December 2026. Trained from scratch, no pretrained weights.

Common questions (filters, hours per dataset, data mix, resuming): see [QA.md](QA.md).
All commands in order: [scripts/zf_steps_v1.sh](scripts/zf_steps_v1.sh).

## 1. Toolkit

- [icefall](https://github.com/k2-fsa/icefall) `egs/librispeech/ASR/zipformer` recipe, at commit `bd32d395`, copied to a `gurbani` recipe folder.
- k2 `1.24.4.dev20261124+cuda12.8.torch2.7.1`, PyTorch 2.7.1, lhotse 2.0.1.
- One A100 40 GB, bf16.
- Two small changes to icefall's `train.py`, made by [scripts/zf_patch_icefall.py](scripts/zf_patch_icefall.py):
  - it loads a ready-made list `cuts_epoch{N}.jsonl` at the start of each epoch, from the folder in `ZF_EPOCH_DIR`;
  - a dev set (`ZF_DEV_CUTS`) is scored during training.

  So the data mix is decided by the epoch lists (section 4), not by icefall's sampler.

## 2. Model

Zipformer "medium", causal, about 65 M parameters. Pruned RNN-T (transducer) head plus a CTC side head.

The shape was **not set on the command line**. It is icefall's default for `zipformer/train.py`:

| Setting | Value |
|---|---|
| `--num-encoder-layers` | 2,2,3,4,3,2 |
| `--downsampling-factor` | 1,2,4,8,4,2 |
| `--encoder-dim` | 192,256,384,512,384,256 |
| `--encoder-unmasked-dim` | 192,192,256,256,256,192 |
| `--feedforward-dim` | 512,768,1024,1536,1024,768 |
| `--num-heads` | 4,4,4,8,4,4 |
| `--query-head-dim` / `--value-head-dim` / `--pos-head-dim` / `--pos-dim` | 32 / 12 / 4 / 48 |
| `--cnn-module-kernel` | 31,31,15,15,15,31 |
| `--decoder-dim` / `--joiner-dim` / `--context-size` | 512 / 512 / 2 |
| `--prune-range` / `--lm-scale` / `--am-scale` / `--simple-loss-scale` | 5 / 0.25 / 0.0 / 0.5 |

To reproduce, pass these values explicitly: later icefall versions may change the defaults.
(The run's own `log/log-train-*` prints every parameter, if you need to confirm one.)

## 3. Tokens and text

- **One token per Gurmukhi character**, no BPE: 62 characters plus the space, 66 tokens with
  `<blk>` (0), `<sos/eos>` (1) and `<unk>` (2). A SentencePiece `char` model (`chars.model`, shipped with the release).
- Text rules, the same for training, test and the app:
  - nukta letters always split into base letter + ਼ (Unicode NFD);
  - verse numbers (੦–੯) dropped;
  - spoken headings (for example ਸਲੋਕੁ ਮਹਲਾ ੧) kept in the labels.

## 4. Data

**Audio features:** 16 kHz mono, 80-band fbank (lhotse/kaldi default). Speed perturbation 0.9 / 1.0 / 1.1, computed
ahead of time, so every clip is in the lists three times. No noise mixing (MUSAN off). SpecAugment as in icefall.

**Sources** (Hugging Face, gated, non-commercial):

| Domain | Sets |
|---|---|
| Kirtan | gurbani-kirtan-v4-sgpc, gurbani-kirtan-v4-mixed, gurbani-kirtan-v3, gurbani-kirtan-v2 |
| Sehaj path | gurbani-sehaj-path-v3-pangati, gurbani-sehajpath-v2 |
| Nitnem | gurbani-nitnem-bani-v4 |
| Added from epoch 7 | baniguru/speech_data_recordings (about 440 h, kirtan and sehaj path) |

**Cleaning, before training:**

1. Only `status == good` clips are used. Kirtan clips flagged by a second listen with our earlier Conformer models (v3 model for
   kirtan v2 and v3, v4 model for the v4 sets) are left out, as are clips under 0.4 s.
2. Every dev, test and benchmark recording is removed from our own sets **by YouTube video ID**. The added baniguru data has
   no video IDs, so it was checked against the dev and test recordings by text overlap and sound match; none was found in it.
3. Kirtan clips over 30 s are split into 6–25 s pieces at word gaps. The cut points come from aligning each clip's own
   label to v5's output, so no text is guessed.
4. Sukhmani Sahib (almost all of the nitnem data) is cut to about 35 h, taken evenly from every recording, so its text
   is not memorised.
5. Clips icefall would drop are removed from the lists in advance (0.3–33.5 s, enough frames for the CTC path).

**Mix per epoch:** each epoch list holds about 4,930 h (all three speeds, so about 1,640 h of distinct audio), sampled
by hours, not in natural proportion:

| Epochs | Kirtan | Sehaj path | Nitnem |
|---|---|---|---|
| 1 (warm-up) | 50 % | 40 % | 10 % |
| 2–15 | 75 % | 20 % | 5 % |

A domain whose share is larger than what it holds is repeated; a smaller share takes a different random part each epoch.
For epochs 7–15 the lists were rebuilt with the baniguru data added, **keeping the same hours per epoch**, so the
learning-rate schedule did not change. The bigger pool is simply sampled more thinly.

## 5. Training command

```bash
python zipformer/train.py --world-size 1 --num-epochs 15 --use-bf16 1 \
  --exp-dir exp-v1 --bpe-model lang/chars.model \
  --causal 1 --chunk-size 16,32,64,-1 --left-context-frames 64,128,256,-1 \
  --use-transducer 1 --use-ctc 1 --ctc-loss-scale 0.2 \
  --base-lr 0.045 --lr-epochs 3.5 --lr-batches 7500 \
  --max-duration 750 --num-buckets 30 --enable-musan 0 --num-workers 10 \
  --save-every-n 4000 --keep-last-k 20 --average-period 200 --manifest-dir epochs
```

- Optimizer ScaledAdam, Eden schedule (icefall defaults apart from the values above).
- Random chunk size (16, 32 or 64 frames = 0.32, 0.64 or 1.28 s, or full) and matching left context, so one model runs at
  any of these delays.
- Auto-resume from the newest checkpoint after a crash; on out-of-memory the batch size (`--max-duration`) is lowered
  by 100 s.

## 6. Final model

- **Average of epochs 12 to 15** (chosen on dev; the test set was scored once).
- Exported for sherpa-onnx as a streaming transducer: **chunk 32 frames (0.64 s), left context 256 frames (5.1 s)**.
  fp32 (262 MB) and int8 (71 MB, MatMul weights only).

**Decoding:** `modified_beam_search`, 4 paths, **blank penalty 1.0**, no language model. Greedy decoding with no blank
penalty drops many words (kirtan WER about 37 % instead of 21 %). When decoding a finished clip, add about 2 s of
silence at the end.

## 7. Results (test split, streaming, WER / CER %)

| Test set | PyTorch | int8 ONNX |
|---|---|---|
| Kirtan | 21.3 / 13.7 | 22.3 / 14.7 |
| Sehaj path | 12.8 / 7.0 | 13.6 / 7.7 |
| Nitnem | 0.96 / 0.60 | 0.89 / 0.59 |

Dev kirtan WER by epoch: 52.4 (epoch 6, greedy), 38.0 (9, greedy), 31.7 (11, beam), 25.0 (15, beam),
21.2 (average of 12–15, beam).

## 8. Scripts

All in [scripts/](scripts/). They are the scripts used for the run, with paths left as they were (`/work`, `/data`): change them for your machine.

| Script | Step |
|---|---|
| `zf_steps_v1.sh` | every command in order (read it, do not run it as one script) |
| `extract_v2_v3.py`, `extract_v4.py` | parquet sets to per-set lists of good clips |
| `second_listen.py` | flag kirtan clips with a missing heading or a cut inside a word |
| `zf_v1_lists.py` | training lists: cleaning, held-out recordings, text rules, Sukhmani cut |
| `wrap_audio_frontend.py`, `zf_split_long.py`, `zf_split_filter.py` | split kirtan clips over 30 s at word gaps, keep the good pieces |
| `zf_tokenizer.py` | character tokenizer |
| `zf_prep_feats.py`, `zf_prep_baniguru.py` | fbank features at three speeds |
| `bg_overlap_check.py` | check the added data for dev/test recordings |
| `zf_epochs.py`, `zf_epochs_v1b.py` | one mixed list per epoch (1-6, then 7-15) |
| `zf_patch_icefall.py` | our changes to icefall |
| `zf_run_v1.sh` | features, epoch lists, training with auto-resume |
| `zf_devlist.py`, `zf_testlist.py`, `zf_swapfix.py` | dev and test lists, and the fix made during epoch 1 |
| `zf_final_score.sh`, `zf_score.py`, `zf_sherpa_eval.py` | scoring in PyTorch and ONNX |

## Not included

- Audio and training lists: request access to the datasets on Hugging Face. They are gated and non-commercial.
- The full list of held-out benchmark videos: `exclude.example.json` has only the six public dev/test recordings. Add your own test videos.

## License

The code is Apache-2.0, like icefall. The datasets and the model have their own licenses on Hugging Face.
