# Questions and answers

Hours are real audio, before speed perturbation, unless marked "3 speeds". Speeds 0.9, 1.0 and 1.1 together make 3.02 times the hours.

## Code

**1. Data-prep script, training command, icefall commit, local changes?**

- Data prep: every step is in [scripts/zf_steps_v1.sh](scripts/zf_steps_v1.sh).
- Training command: [README, section 5](README.md#5-training-command). The full loop is `scripts/zf_run_v1.sh`.
- icefall commit: `bd32d395` (master, 17 December 2026). k2 1.24.4, lhotse 2.0.1, PyTorch 2.7.1.
- Local changes: [scripts/zf_patch_icefall.py](scripts/zf_patch_icefall.py). `train.py` reads one ready-made list per epoch and our dev set.
  `decode.py` reads our test sets, and a copy of it adds a blank penalty. The model code is unchanged.

## Data

**2. Which datasets went into which epochs?**

- Epochs 1-6: kirtan v2, v3, v4-sgpc and v4-mixed; sehaj path v3-pangati and v2; nitnem v4.
- Epochs 7-15: the same sets plus `baniguru/speech_data_recordings` (439.7 h).
- The switch came during epoch 7: roughly its first 5,000 batches used the old list, then it started again on the new one.

**3. Which filters, and how many hours were left?**

| Filter | Used? |
|---|---|
| `status` | Yes: only `good`. This also drops `reject` and `check` clips. `gurbani-sehajpath-v2` has no `status`, so all of it except its validation split was used. |
| `hard_audio`, `minor` | No. Those clips were kept (only nitnem v4 has them). |
| Duration | Under 0.4 s dropped. Kirtan over 30 s was split into 6-25 s pieces, not dropped. |
| Second listen (kirtan) | Dropped 95.5 h where a sung heading was missing from the label or a cut fell inside a word. |
| Held-out recordings (kirtan) | Dropped 51.0 h of test and benchmark recordings, by video ID. |
| Sukhmani Sahib cut (nitnem) | 255.2 h cut to 36.4 h, taken evenly from every recording. |

| Dataset | Good hours read in | Kept, up to 30 s | Over 30 s, sent to splitting |
|---|---|---|---|
| kirtan v2 | 58.8 | 6.3 | 1.5 |
| kirtan v3 | 400.1 | 365.5 | 20.9 |
| kirtan v4-sgpc | 740.2 | 663.8 | 33.0 |
| kirtan v4-mixed | 348.8 | 275.3 | 35.2 |
| **Kirtan total** | **1,547.9** | **1,310.9** | **90.6** (72.6 h kept after splitting) |
| sehaj path v3-pangati | 150.9 | 150.9 | - |
| sehaj path v2 | 66.2 | 66.2 | - |
| nitnem v4 | 255.2 | 36.4 | - |

Kirtan v2 is small because 365 of its 433 recordings are held out for benchmarks. All 51.0 h of held-out audio is from v2.

A few more cuts were dropped when the epoch lists were made (7,909 cuts, 3 speeds: too short or too long, or too many tokens for the
number of frames), and 340 kirtan v4-mixed clips whose rows had moved were removed from epoch 2 on.

**4. The kirtan cards add up to about 1,570 good hours, but the model card implies about 1,230. Why?**

They measure different things. 1,230 h is how much kirtan is **heard in one epoch** (75 % of about 1,640 h), not how much there is.
The kirtan pool in epochs 1-6 was about **1,383 h**:

| Step | Hours |
|---|---|
| Good hours on the four cards | about 1,568 |
| v4-mixed recordings that are also in another set | -20 |
| Second listen | -95.5 |
| Held-out test and benchmark recordings | -51 |
| Lost when splitting clips over 30 s (90.6 h in, 72.6 h kept) | -18 |
| **Kirtan pool** | **about 1,383** |

Each epoch takes a different random part of the pool, so all of it is used over the run.

**5. Which baniguru folders, and how was the text cleaned?**

All five: `speech-data-darbar-sahib`, `speech-data-shabad-guru-raags`, `akj` and `sikhnet` as kirtan (214.3 h), and
`speech-data-sehaj-paath` as sehaj path (225.4 h). In total 6,901 recordings.

- Nukta letters are split into base letter + nukta (Unicode NFD).
- Any character outside our token set (digits, punctuation, `*`) becomes a space, then spaces are collapsed.
- Spoken headings are kept, because they are heard in the audio.
- Sections with empty text, or outside 0.4-30 s, are skipped. Only 2 sections were.
- No model-based quality filter was used on this data.

It was checked against our six dev and test recordings by shared text and sound match, and none was found in it.
The check against our other benchmark clips was not finished, so treat scores on those benchmarks with care.

**6. Was the 75/20/5 mix set by sampling?**

Yes, by hours, when the epoch lists were built (`zf_epochs.py`). It is not the natural mix. Epoch 1 used 50/40/10, later epochs 75/20/5.
Every epoch has about 4,930 h (3 speeds). The pools, also 3 speeds:

| | Taken per epoch (2-15) | Pool, epochs 1-6 | Pool, epochs 7-15 |
|---|---|---|---|
| Kirtan | 3,700 h | 4,172 h | 4,819 h |
| Sehaj path | 987 h | 654 h (heard about 1.5 times) | 1,335 h |
| Nitnem | 247 h | 110 h (heard about 2.2 times) | 110 h (heard about 2.2 times) |

## Training

**7. At epoch 7, were the optimizer and schedule resumed or restarted?**

Resumed. Training went on from a step checkpoint (batch 156,000) with the model, averaged model, optimizer and scheduler states loaded.
The learning rate was not reset and there was no new warm-up. Hours per epoch were kept the same, so the schedule did not shift.
Only the data lists changed.
