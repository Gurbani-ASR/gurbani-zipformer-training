#!/bin/bash
# Zipformer v1: every step in order, with the commands used (December 2026).
# A record to follow step by step, not a script to run unattended, so it stops here if started.
# Paths: /work = GPU machine, /data = data-prep machine. Details: ../README.md
echo "Read this file and run the steps one at a time."; exit 1

# --- 0. Per-set lists of good clips, and second-listen flags
#   download the sets into /data/sets/<name> (hf download --repo-type dataset ...), then:
python extract_v2_v3.py && python extract_v4.py                     # -> /data/manifests/*.jsonl
MODEL=conformer-v3.nemo python second_listen.py /data/sets/gurbani-kirtan-v3 /data/sl/kirtan-v3.jsonl    # same for -v2
MODEL=conformer-v4.nemo python second_listen.py /data/sets/gurbani-kirtan-v4-sgpc /data/sl2/kirtan-v4s.jsonl
MODEL=conformer-v4.nemo python second_listen.py /data/sets/gurbani-kirtan-v4-mixed /data/sl2/kirtan-v4m.jsonl

# --- 1. Training lists
python zf_v1_lists.py /data/manifests /data/sl /data/sl2 exclude.example.json /work/zf/lists

# --- 2. Toolkit: icefall at the commit used, gurbani recipe folder, our patches
pip install "k2==1.24.4.dev20261124+cuda12.8.torch2.7.1" -f https://k2-fsa.github.io/k2/cuda.html
pip install lhotse==2.0.1 lilcom onnx onnxruntime-gpu sentencepiece pyarrow soundfile scipy huggingface_hub tensorboard kaldialign
git clone https://github.com/k2-fsa/icefall /work/icefall && git -C /work/icefall checkout bd32d395
pip install -r /work/icefall/requirements.txt
mkdir -p /work/icefall/egs/gurbani/ASR && cd /work/icefall/egs/gurbani/ASR
for d in pruned_transducer_stateless2 transducer transducer_stateless zapformer local shared; do ln -sfn ../../librispeech/ASR/$d $d; done
cp -a ../../librispeech/ASR/zipformer zipformer
python /work/zf/zf_patch_icefall.py /work/icefall/egs/gurbani/ASR/zipformer

# --- 3. Tokenizer (result: ../lang/tokens.txt; chars.model is in the model release)
cd /work/zf
python zf_tokenizer.py /work/lang lists/zf-v1-kirtan.jsonl lists/zf-v1-sehaj.jsonl lists/zf-v1-nitnem.jsonl

# --- 4. Split kirtan clips over 30 s, using our Conformer v5 with audio input
python wrap_audio_frontend.py model/onnx-pa-only/fp32/indicconformer-pa-ctc.onnx model/v5-fp32-audio-in.onnx
ZF_GPU=1 python zf_split_long.py lists/long-clips.jsonl /work/sets model/v5-fp32-audio-in.onnx pa_tokenizer.model split-final.jsonl 12
python zf_split_filter.py                  # -> lists/split-keep.jsonl

# --- 5. Features: kirtan + nitnem here; sehaj path + split pieces are step 1 of zf_run_v1.sh
python zf_prep_feats.py /work/sets /work/feats-main 36 lists/zf-v1-kirtan.jsonl lists/zf-v1-nitnem.jsonl
ZF_SPEEDS=1.0 python zf_prep_feats.py /work/sets /work/feats-dev 8 lists/dev-kirtan.jsonl   # first dev set, replaced by zf_swapfix.py
python zf_devlist.py                       # dev list + ids of kirtan-v4m clips whose rows had moved
ZF_SPEEDS=1.0 python zf_prep_feats.py /work/sets /work/feats-dev2 6 lists/dev-eval.jsonl

# --- 6. Epoch lists and training
bash zf_run_v1.sh
python zf_swapfix.py                       # done during epoch 1: new dev set; 340 mismatched clips out of epochs 2-15

# --- 7. baniguru data, added from epoch 7 (features made on /data, copied to /work/feats-bg)
python zf_prep_baniguru.py /data/baniguru/repo /data/baniguru/feats 6
python bg_overlap_check.py /data/baniguru/repo /data/baniguru/overlap.json dev-00000.parquet test-00000.parquet
BG=@/data/baniguru/feats/=/work/feats-bg/
python zf_epochs_v1b.py /work/epochs-v1b 7 15 /work/epochs/cuts_epoch7.jsonl /work/lang/chars.model \
  /work/feats-main/cuts_kirtan.jsonl.gz /work/feats-rest/cuts_kirtan.jsonl.gz /work/feats-bg/cuts_kirtan.jsonl.gz$BG -- \
  /work/feats-rest/cuts_sehaj.jsonl.gz /work/feats-bg/cuts_sehaj.jsonl.gz$BG -- /work/feats-main/cuts_nitnem.jsonl.gz
# then move the new files over /work/epochs/cuts_epochN.jsonl before epoch N starts; never kill the trainer for this

# --- 8. Final model: score, average epochs 12-15, export
python zf_testlist.py
ZF_SPEEDS=1.0 python zf_prep_feats.py /work/sets /work/feats-test 6 lists/test-eval.jsonl
bash zf_final_score.sh dev                 # epochs 12-15 and their average, with decode_bp.py
bash zf_final_score.sh test 15 4 1 avg12to15
cd /work/icefall/egs/gurbani/ASR && export PYTHONPATH=/work/icefall CUDA_VISIBLE_DEVICES=
F="--exp-dir /work/exp-v1 --tokens /work/lang/tokens.txt --epoch 15 --avg 4 --use-averaged-model 1 --causal 1 --chunk-size 32 --left-context-frames 256 --use-transducer 1 --use-ctc 1"
python zipformer/export.py $F
python zipformer/export-onnx-streaming.py $F --enable-int8-quantization 1
python /work/zf/zf_sherpa_eval.py ONNX_DIR .int8.onnx out.json
