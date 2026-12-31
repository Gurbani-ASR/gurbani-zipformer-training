#!/bin/bash
# Final scoring on the A100 GPU (training has finished). Decoding: streaming chunk 32 / left 256,
# modified beam search 4, blank penalty 1.0. MODE=dev: epochs 12-15 + averaged 12-15. MODE=test: one model.
cd /work/icefall/egs/gurbani/ASR
export PYTHONPATH=/work/icefall:${PYTHONPATH:-} OMP_NUM_THREADS=4 ZF_BLANK_PENALTY=1.0
D=/work/feats-dev2; T=/work/feats-test
dec() { # epoch avg avgmodel sets tag
  ZF_TEST_SETS=$4 python zipformer/decode_bp.py --epoch $1 --avg $2 --use-averaged-model $3 \
  --exp-dir /work/exp-v1 --bpe-model /work/lang/chars.model --causal 1 --chunk-size 32 --left-context-frames 256 \
  --use-transducer 1 --use-ctc 1 --decoding-method modified_beam_search --beam-size 4 --max-duration 300 \
  --manifest-dir $D > /work/final-$5.log 2>&1 || echo "FAILED $5"; }
DEVSETS=dev-kirtan=$D/cuts_kirtan.jsonl.gz,dev-sehaj=$D/cuts_sehaj.jsonl.gz,dev-nitnem=$D/cuts_nitnem.jsonl.gz
TESTSETS=test-kirtan=$T/cuts_kirtan.jsonl.gz,test-sehaj=$T/cuts_sehaj.jsonl.gz,test-nitnem=$T/cuts_nitnem.jsonl.gz
if [ "$1" = dev ]; then
  for e in 12 13 14 15; do dec $e 1 0 $DEVSETS dev-e$e & done
  dec 15 4 1 $DEVSETS dev-avg12to15 &
  wait; echo DEV_DONE
else
  dec $2 $3 $4 $TESTSETS test-$5; echo TEST_DONE
fi
