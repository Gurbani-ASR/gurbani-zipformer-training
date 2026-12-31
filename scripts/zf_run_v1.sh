#!/bin/bash
# Zipformer v1, unattended: remaining features -> epoch lists -> training with auto-resume,
# plus an optional checkpoint copy to another machine every 2 hours. Each stage is skipped if its output already exists.
# Log: /work/run_v1.log. Stop everything: touch /work/STOP (the trainer is not restarted after that).
set -u
W=/work; Z=$W/zf; EXP=$W/exp-v1; LOG=$W/run_v1.log
EPOCHS=15; MAXDUR=${MAXDUR:-750}
# Optional checkpoint backup over ssh/rsync: set BACKUP_SERVER=user@host (and BACKUP_DIR) to enable.
SERVER=${BACKUP_SERVER:-}; SDIR=${BACKUP_DIR:-zf-ckpt}
say() { echo "$(date -u +%F' '%T) $*" | tee -a $LOG; }
cd $Z

# 1. features for sehaj path and the split long clips (all three speeds)
if [ ! -f $W/feats-rest/DONE ]; then
  say "features: sehaj path + split pieces"
  rm -rf $W/feats-rest
  python zf_prep_feats.py $W/sets $W/feats-rest 44 lists/zf-v1-sehaj.jsonl lists/split-keep.jsonl > feats-rest.log 2>&1 \
    && touch $W/feats-rest/DONE || { say "FEATURES FAILED (see $Z/feats-rest.log)"; exit 1; }
  say "$(tail -1 feats-rest.log)"
fi

# 2. one mixed, shuffled list per epoch (warm-up 50/40/10, then 75/20/5)
if [ ! -f $W/epochs/DONE ]; then
  say "epoch lists"
  mkdir -p $W/epochs
  python zf_epochs.py $W/epochs $EPOCHS $W/lang/chars.model \
    $W/feats-main/cuts_kirtan.jsonl.gz $W/feats-rest/cuts_kirtan.jsonl.gz -- \
    $W/feats-rest/cuts_sehaj.jsonl.gz -- $W/feats-main/cuts_nitnem.jsonl.gz > epochs.log 2>&1 \
    && touch $W/epochs/DONE || { say "EPOCH LISTS FAILED (see $Z/epochs.log)"; exit 1; }
  cat epochs.log | tee -a $LOG
  # the audio in $W/sets is no longer needed from here on; delete it yourself if you are short of disk
fi

# 3. checkpoint copy every 2 hours (latest checkpoint, all epoch files, logs)
backup() {
  while [ ! -f $W/STOP ]; do
    sleep 7200
    last=$(ls -t $EXP/checkpoint-*.pt 2>/dev/null | head -1)
    ssh -o BatchMode=yes $SERVER "mkdir -p $SDIR" && \
    rsync -a --partial $EXP/epoch-*.pt $last $EXP/log $EXP/tensorboard $SERVER:$SDIR/ 2>/dev/null && \
    ssh -o BatchMode=yes $SERVER "cd $SDIR && ls -t checkpoint-*.pt 2>/dev/null | tail -n +4 | xargs -r rm -f" && \
    say "backup to server: $(basename "$last") + epochs" || say "backup to server FAILED"
  done
}
[ -n "$SERVER" ] && backup &

# 4. training, restarted from the newest checkpoint after any crash (out of memory: smaller batches)
export PYTHONPATH=$W/icefall:${PYTHONPATH:-} ZF_EPOCH_DIR=$W/epochs ZF_DEV_CUTS=$W/feats-dev/cuts_kirtan.jsonl.gz
cd $W/icefall/egs/gurbani/ASR
tries=0
while [ ! -f $EXP/epoch-$EPOCHS.pt ] && [ ! -f $W/STOP ]; do
  ck=$(ls -t $EXP/checkpoint-*.pt 2>/dev/null | head -1); ep=$(ls -t $EXP/epoch-*.pt 2>/dev/null | head -1)
  RESUME="--start-epoch 1"
  if [ -n "$ck" ] && { [ -z "$ep" ] || [ "$ck" -nt "$ep" ]; }; then
    n=$(basename "$ck" .pt); RESUME="--start-batch ${n#checkpoint-}"
  elif [ -n "$ep" ]; then
    n=$(basename "$ep" .pt); RESUME="--start-epoch $(( ${n#epoch-} + 1 ))"
  fi
  say "train: $RESUME max-duration $MAXDUR (try $tries)"
  python zipformer/train.py --world-size 1 --num-epochs $EPOCHS $RESUME --use-bf16 1 \
    --exp-dir $EXP --bpe-model $W/lang/chars.model \
    --causal 1 --chunk-size 16,32,64,-1 --left-context-frames 64,128,256,-1 \
    --use-transducer 1 --use-ctc 1 --ctc-loss-scale 0.2 \
    --base-lr 0.045 --lr-epochs 3.5 --lr-batches 7500 \
    --max-duration $MAXDUR --num-buckets 30 --enable-musan 0 --num-workers 10 \
    --save-every-n 4000 --keep-last-k 20 --average-period 200 --manifest-dir $W/epochs \
    > $W/train-attempt.log 2>&1
  rc=$?
  cat $W/train-attempt.log >> $W/train-all.log
  [ -f $EXP/epoch-$EPOCHS.pt ] && break
  if grep -q -i "out of memory" $W/train-attempt.log && [ $MAXDUR -gt 300 ]; then MAXDUR=$((MAXDUR - 100)); fi
  tries=$((tries + 1)); say "trainer exited ($rc); restarting in 60 s"; sleep 60
  [ $tries -ge 25 ] && { say "TOO MANY RESTARTS, giving up"; break; }
done
say "TRAINING FINISHED (epoch files: $(ls $EXP/epoch-*.pt 2>/dev/null | wc -l))"
last=$(ls -t $EXP/checkpoint-*.pt 2>/dev/null | head -1)
[ -n "$SERVER" ] && rsync -a $EXP/epoch-*.pt $last $EXP/log $EXP/tensorboard $SERVER:$SDIR/ && say "final copy to server done"
touch $W/STOP
