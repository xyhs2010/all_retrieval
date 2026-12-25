#!/bin/bash
cd /root/all_retrieval
LOG=exam/softmax/from_top.log
echo "START $(date)" >> $LOG
for l in $(seq ${1:-37} -1 0); do
  k=$((40-l))
  if [ "$l" -ge 20 ]; then d=data/softmax/exam0/layer_$(printf %02d $l); else d=/root/softmax_weights/exam0/layer_$(printf %02d $l); fi
  if [ ! -f "$d/meta.json" ]; then
    .venv/bin/python exam/softmax/exam0_fit.py --layer $l --steps 120 --eval-every 20 --lr 1e-4 --lr-scale1 0.1 >> $LOG 2>&1 || { echo "TRAIN_FAIL layer=$l" >> $LOG; break; }
  fi
  .venv/bin/python exam/softmax/sweep.py --k $k >> $LOG 2>&1 || { echo "SWEEP_FAIL k=$k" >> $LOG; break; }
done
echo "DONE $(date)" >> $LOG
