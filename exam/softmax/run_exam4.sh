#!/bin/bash
cd /root/all_retrieval
LOG=exam/softmax/exam4_run.log
echo "START $(date)" >> $LOG
for l in $(seq 38 -1 0); do
  d=data/softmax/exam4/layer_$(printf %02d $l)
  if [ ! -f "$d/meta.json" ]; then
    .venv/bin/python exam/softmax/exam4_fit.py --layer $l --steps 120 --eval-every 20 --lr 1e-2 --lr-scale1 0.01 >> $LOG 2>&1 || { echo "TRAIN_FAIL layer=$l" >> $LOG; exit 1; }
  fi
done
.venv/bin/python exam/softmax/exam4_sweep.py --k-start 1 --max-k 40 >> $LOG 2>&1 || { echo "SWEEP_FAIL" >> $LOG; exit 1; }
echo "DONE $(date)" >> $LOG
