#!/bin/bash
cd /root/all_retrieval
LOG=exam/softmax/exam4_8x.log
echo "START $(date)" >> $LOG
for l in $(seq 38 -1 0); do
  d=data/softmax/exam4_8x/layer_$(printf %02d $l)
  if [ ! -f "$d/meta.json" ]; then
    .venv/bin/python exam/softmax/exam4_fit_8x.py --layer $l --steps 150 --eval-every 25 --lr 1e-2 --lr-scale1 0.01 >> $LOG 2>&1 || { echo "TRAIN_FAIL layer=$l" >> $LOG; exit 1; }
  fi
  k=$((40-l))
  .venv/bin/python exam/softmax/exam4_8x_sweep.py --k-start $k --max-k $k >> $LOG 2>&1 || { echo "SWEEP_FAIL k=$k" >> $LOG; exit 1; }
done
echo "DONE $(date)" >> $LOG
