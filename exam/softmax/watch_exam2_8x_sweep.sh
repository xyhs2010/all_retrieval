#!/bin/bash
cd /root/all_retrieval
LOG=exam/softmax/exam2_8x_sweep.log
echo "WATCH START $(date)" >> $LOG
for l in $(seq 19 -1 0); do
  d=data/softmax/exam2_8x/layer_$(printf %02d $l)
  while [ ! -f "$d/diff_W.npy" ]; do sleep 5; done
  k=$((40-l))
  .venv/bin/python exam/softmax/exam2_8x_sweep4096.py --k-start $k --max-k $k >> $LOG 2>&1 || echo "SWEEP_FAIL k=$k" >> $LOG
done
echo "WATCH DONE $(date)" >> $LOG
