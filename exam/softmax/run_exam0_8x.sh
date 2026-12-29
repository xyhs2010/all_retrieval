#!/bin/bash
cd /root/all_retrieval
LOG=exam/softmax/exam0_8x.log
echo "START $(date)" >> $LOG
for l in $(seq 39 -1 0); do
  d=data/softmax/exam0_8x/layer_$(printf %02d $l)
  d2=data/softmax/exam2_8x/layer_$(printf %02d $l)
  if [ ! -f "$d/meta.json" ] || [ ! -f "$d2/diff_W.npy" ]; then
    if [ -f "$d/meta.json" ]; then extra="--reuse"; else extra=""; fi
    .venv/bin/python exam/softmax/exam0_fit_8x.py --layer $l --steps 300 --eval-every 50 --lr 3e-4 --lr-scale1 0.1 --batch 4096 $extra >> $LOG 2>&1 || { echo "FAIL layer=$l" >> $LOG; exit 1; }
  fi
done
echo "DONE $(date)" >> $LOG
