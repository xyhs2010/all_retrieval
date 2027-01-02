#!/bin/bash
# remaining selection diag + train with 3-route linear retrieval (union) truncation
cd /root/all_retrieval
while kill -0 286910 2>/dev/null; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
dg() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py --eval-only --mode router --K 4096 "$@" \
  --res-file exam/router_init/results_keepdiag_$tag.json > exam/router_init/keepdiag_$tag.log 2>&1; }
dg union2_thr --act-grid 1:0.32,1:0.16,1:0.08 --keep-by union --cand-mult 2 --keep-mode thresh
dg union2_k08 --act-grid 1:0.08 --keep-by union --cand-mult 2
dg absc_thr   --act-grid 1:0.32,1:0.16 --keep-by absc --keep-mode thresh
U="--mode act --K 4096 --beta-max 1 --steps 400 --lr 1e-3 --lora-exp 8 --keep-by union --cand-mult 3 --keep-eval 1,0.32,0.16,0.08"
tr union16_exp8  $U --keep-train 0.16
tr union08_exp8  $U --keep-train 0.08 --keep-sel 0.08
echo Q10_DONE > exam/router_init/exam1_q10.done
