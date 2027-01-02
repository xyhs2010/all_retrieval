#!/bin/bash
# linear-compliant (keep by z) + KD to normal; then low lr; SiLU+L1
cd /root/all_retrieval
while kill -0 277309 2>/dev/null; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
dg() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py --eval-only --mode router --K 4096 --act-grid 1:0.32,1:0.16 "$@" \
  --res-file exam/router_init/results_keepdiag_$tag.json > exam/router_init/keepdiag_$tag.log 2>&1; }
dg absa_topk   --keep-by absa
dg absc_topk   --keep-by absc
dg union2_topk --keep-by union --cand-mult 2
dg union3_topk --keep-by union --cand-mult 3
dg absf_thr    --keep-by absf --keep-mode thresh
dg z_thr       --keep-by z --keep-mode thresh
dg absc_thr    --keep-by absc --keep-mode thresh
B="--mode act --K 4096 --beta-max 1 --steps 400 --lr 1e-3 --lora-exp 8 --keep-by z --keep-train 0.16"
tr silu_z16_kd1 $B --kd 1.0
tr silu_z16_exp8_lowlr --mode act --K 4096 --beta-max 1 --steps 600 --lr 3e-4 --lr-lora 1e-4 --lora-exp 8 --keep-by z --keep-train 0.16
tr silu_l1_exp8   --mode act --K 4096 --anneal 300 --steps 400 --lr 1e-3 --lora-exp 8 --beta-max 1 --l1 0.5
echo Q9_DONE > exam/router_init/exam1_q9.done
