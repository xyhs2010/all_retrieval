#!/bin/bash
# linear-compliant (keep by z) SiLU sparsity: + dense compensator, English-only, low lr, SiLU+L1
cd /root/all_retrieval
while kill -0 259215 2>/dev/null; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
B="--mode act --K 4096 --beta-max 1 --steps 400 --lr 1e-3 --lora-exp 8 --keep-by z --keep-train 0.16"
tr silu_z16_comp64 $B --comp 64
tr silu_z16_exp8_en $B --train-spans 0:440,1101:1878,3652:4488
tr silu_z16_exp8_lowlr --mode act --K 4096 --beta-max 1 --steps 600 --lr 3e-4 --lr-lora 1e-4 --lora-exp 8 --keep-by z --keep-train 0.16
tr silu_l1_exp8   --mode act --K 4096 --anneal 300 --steps 400 --lr 1e-3 --lora-exp 8 --beta-max 1 --l1 0.5
echo Q8_DONE > exam/router_init/exam1_q8.done
