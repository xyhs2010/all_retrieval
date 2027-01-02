#!/bin/bash
# SiLU + train under truncation (linear-compliant: rank by signed z) + per-expert LoRA
cd /root/all_retrieval
while kill -0 236829 2>/dev/null; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
B="--mode act --K 4096 --beta-max 1 --steps 400 --lr 1e-3 --lora-exp 8 --keep-by z"
tr eval_keep16_by_z --eval-only --mode act --K 4096 --lora-exp 8 --keep-by z --keep-eval 0.32,0.16 --init-dir $R/e1_silu_keep16_exp8/best
tr silu_z16_exp8  $B --keep-train 0.16
tr silu_z16_exp8_en $B --keep-train 0.16 --train-spans 0:440,1101:1878,3652:4488
tr silu_z16_exp8_lowlr --mode act --K 4096 --beta-max 1 --steps 600 --lr 3e-4 --lr-lora 1e-4 --lora-exp 8 --keep-by z --keep-train 0.16
tr act_exp8       --mode act --K 4096 --anneal 300 --steps 400 --lr 1e-3 --lora-exp 8 --beta-max inf
tr silu_l1_exp8   --mode act --K 4096 --anneal 300 --steps 400 --lr 1e-3 --lora-exp 8 --beta-max 1 --l1 0.5
echo Q7_DONE > exam/router_init/exam1_q7.done
