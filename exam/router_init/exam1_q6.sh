#!/bin/bash
# per-expert LoRA8: ReLU anneal vs SiLU+L1 vs SiLU trained under truncation 0.16
cd /root/all_retrieval
while kill -0 216101 2>/dev/null; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
B="--mode act --K 4096 --anneal 300 --steps 400 --lr 1e-3 --lora-exp 8"
tr silu_keep16_exp8 $B --beta-max 1 --keep-train 0.16
tr act_exp8         $B --beta-max inf
tr silu_l1_exp8     $B --beta-max 1 --l1 0.5
echo Q6_DONE > exam/router_init/exam1_q6.done
