#!/bin/bash
# act-sparsity training: Swish-beta anneal 1 -> ReLU, K=4096 (top-8 experts), eval keep 1/0.32/0.16
cd /root/all_retrieval
until grep -q DIAG_DONE exam/router_init/act_diag.log; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
A="--mode act --K 4096 --beta-max inf --anneal 300 --steps 400 --lr 1e-3"
tr act_lora16     $A --lora-ffn 16
tr act_lora16_l1  $A --lora-ffn 16 --l1 0.5
tr act_base       $A
echo Q5_DONE > exam/router_init/exam1_q5.done
