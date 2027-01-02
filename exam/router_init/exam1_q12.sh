#!/bin/bash
# union3+thresh truncation training: fight NLL drift (KD to normal / low lr)
cd /root/all_retrieval
until [ -f exam/router_init/exam1_q11.done ]; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
U="--mode act --K 4096 --beta-max 1 --lora-exp 8 --keep-by union --cand-mult 3 --keep-mode thresh --keep-eval 1,0.16,0.08 --keep-train 0.16"
tr uthr16_kd1   $U --steps 300 --lr 1e-3 --kd 1.0
tr uthr16_kd3.0 $U --steps 300 --lr 1e-3 --kd 3.0      
echo Q12_DONE > exam/router_init/exam1_q12.done
