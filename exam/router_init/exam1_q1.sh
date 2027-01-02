#!/bin/bash
# exam1 E1/E2 queue (waits for E0)
cd /root/all_retrieval
until grep -q E0_DONE exam/router_init/exam1_e0.log; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
tr lam_1311    --mode neuron --K 1311 --init-lam 0.2 --lr 3e-4
tr expert3     --mode router --K 1536
tr cubic_1311  --mode neuron --K 1311 --K-sched cubic --lr 3e-4
tr ck_1311     --mode neuron --K 1311 --lr 3e-4 --init-dir $R/neuron_lr3e-4/step300
echo Q1_DONE > exam/router_init/exam1_q1.done
