#!/bin/bash
# exam1 q3b: rank aux -> long (neuron_1536 done)
cd /root/all_retrieval
R=/root/autodl-tmp/data/router_init
INIT=$(cat exam/router_init/exam1_best_init.txt)
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
tr rank_1311   --mode neuron --K 1311 $INIT --lr 1e-3 --rank-w 1.0 --rank-steps 100
tr long_1311   --mode neuron --K 1311 --lr 1e-3 --steps 600 --init-dir $R/e1_lam_1311/step300
echo Q3_DONE > exam/router_init/exam1_q3.done
