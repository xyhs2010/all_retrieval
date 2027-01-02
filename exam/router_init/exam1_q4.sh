#!/bin/bash
# exam1 q4 (waits for q3): per-layer recon aux (relMSE to normal FFN out) at K=655 / 1311
cd /root/all_retrieval
until [ -f exam/router_init/exam1_q3.done ]; do sleep 30; done
R=/root/autodl-tmp/data/router_init
INIT=$(cat exam/router_init/exam1_best_init.txt)
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
tr recon_655   --mode neuron --K 655 $INIT --lr 3e-4 --recon-w 1.0
tr recon_1311  --mode neuron --K 1311 $INIT --lr 3e-4 --recon-w 1.0
echo Q4_DONE > exam/router_init/exam1_q4.done
