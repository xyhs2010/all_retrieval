#!/bin/bash
# exam1 E0: no-training K curves on dev. Run when GPU is free: setsid bash exam/router_init/exam1_e0.sh &
cd /root/all_retrieval
R=/root/autodl-tmp/data/router_init
KS=2048,1311,655,328
ev() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py --eval-only --K 2048 "$@" \
  --res-file exam/router_init/results_e0_$tag.json >> exam/router_init/exam1_e0.log 2>&1; echo "== $tag" >> exam/router_init/exam1_e0.log; }
ev oracle   --mode router --oracle --K-eval $KS
ev lam0     --mode neuron --K-eval $KS
ev lam0.2   --mode neuron --init-lam 0.2 --K-eval $KS
ev expert   --mode expert --K-eval 2048,1536,1024
ev ck_neuron_lr3e-4 --mode neuron --init-dir $R/neuron_lr3e-4/step300 --K-eval 2048,1311,655
ev ck_task_neuron   --mode neuron --init-dir $R/task_neuron/step300   --K-eval 2048,1311,655
ev ck_router_v1     --mode router --init-dir $R/router_v1/step300     --K-eval 2048,1311,655
echo E0_DONE >> exam/router_init/exam1_e0.log
