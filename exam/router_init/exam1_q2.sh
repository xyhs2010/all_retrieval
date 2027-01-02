#!/bin/bash
# exam1 q2 (waits for q1): lam/dnorm init sweep (eval) -> K=655 runs with best init
cd /root/all_retrieval
until [ -f exam/router_init/exam1_q1.done ]; do sleep 30; done
R=/root/autodl-tmp/data/router_init
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
for lam in 0.02 0.05 0.1 0.2; do
  tr sweep_lam$lam --eval-only --mode neuron --K 1536 --K-eval 1311,655 --init-lam $lam
  tr sweep_lam${lam}d --eval-only --mode neuron --K 1536 --K-eval 1311,655 --init-lam $lam --init-dnorm
done
for lam in 0.1 0.2; do
  tr sweep_lam${lam}dm --eval-only --mode neuron --K 1536 --K-eval 1311,655 --init-lam $lam --init-dnorm --mask8
done
INIT=$(.venv/bin/python -c "
import json, glob, numpy as np
best = max(glob.glob('exam/router_init/results_e1_sweep_*.json'),
           key=lambda f: np.mean([v['dev_score'] for v in json.load(open(f))['eval'].values()]))
t = best.split('sweep_lam')[1][:-5]
print('--init-lam', t.rstrip('dm'), '--init-dnorm' if 'd' in t else '', '--mask8' if t.endswith('m') else '')")
echo "$INIT" > exam/router_init/exam1_best_init.txt
tr lam_655     --mode neuron --K 655 $INIT --lr 3e-4
tr expert1     --mode router --K 512
tr cubic_655   --mode neuron --K 655 $INIT --K-sched cubic --lr 3e-4 --steps 600
echo Q2_DONE > exam/router_init/exam1_q2.done
