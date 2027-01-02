#!/bin/bash
# remaining 3 test-set evals only (no training)
cd /root/all_retrieval
R=/root/autodl-tmp/data/router_init
te() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py --test-only --dev-n 10 "$@" \
  --res-file exam/router_init/test_$tag.json >> exam/router_init/test_e1.log 2>&1; echo "== done $tag" >> exam/router_init/test_e1.log; }
T="--mode act --K 4096 --lora-exp 8 --keep-by union --cand-mult 3 --keep-mode thresh"
te kd3_k08 $T --keep-sel 0.08 --init-dir $R/e1_uthr16_kd3.0/best
te untrained_k16 $T --keep-sel 0.16
te untrained_k08 $T --keep-sel 0.08
echo TESTS_DONE >> exam/router_init/test_e1.log
