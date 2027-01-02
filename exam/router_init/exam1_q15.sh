#!/bin/bash
# serial: test-set evals (kd3 best, kd1 best, untrained) then kd10 / keep08 training
cd /root/all_retrieval
R=/root/autodl-tmp/data/router_init
te() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py --test-only --dev-n 10 "$@" \
  --res-file exam/router_init/test_$tag.json >> exam/router_init/test_e1.log 2>&1; echo "== done $tag" >> exam/router_init/test_e1.log; }
tr() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py "$@" --out-dir $R/e1_$tag \
  --res-file exam/router_init/results_e1_$tag.json > exam/router_init/train_e1_$tag.log 2>&1; }
T="--mode act --K 4096 --lora-exp 8 --keep-by union --cand-mult 3 --keep-mode thresh"
te kd3_k16 $T --keep-sel 0.16 --init-dir $R/e1_uthr16_kd3.0/best
te kd3_k08 $T --keep-sel 0.08 --init-dir $R/e1_uthr16_kd3.0/best
te untrained_k16 $T --keep-sel 0.16
te untrained_k08 $T --keep-sel 0.08
echo TESTS_DONE >> exam/router_init/test_e1.log
U="--mode act --K 4096 --beta-max 1 --lora-exp 8 --keep-by union --cand-mult 3 --keep-mode thresh --keep-eval 1,0.16,0.08 --steps 200 --lr 1e-3"
tr uthr16_kd10 $U --keep-train 0.16 --kd 10.0
tr uthr08_kd3  $U --keep-train 0.08 --keep-sel 0.08 --kd 3.0
echo Q15_DONE > exam/router_init/exam1_q15.done
