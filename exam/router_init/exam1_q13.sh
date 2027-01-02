#!/bin/bash
# test-set (LAMBADA/PIQA/HellaSwag2000/ARC) of best union3+thresh KD ckpt at keep 0.16 / 0.08
cd /root/all_retrieval
until [ -f exam/router_init/exam1_q12.done ]; do sleep 30; done
R=/root/autodl-tmp/data/router_init
te() { tag=$1; shift; .venv/bin/python exam/router_init/exam1_train.py --test-only --dev-n 10 "$@" \
  --res-file exam/router_init/test_$tag.json >> exam/router_init/test_e1.log 2>&1; }
T="--mode act --K 4096 --lora-exp 8 --keep-by union --cand-mult 3 --keep-mode thresh"
te kd1_k16 $T --keep-sel 0.16 --init-dir $R/e1_uthr16_kd1/best
te kd1_k08 $T --keep-sel 0.08 --init-dir $R/e1_uthr16_kd1/best
te union3thr_k16_untrained $T --keep-sel 0.16
echo Q13_DONE >> exam/router_init/test_e1.log
