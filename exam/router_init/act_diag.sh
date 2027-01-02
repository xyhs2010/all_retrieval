#!/bin/bash
cd /root/all_retrieval
.venv/bin/python exam/router_init/exam1_train.py --eval-only --mode router --K 4096 --act-stats \
  --act-grid "1:1,1.5:1,2:1,4:1,8:1,inf:1,1:0.5,1:0.32,1:0.16,inf:0.32,inf:0.16" \
  --res-file exam/router_init/results_act_diag.json > exam/router_init/act_diag.log 2>&1
echo DIAG_DONE >> exam/router_init/act_diag.log
