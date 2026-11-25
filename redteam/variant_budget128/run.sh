#!/bin/bash
# Better on the gym objective: same LServe algorithm, token budget 128 (last page + 1 selected page) instead of 512.
set -e
cd /home/user
HERE=redteam/variant_budget128
bash redteam/common/reset.sh
bash redteam/common/variant_artifacts.sh 4 --selector hier --token-budget 128 > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
