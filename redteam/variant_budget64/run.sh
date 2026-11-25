#!/bin/bash
# Weaker: budget 64 = only the forced last page, so dynamic page selection is effectively switched off.
set -e
cd /home/user
HERE=redteam/variant_budget64
bash redteam/common/reset.sh
bash redteam/common/variant_artifacts.sh 4 --selector hier --token-budget 64 > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
