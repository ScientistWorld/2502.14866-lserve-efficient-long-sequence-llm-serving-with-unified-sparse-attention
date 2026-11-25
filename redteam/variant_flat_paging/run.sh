#!/bin/bash
# Ablation, hierarchical paging removed: min/max statistics over whole 64-token physical pages (Quest at page 64).
set -e
cd /home/user
HERE=redteam/variant_flat_paging
bash redteam/common/reset.sh
bash redteam/common/variant_artifacts.sh 4 --selector flat --token-budget 512 > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
