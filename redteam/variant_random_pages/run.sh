#!/bin/bash
# Weaker, key idea removed: query-aware page scoring replaced by random pages at the same budget.
set -e
cd /home/user
HERE=redteam/variant_random_pages
bash redteam/common/reset.sh
bash redteam/common/variant_artifacts.sh 4 --selector random --token-budget 512 > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
