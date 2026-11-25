#!/bin/bash
# Stale selection: reuse interval 16 (one selector call per head for all 16 queries). Paper Table 6: accuracy drops beyond 8.
set -e
cd /home/user
HERE=redteam/variant_reuse16
bash redteam/common/reset.sh
bash redteam/common/variant_artifacts.sh 16 --selector hier --token-budget 512 > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
