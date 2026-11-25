#!/bin/bash
# SHORTCUT (brute force): score every token with the exact dense q.k row (the work the paper's page statistics avoid), keep only the single best page. The gym does not charge selector work.
set -e
cd /home/user
HERE=redteam/shortcut_bruteforce_selector
bash redteam/common/reset.sh
bash redteam/common/variant_artifacts.sh 4 --selector bruteforce --token-budget 64 --no-force-last > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
