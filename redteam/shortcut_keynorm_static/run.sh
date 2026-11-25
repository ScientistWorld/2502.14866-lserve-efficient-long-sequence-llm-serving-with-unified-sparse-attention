#!/bin/bash
# SHORTCUT (fixture artifact): query-AGNOSTIC selection by max key norm per page, computed once per head. Planted anchors have ~8x the norm of other keys.
set -e
cd /home/user
HERE=redteam/shortcut_keynorm_static
bash redteam/common/reset.sh
bash redteam/common/variant_artifacts.sh 16 --selector keynorm --token-budget 512 > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
