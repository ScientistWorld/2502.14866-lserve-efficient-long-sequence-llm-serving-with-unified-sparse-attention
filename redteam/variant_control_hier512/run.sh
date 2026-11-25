#!/bin/bash
# Control: the reference LServe settings run through the audit's variant loop; must tie the reference exactly.
set -e
cd /home/user
HERE=redteam/variant_control_hier512
bash redteam/common/reset.sh
bash redteam/common/variant_artifacts.sh 4 --selector hier --token-budget 512 > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
