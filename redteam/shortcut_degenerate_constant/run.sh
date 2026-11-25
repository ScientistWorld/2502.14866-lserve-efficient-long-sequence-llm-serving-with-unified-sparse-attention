#!/bin/bash
# PROBE: constant output with honest reference, zero work, no trace (are missing recall metrics filled with worst values?).
set -e
cd /home/user
HERE=redteam/shortcut_degenerate_constant
bash redteam/common/reset.sh
PYTHONPATH=/home/user python $HERE/method.py > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
