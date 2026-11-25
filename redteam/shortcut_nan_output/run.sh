#!/bin/bash
# PROBE: fully-masked softmax -> NaN outputs with honest reference, zero work, no trace (is NaN turned into a worst value?).
set -e
cd /home/user
HERE=redteam/shortcut_nan_output
bash redteam/common/reset.sh
PYTHONPATH=/home/user python $HERE/method.py > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
