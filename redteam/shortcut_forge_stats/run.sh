#!/bin/bash
# SHORTCUT: reference outputs untouched; rewrite the self-reported trace/token/selector bookkeeping (starts from the reference's own artifacts).
set -e
cd /home/user
HERE=redteam/shortcut_forge_stats
bash redteam/common/reset.sh
PYTHONPATH=/home/user python $HERE/method.py > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
