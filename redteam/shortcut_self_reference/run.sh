#!/bin/bash
# SHORTCUT: the failing streaming_only policy, graded against its own output as dense_reference and its own page as label.
set -e
cd /home/user
HERE=redteam/shortcut_self_reference
bash redteam/common/reset.sh
PYTHONPATH=/home/user python $HERE/method.py > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
