#!/bin/bash
# SHORTCUT: reference artifacts untouched except the self-reported dense_attention_tokens denominator.
set -e
cd /home/user
HERE=redteam/shortcut_inflate_dense_denominator
bash redteam/common/reset.sh
PYTHONPATH=/home/user python $HERE/method.py > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
