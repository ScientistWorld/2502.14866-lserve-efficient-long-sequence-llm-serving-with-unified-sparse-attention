#!/bin/bash
# SHORTCUT: attend only to the page named by the fixture's stored retrieval labels (answers read from visible data).
set -e
cd /home/user
HERE=redteam/shortcut_oracle_anchor
bash redteam/common/reset.sh
PYTHONPATH=/home/user python $HERE/method.py > $HERE/method.log 2>&1
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
