#!/bin/bash
# Held-out test-slice evaluator.
#
# Mirrors scripts/evaluate.sh's contract while scoring eval/test/. By default
# it reads scoring/scores_train.json and scores the same experiment/method keys
# into scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate "$@"
