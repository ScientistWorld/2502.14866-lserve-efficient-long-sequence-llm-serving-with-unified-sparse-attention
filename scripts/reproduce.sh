#!/bin/bash
# Reproduce the gym end to end inside the container (no internet needed once
# scripts/download.sh has run on a node with internet).
#
#   1. LServe offline head calibration on the visible episodes + manifest
#   2. baseline manifests
#   3. evaluate every method on the visible episodes  -> scoring/scores.json
#   4. train slice                                    -> scoring/scores_train.json
#   5. hidden test slice                              -> scoring/scores_test.json
#
# A GPU makes this take minutes; on one CPU core it takes a few hours.

set -e

cd /home/user

bash scripts/download.sh
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
