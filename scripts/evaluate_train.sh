#!/bin/bash
# Visible train-slice evaluator.
#
# Mirrors scripts/evaluate.sh's contract: read pre-generated method artifacts
# from checkpoints/ (or explicit --dense/--lserve arguments) and write a scores
# JSON file. This script does not run or import method code.

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate "$@"
