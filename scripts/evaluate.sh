#!/bin/bash
# Standard evaluation entry point: scores every method on disk
# (checkpoints/<name>.policy.json) on the visible episodes and writes
# scoring/scores.json. Uses only eval/ and data/ (never imports method/;
# each policy is loaded by name from its manifest inside isolated workers).
#
# Usage:
#   bash scripts/evaluate.sh [--checkpoints-dir DIR] [--scores PATH] [--device cpu|cuda]

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate --scores scoring/scores.json "$@"
