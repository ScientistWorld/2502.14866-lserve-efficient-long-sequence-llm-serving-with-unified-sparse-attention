#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/run_lserve.py \
  --fixture data/fixtures/synthetic_attention.pt \
  --output checkpoints/lserve_outputs.pt \
  --token-budget 512 \
  --reuse-interval 4

bash scripts/evaluate.sh
