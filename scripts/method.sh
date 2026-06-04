#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.run_lserve \
  --fixture data/fixtures/synthetic_attention.pt \
  --output checkpoints/lserve_outputs.pt \
  --token-budget 512 \
  --reuse-interval 4

bash scripts/evaluate.sh
