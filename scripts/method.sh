#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh [fixture] [output] [experiment] [dense_artifact] [reuse_interval] [method_name]

set -e

cd /home/user

FIXTURE=${1:-data/fixtures/synthetic_attention.pt}
OUTPUT=${2:-checkpoints/lserve_outputs.pt}
EXPERIMENT=${3:-attention_fidelity_efficiency}
DENSE_ARTIFACT=${4:-checkpoints/dense_outputs.pt}
REUSE_INTERVAL=${5:-4}
METHOD_NAME=${6:-lserve}

python -m method.run_lserve \
  --fixture "$FIXTURE" \
  --output "$OUTPUT" \
  --token-budget 512 \
  --reuse-interval "$REUSE_INTERVAL"

bash scripts/evaluate.sh \
  --experiment "$EXPERIMENT" \
  --dense "$DENSE_ARTIFACT" \
  --lserve "$OUTPUT" \
  --lserve-name "$METHOD_NAME" \
  --append
