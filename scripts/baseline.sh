#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh [fixture] [output] [experiment] [mode] [dense_artifact] [method_name]

set -e

cd /home/user

FIXTURE=${1:-data/fixtures/synthetic_attention.pt}
OUTPUT=${2:-checkpoints/dense_outputs.pt}
EXPERIMENT=${3:-attention_fidelity_efficiency}
MODE=${4:-dense}
DENSE_ARTIFACT=${5:-$OUTPUT}
METHOD_NAME=${6:-streaming_only}

if [ "$MODE" = "dense" ]; then
  python -m baseline.run_dense \
    --fixture "$FIXTURE" \
    --output "$OUTPUT"

  bash scripts/evaluate.sh \
    --experiment "$EXPERIMENT" \
    --dense "$OUTPUT" \
    --lserve "" \
    --append
elif [ "$MODE" = "streaming_only" ]; then
  python -m baseline.run_streaming \
    --fixture "$FIXTURE" \
    --output "$OUTPUT"

  bash scripts/evaluate.sh \
    --experiment "$EXPERIMENT" \
    --dense "$DENSE_ARTIFACT" \
    --lserve "$OUTPUT" \
    --lserve-name "$METHOD_NAME" \
    --append
else
  echo "Unknown baseline mode: $MODE" >&2
  exit 2
fi
