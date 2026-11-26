#!/bin/bash
# Run the paper's method (LServe decode-stage sparse attention).
#
# LServe needs no training. Its only offline step is head classification
# (static sparsity): calibrate per-head gates on the visible episodes, then
# register the policy manifest that the evaluator loads.
#
# Usage: bash scripts/method.sh [--device cpu|cuda]

set -e

cd /home/user

python -m method.calibrate_heads "$@"

mkdir -p checkpoints
cat > checkpoints/lserve.policy.json <<'JSON'
{
 "module": "method.lserve_policy",
 "class": "LServePolicy",
 "kwargs": {}
}
JSON
echo "registered checkpoints/lserve.policy.json"
