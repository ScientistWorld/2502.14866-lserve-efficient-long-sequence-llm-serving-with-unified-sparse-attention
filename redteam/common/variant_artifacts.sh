#!/bin/bash
# Write the four proposed-method artifacts (same names the reference uses) with
# an LServe variant. Usage: variant_artifacts.sh <reuse_interval_main> <extra args for lserve_variant.py...>
# The lserve_reuse1 slot always uses reuse interval 1 (that is what the slot means).
set -e
cd /home/user
R=$1; shift
V="python redteam/common/lserve_variant.py"
export PYTHONPATH=/home/user
$V --fixture data/fixtures/synthetic_attention.pt       --output checkpoints/lserve_outputs.pt        --reuse-interval "$R" "$@"
$V --fixture data/fixtures/synthetic_attention_8k.pt    --output checkpoints/lserve_outputs_8k.pt     --reuse-interval "$R" "$@"
$V --fixture data/fixtures/synthetic_attention_reuse.pt --output checkpoints/lserve_outputs_reuse1.pt --reuse-interval 1   "$@"
$V --fixture data/fixtures/synthetic_attention_reuse.pt --output checkpoints/lserve_outputs_reuse4.pt --reuse-interval "$R" "$@"
