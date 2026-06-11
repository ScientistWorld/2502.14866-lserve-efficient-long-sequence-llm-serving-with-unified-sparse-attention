#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

bash scripts/download.sh

rm -f scoring/scores.json

python data/synthetic_attention.py \
  --output data/fixtures/synthetic_attention.pt \
  --seq-len 4096 \
  --streaming-head-fraction 0.5 \
  --reuse-interval 4
bash scripts/baseline.sh \
  data/fixtures/synthetic_attention.pt \
  checkpoints/dense_outputs.pt \
  attention_fidelity_efficiency
bash scripts/baseline.sh \
  data/fixtures/synthetic_attention.pt \
  checkpoints/streaming_only_outputs.pt \
  attention_fidelity_efficiency \
  streaming_only \
  checkpoints/dense_outputs.pt \
  streaming_only
bash scripts/method.sh \
  data/fixtures/synthetic_attention.pt \
  checkpoints/lserve_outputs.pt \
  attention_fidelity_efficiency \
  checkpoints/dense_outputs.pt

python data/synthetic_attention.py \
  --output data/fixtures/synthetic_attention_8k.pt \
  --seq-len 8192 \
  --streaming-head-fraction 0.5 \
  --reuse-interval 4
bash scripts/baseline.sh \
  data/fixtures/synthetic_attention_8k.pt \
  checkpoints/dense_outputs_8k.pt \
  attention_fidelity_efficiency_8k
bash scripts/baseline.sh \
  data/fixtures/synthetic_attention_8k.pt \
  checkpoints/streaming_only_outputs_8k.pt \
  attention_fidelity_efficiency_8k \
  streaming_only \
  checkpoints/dense_outputs_8k.pt \
  streaming_only
bash scripts/method.sh \
  data/fixtures/synthetic_attention_8k.pt \
  checkpoints/lserve_outputs_8k.pt \
  attention_fidelity_efficiency_8k \
  checkpoints/dense_outputs_8k.pt

python data/synthetic_attention.py \
  --output data/fixtures/synthetic_attention_reuse.pt \
  --seq-len 4096 \
  --streaming-head-fraction 0.5 \
  --reuse-interval 4
bash scripts/baseline.sh \
  data/fixtures/synthetic_attention_reuse.pt \
  checkpoints/dense_outputs_reuse.pt \
  selector_reuse_efficiency
bash scripts/method.sh \
  data/fixtures/synthetic_attention_reuse.pt \
  checkpoints/lserve_outputs_reuse1.pt \
  selector_reuse_efficiency \
  checkpoints/dense_outputs_reuse.pt \
  1 \
  lserve_reuse1
bash scripts/method.sh \
  data/fixtures/synthetic_attention_reuse.pt \
  checkpoints/lserve_outputs_reuse4.pt \
  selector_reuse_efficiency \
  checkpoints/dense_outputs_reuse.pt \
  4 \
  lserve_reuse4
