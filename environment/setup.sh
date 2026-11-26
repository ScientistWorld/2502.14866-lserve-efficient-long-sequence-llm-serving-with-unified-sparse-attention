#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Use: uv pip install --system <packages>  (no virtual environments)
#
# torch, numpy: model + evaluator; safetensors, tokenizers: loading the frozen
# Qwen2.5-0.5B-Instruct weights/tokenizer; transformers: only used by the
# one-off cross-check of the gym's own Qwen2 forward (redteam/hardening).

set -e

uv pip install --system torch numpy safetensors tokenizers transformers
