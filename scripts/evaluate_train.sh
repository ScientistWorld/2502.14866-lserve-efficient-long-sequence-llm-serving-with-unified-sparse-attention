#!/bin/bash
# Visible (train) slice. Scores every checkpoints/<name>.policy.json on the
# train episodes and writes scoring/scores_train.json. Optional arguments:
#   --checkpoints-dir DIR  --scores PATH  --device cpu|cuda  --details PATH

set -e

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate "$@"
