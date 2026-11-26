#!/bin/bash
# Hidden test slice. Runs with no arguments: scores every
# checkpoints/<name>.policy.json on the held-out episodes in eval/test/ and
# writes scoring/scores_test.json (stale files are deleted first; failed or
# missing required methods get worst values).

set -e

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate "$@"
