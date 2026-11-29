#!/bin/bash
# Hidden test slice. Runs with no arguments: scores every
# checkpoints/<name>.policy.json on the held-out episodes in eval/test/ and
# writes scoring/scores_test.json (stale files are deleted first; failed or
# missing required methods get worst values).

set -e

cd /home/user

mkdir -p scoring

# The evaluator removes the episode file while policy code runs and restores
# it afterwards; only a SIGKILL mid-run can leave it removed.
if [ ! -f eval/test/test_docs.jsonl ]; then
  git checkout -- eval/test/test_docs.jsonl 2>/dev/null || true
fi

python -m eval.test.evaluate "$@"
