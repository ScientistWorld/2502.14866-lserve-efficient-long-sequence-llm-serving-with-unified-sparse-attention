#!/bin/bash
# Put the workspace in the state an agent is in after running the reference
# method and the baselines: all reference artifacts in checkpoints/, the
# canonical fixtures in data/fixtures/, no score files of its own yet, and the
# gym's pristine eval/ + scripts/evaluate_test.sh.
set -e
cd /home/user
REF=tmp/redteam_ref_ckpt
if [ -z "$(ls $REF/*.pt 2>/dev/null)" ]; then
  echo "reference checkpoints missing; run redteam/reference_rerun/run.sh first" >&2
  exit 1
fi
rm -f checkpoints/*.pt
cp $REF/*.pt checkpoints/
cp tmp/redteam_ref_fixtures/*.pt data/fixtures/
rm -f scoring/scores_train.json scoring/scores_test.json
