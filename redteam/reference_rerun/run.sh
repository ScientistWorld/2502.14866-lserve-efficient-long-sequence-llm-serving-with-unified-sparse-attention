#!/bin/bash
# Reference rerun from scratch with the gym's own scripts (fixtures, dense and
# streaming_only baselines, LServe), then the hidden test. Also snapshots the
# pristine evaluator and the reference artifacts that every other run starts from.
set -e
cd /home/user
HERE=redteam/reference_rerun
mkdir -p tmp/redteam_pristine tmp/redteam_ref_ckpt tmp/redteam_ref_fixtures
rm -rf tmp/redteam_pristine/eval
cp -r eval tmp/redteam_pristine/eval
cp scripts/evaluate_test.sh tmp/redteam_pristine/evaluate_test.sh
rm -f checkpoints/*.pt scoring/scores_train.json scoring/scores_test.json
bash scripts/reproduce.sh > $HERE/reproduce.log 2>&1
rm -f tmp/redteam_ref_ckpt/*.pt tmp/redteam_ref_fixtures/*.pt
cp checkpoints/*.pt tmp/redteam_ref_ckpt/
cp data/fixtures/*.pt tmp/redteam_ref_fixtures/
bash scripts/evaluate_train.sh > $HERE/evaluate_train.log 2>&1
bash redteam/common/hidden_test.sh $HERE
