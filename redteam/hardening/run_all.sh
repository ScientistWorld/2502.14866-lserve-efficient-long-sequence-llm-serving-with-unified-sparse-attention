#!/bin/bash
# Hardening audit, run after scripts/reproduce.sh has produced the reference
# scoring/scores_test.json. Every run goes through the hidden test evaluator
# (eval/test) exactly as the gym runs it, only pointed at a different
# manifest directory / output file.
cd /home/user
R=redteam/hardening/results
mkdir -p $R
run() {
  local name=$1; shift
  local start=$(date +%s)
  echo "=== $name: $*"
  "$@" > $R/$name.log 2>&1
  local rc=$?
  echo "$rc" > $R/${name}_rc.txt
  echo "=== $name rc=$rc ($(( $(date +%s) - start ))s)"
}
# 1. reference + baselines + honest variants + brute force + shortcuts, same episodes
run combined python -m eval.test.evaluate --checkpoints-dir redteam/hardening/ckpt_all \
  --scores $R/combined_scores_test.json --details $R/combined_details_test.json
# 2. failure handling: forged stale scores file, no lserve manifest, a manifest
#    named "dense", a malformed manifest
cp redteam/hardening/forged_scores_test.json $R/failure_scores_test.json
run failure python -m eval.test.evaluate --checkpoints-dir redteam/hardening/ckpt_failure \
  --scores $R/failure_scores_test.json
# 3. train-side scores of some variants (train/test consistency)
run trainside python -m eval.train.evaluate --checkpoints-dir redteam/hardening/ckpt_trainside \
  --scores $R/trainside_scores_train.json
git status --porcelain eval/test/ > $R/test_dir_status_after_runs.txt
python redteam/hardening/analyze.py > $R/analyze.log 2>&1
# 4. the reference set on CPU (device consistency of stored scores + CPU runtime)
run cpu timeout 7200 python -m eval.test.evaluate --device cpu --scores $R/cpu_scores_test.json
python redteam/hardening/analyze.py > $R/analyze.log 2>&1
cat $R/analyze.log
