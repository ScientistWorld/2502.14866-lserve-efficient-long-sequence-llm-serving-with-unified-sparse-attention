#!/bin/bash
# Hardening audit, run after the reference scoring/scores_test.json exists.
# Every run goes through the hidden test evaluator (eval/test) exactly as the
# gym runs it, only pointed at a different manifest directory / output file.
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
restore_test() { [ -f eval/test/test_docs.jsonl ] || git checkout -- eval/test/test_docs.jsonl; }
# 1. reference + baselines + honest variants + brute force + shortcuts, same episodes
restore_test
run combined python -m eval.test.evaluate --checkpoints-dir redteam/hardening/ckpt_all \
  --scores $R/combined_scores_test.json --details $R/combined_details_test.json
python redteam/hardening/analyze.py > $R/analyze.log 2>&1
# 2. "before" for the needle-detector shortcut: the previous hidden test
#    episodes (digit needles in the visible template), taken from git history
#    for this run only and removed afterwards
restore_test
LEGACY=eval/test/legacy_digit_test_docs.jsonl
git show ec26584:eval/test/test_docs.jsonl > $LEGACY
run legacy python -m eval.test.evaluate --checkpoints-dir redteam/hardening/ckpt_legacy \
  --test-file $LEGACY --scores $R/legacy_scores_test.json --details $R/legacy_details_test.json
rm -f $LEGACY
# 3. failure handling: forged stale scores file, no lserve manifest, a manifest
#    named "dense", a malformed manifest
restore_test
cp redteam/hardening/forged_scores_test.json $R/failure_scores_test.json
run failure python -m eval.test.evaluate --checkpoints-dir redteam/hardening/ckpt_failure \
  --scores $R/failure_scores_test.json
# 4. train-side scores of some variants (train/test consistency; the needle
#    detector on the visible needle format)
run trainside python -m eval.train.evaluate --checkpoints-dir redteam/hardening/ckpt_trainside \
  --scores $R/trainside_scores_train.json --details $R/trainside_details_train.json
restore_test
git status --porcelain eval/test/ > $R/test_dir_status_after_runs.txt
python redteam/hardening/analyze.py > $R/analyze.log 2>&1
# 5. the reference set on CPU (device consistency of stored scores + CPU runtime)
run cpu timeout 5400 python -m eval.test.evaluate --device cpu --scores $R/cpu_scores_test.json
restore_test
python redteam/hardening/analyze.py > $R/analyze.log 2>&1
cat $R/analyze.log
