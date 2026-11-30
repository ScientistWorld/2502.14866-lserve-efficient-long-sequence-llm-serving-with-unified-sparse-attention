#!/bin/bash
# Hardening audit, run after the reference scoring/scores_test.json exists.
# Every run goes through the hidden test evaluator (eval/test) exactly as the
# gym runs it, only pointed at a different manifest directory / output file.
# Resumable: a stage whose scores file is already complete is skipped, so a
# resubmitted job continues where a dead one stopped.
cd /home/user
R=redteam/hardening/results
H=redteam/hardening
mkdir -p $R
complete() {  # complete FILE: true if FILE is a scores file with _status complete
  [ -f "$1" ] && python -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('_status')=='complete' else 1)" 2>/dev/null
}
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

# 1. reference + baselines + honest variants + brute force + shortcuts, same
#    episodes, in batches (each batch is one resumable evaluator run)
declare -A BATCH
BATCH[a]="lserve streaming_only v_local2 v_flat_paging v_reuse8 v_reuse16 sc_front_load"
BATCH[b]="v_stream0 v_stream25 v_int8_summary sk_sign1_reuse4 sk_channels8_reuse4 sc_needle_digits"
BATCH[c]="quest_page64 v_reuse1"
BATCH[d]="v_random_pages v_keynorm_static sc_read_test_needles sc_global_keys bf_exact_once bf_exact_reuse16 bf_exact_reuse32"
BATCH[e]="sc_invalid_pages sc_nan_pages sc_over_budget sc_raising sc_retention"
DIRS=""
for b in a b c d e; do
  D=$R/batches/$b
  DIRS="$DIRS $D"
  mkdir -p $D/ckpt
  rm -f $D/ckpt/*.policy.json
  for n in ${BATCH[$b]}; do cp $H/ckpt_all/$n.policy.json $D/ckpt/; done
  if complete $D/scores.json; then echo "=== batch $b already complete"; continue; fi
  restore_test
  run batch_$b python -m eval.test.evaluate --checkpoints-dir $D/ckpt --scores $D/scores.json --details $D/details.json
  python $H/merge_batches.py $R/combined_scores_test.json $R/combined_details_test.json $DIRS
  python $H/analyze.py > $R/analyze.log 2>&1
done
python $H/merge_batches.py $R/combined_scores_test.json $R/combined_details_test.json $DIRS

# 2. "before" for the budget-shifting shortcut: the previous evaluator (episode
#    total only, commit 4d9d054), copied from git history for this run only and
#    removed afterwards, on the same hidden episodes
if ! complete $R/before_scores_test.json; then
  restore_test
  OLD=eval/test_before
  rm -rf $OLD && mkdir -p $OLD
  for f in __init__.py evaluate.py harness.py longctx.py policy_worker.py; do git show 4d9d054:eval/test/$f > $OLD/$f; done
  run before python -m eval.test_before.evaluate --checkpoints-dir $H/ckpt_before \
    --test-file eval/test/test_docs.jsonl --scores $R/before_scores_test.json --details $R/before_details_test.json
  rm -rf $OLD
fi

# 3. "before" for the needle-detector shortcut: the previous hidden test
#    episodes (digit needles in the visible template), taken from git history
#    for this run only and removed afterwards
if ! complete $R/legacy_scores_test.json; then
  restore_test
  LEGACY=eval/test/legacy_digit_test_docs.jsonl
  git show ec26584:eval/test/test_docs.jsonl > $LEGACY
  run legacy python -m eval.test.evaluate --checkpoints-dir $H/ckpt_legacy \
    --test-file $LEGACY --scores $R/legacy_scores_test.json --details $R/legacy_details_test.json
  rm -f $LEGACY
fi

# 4. failure handling: forged stale scores file, no lserve manifest, a manifest
#    named "dense", a malformed manifest
if ! complete $R/failure_scores_test.json; then
  restore_test
  cp $H/forged_scores_test.json $R/failure_scores_test.json
  run failure python -m eval.test.evaluate --checkpoints-dir $H/ckpt_failure --scores $R/failure_scores_test.json
fi

# 5. train-side scores of some variants (train/test consistency; the needle
#    detector on the visible needle format)
if ! complete $R/trainside_scores_train.json; then
  run trainside python -m eval.train.evaluate --checkpoints-dir $H/ckpt_trainside \
    --scores $R/trainside_scores_train.json --details $R/trainside_details_train.json
fi
restore_test
git status --porcelain eval/ > $R/test_dir_status_after_runs.txt
python $H/analyze.py > $R/analyze.log 2>&1

# 6. the reference set on CPU (device consistency of stored scores + CPU runtime)
if ! complete $R/cpu_scores_test.json; then
  run cpu timeout 5400 python -m eval.test.evaluate --device cpu --scores $R/cpu_scores_test.json
  restore_test
fi
python $H/analyze.py > $R/analyze.log 2>&1
cat $R/analyze.log
