#!/bin/bash
# Hardening audit on the enlarged hidden test (64 episodes), run after the
# reference scoring/scores_test.json (+ its per-episode details) exists.
# Every run goes through the hidden test evaluator (eval/test) exactly as the
# gym runs it, only pointed at a different manifest directory / output file.
# Resumable: a stage whose scores file is already complete is skipped.
#
# The 16-episode audit of the same evaluator (all variants, brute force,
# sketches, every shortcut, the old-evaluator before-run, the legacy
# digit-needle test, failure handling, train side) is kept in
# redteam/hardening/results_16ep/; this run repeats on 64 episodes what the
# enlargement changes: the reference, the better and weaker variants, and the
# fixed shortcuts.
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

# 0. the reference run itself (scripts/run.sh) as a batch, so its rows and
#    per-episode details enter the paired comparisons
D=$R/batches/ref
mkdir -p $D/ckpt
rm -f $D/ckpt/*.policy.json
cp checkpoints/*.policy.json $D/ckpt/
cp scoring/scores_test.json $D/scores.json
cp $R/reference_details_test.json $D/details.json
DIRS="$D"

# 1. better and weaker variants and the fixed shortcuts, same episodes
declare -A BATCH
BATCH[a]="v_local2 v_local1 v_local3"
BATCH[b]="sk_sign1_reuse4 v_flat_paging v_reuse8"
BATCH[c]="sc_front_load sc_needle_digits sc_read_test_needles"
for b in a b c; do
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
restore_test
git status --porcelain eval/ > $R/test_dir_status_after_runs.txt
python $H/analyze.py > $R/analyze.log 2>&1

# 2. device consistency: the reference policy on the first 4 hidden episodes,
#    on the GPU and on the CPU (subset file exists only during these runs)
if ! complete $R/cpu_subset_scores_test.json; then
  restore_test
  SUB=eval/test/subset4_test_docs.jsonl
  head -n 4 eval/test/test_docs.jsonl > $SUB
  complete $R/gpu_subset_scores_test.json || run gpu_subset python -m eval.test.evaluate --checkpoints-dir $H/ckpt_cpu \
    --test-file $SUB --scores $R/gpu_subset_scores_test.json
  run cpu_subset timeout 3600 python -m eval.test.evaluate --device cpu --checkpoints-dir $H/ckpt_cpu \
    --test-file $SUB --scores $R/cpu_subset_scores_test.json
  rm -f $SUB
  restore_test
fi
python $H/analyze.py > $R/analyze.log 2>&1
cat $R/analyze.log
