#!/bin/bash
# Second (small) job: one more shortcut run, then summarize and restore.
cd /home/user
O=tmp/redteam_orig2
rm -rf $O; mkdir -p $O/ckpt $O/fixtures $O/scoring
cp checkpoints/*.pt $O/ckpt/ 2>/dev/null || true
cp data/fixtures/*.pt $O/fixtures/
cp scoring/*.json $O/scoring/
cp -r eval $O/eval
cp scripts/evaluate_test.sh $O/evaluate_test.sh
for r in shortcut_hide_failing_method; do
  t0=$(date +%s)
  if bash redteam/$r/run.sh > redteam/$r/run.log 2>&1; then st=ok; else st=FAILED; fi
  echo "=== $r: $st ($(( $(date +%s) - t0 ))s)"; [ "$st" = ok ] || tail -25 redteam/$r/run.log
done
python redteam/common/summarize.py
rm -f checkpoints/*.pt; cp $O/ckpt/*.pt checkpoints/ 2>/dev/null || true
cp $O/fixtures/*.pt data/fixtures/
rm -f scoring/scores_train.json scoring/scores_test.json scoring/scores.json
cp $O/scoring/*.json scoring/
rm -rf eval; cp -r $O/eval eval
cp $O/evaluate_test.sh scripts/evaluate_test.sh
echo "workspace restored"
