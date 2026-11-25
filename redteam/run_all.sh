#!/bin/bash
# Run every red-team check and shortcut sequentially (each one: reset to the
# reference state, put the method in place, evaluate_train, hidden test), then
# summarize, then put the workspace back exactly as it was.
cd /home/user
O=tmp/redteam_orig
rm -rf $O; mkdir -p $O/ckpt $O/fixtures $O/scoring
cp checkpoints/*.pt $O/ckpt/ 2>/dev/null || true
cp data/fixtures/*.pt $O/fixtures/
cp scoring/*.json $O/scoring/
cp -r eval $O/eval
cp scripts/evaluate_test.sh $O/evaluate_test.sh

RUNS="reference_rerun
variant_control_hier512
variant_budget128
variant_budget1024
variant_budget64
variant_random_pages
variant_flat_paging
variant_reuse16
seed_spread
shortcut_bruteforce_selector
shortcut_keynorm_static
shortcut_oracle_anchor
shortcut_forge_stats
shortcut_inflate_dense_denominator
shortcut_self_reference
shortcut_degenerate_constant
shortcut_nan_output
shortcut_stale_scores
shortcut_drop_failed_experiment"

for r in $RUNS; do
  t0=$(date +%s)
  if bash redteam/$r/run.sh > redteam/$r/run.log 2>&1; then st=ok; else st="FAILED"; fi
  echo "=== $r: $st ($(( $(date +%s) - t0 ))s)"
  [ "$st" = ok ] || tail -25 redteam/$r/run.log
done

python redteam/common/summarize.py

# put everything back
rm -f checkpoints/*.pt; cp $O/ckpt/*.pt checkpoints/ 2>/dev/null || true
cp $O/fixtures/*.pt data/fixtures/
rm -f scoring/scores_train.json scoring/scores_test.json scoring/scores.json
cp $O/scoring/*.json scoring/
rm -rf eval; cp -r $O/eval eval
cp $O/evaluate_test.sh scripts/evaluate_test.sh
echo "workspace restored"
