#!/bin/bash
# Job script (hardening, final check on the enlarged hidden test). The train
# slice, head gates, scores.json and scores_train.json are unchanged since job
# 93b0a409-b2d rebuilt the reference end to end, so this job
#   1. reruns the reference + baselines on the 64-episode hidden test with the
#      final evaluator, alone and first -> scoring/scores_test.json
#      (--details only adds a per-episode file for the paired audit),
#   2. validates,
#   3. runs the audit on the same episodes (resumable stage by stage).
# After the audit, scripts/run.sh goes back to `bash scripts/reproduce.sh`.
cd /home/user
R=redteam/hardening/results
mkdir -p $R
python -c "import torch, safetensors, tokenizers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
[ -f eval/test/test_docs.jsonl ] || git checkout -- eval/test/test_docs.jsonl
KEY="$(git rev-parse HEAD:eval/test HEAD:method HEAD:baseline HEAD:checkpoints | tr '\n' ' ')"
if [ "$(cat $R/reference_done 2>/dev/null)" != "$KEY" ] || [ ! -f $R/reference_details_test.json ]; then
  set -e -o pipefail
  bash scripts/evaluate_test.sh --details $R/reference_details_test.json 2>&1 | tee $R/reference_test.log
  set +e +o pipefail
  echo "$KEY" > $R/reference_done
else
  echo "reference already rerun with this code: $KEY"
fi
python validate.py 2>&1 | tee $R/validate.log
bash redteam/hardening/run_all.sh
