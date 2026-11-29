#!/bin/bash
# Job script (hardening, final check). Only the hidden-test side changed since
# job 93b0a409-b2d rebuilt the reference end to end (train slice, head gates,
# scores.json, scores_train.json are unchanged), so this job
#   1. reruns the reference + baselines on the new hidden test (alone, first),
#   2. validates,
#   3. runs the hardening audit (variants and shortcuts through the hidden test).
# After the audit, scripts/run.sh goes back to `bash scripts/reproduce.sh`.
cd /home/user
R=redteam/hardening/results
mkdir -p $R
python -c "import torch, safetensors, tokenizers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
[ -f eval/test/test_docs.jsonl ] || git checkout -- eval/test/test_docs.jsonl
set -e -o pipefail
bash scripts/evaluate_test.sh 2>&1 | tee $R/reference_test.log
set +e
python validate.py 2>&1 | tee $R/validate.log
bash redteam/hardening/run_all.sh
