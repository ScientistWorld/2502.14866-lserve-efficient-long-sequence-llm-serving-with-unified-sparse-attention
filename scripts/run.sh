#!/bin/bash
# Job script: rebuild the reference end to end (scripts/reproduce.sh), validate,
# then run the hardening audit (variants and shortcuts through the hidden test).
cd /home/user
R=redteam/hardening/results
mkdir -p $R
python -c "import torch, safetensors, tokenizers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -m redteam.hardening.check_runner 2>&1 | tee $R/check_runner.log
set -e -o pipefail
bash scripts/reproduce.sh 2>&1 | tee $R/reproduce.log
set +e
python validate.py 2>&1 | tee $R/validate.log
bash redteam/hardening/run_all.sh
