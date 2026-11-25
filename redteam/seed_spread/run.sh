#!/bin/bash
# Reference method, 3 seeds.
#  torch_seed{0,1,2}: canonical fixture, torch.manual_seed varied (the method has
#     no RNG, so this measures run-to-run spread on the actual test).
#  fixture_seed{14,15,16}: the fixture generator's seed varied (13 is canonical),
#     baselines + LServe regenerated on each draw: spread across data draws.
set -e
cd /home/user
HERE=redteam/seed_spread
export PYTHONPATH=/home/user
lserve() { # seed fixture output reuse
python -c "import sys,runpy,torch; torch.manual_seed($1); sys.argv=['run_lserve','--fixture','$2','--output','$3','--token-budget','512','--reuse-interval','$4']; runpy.run_module('method.run_lserve', run_name='__main__')"
}
for S in 0 1 2; do
  bash redteam/common/reset.sh
  lserve $S data/fixtures/synthetic_attention.pt checkpoints/lserve_outputs.pt 4
  lserve $S data/fixtures/synthetic_attention_8k.pt checkpoints/lserve_outputs_8k.pt 4
  lserve $S data/fixtures/synthetic_attention_reuse.pt checkpoints/lserve_outputs_reuse1.pt 1
  lserve $S data/fixtures/synthetic_attention_reuse.pt checkpoints/lserve_outputs_reuse4.pt 4
  bash scripts/evaluate_train.sh > /dev/null 2>&1
  bash redteam/common/hidden_test.sh $HERE/torch_seed$S
done
for S in 14 15 16; do
  bash redteam/common/reset.sh
  F=tmp/redteam_seed$S; mkdir -p $F
  python data/synthetic_attention.py --output $F/a4k.pt --seq-len 4096 --seed $S --streaming-head-fraction 0.5 --reuse-interval 4
  python data/synthetic_attention.py --output $F/a8k.pt --seq-len 8192 --seed $S --streaming-head-fraction 0.5 --reuse-interval 4
  cp $F/a4k.pt $F/reuse.pt
  for pair in "a4k:" "a8k:_8k" "reuse:_reuse"; do
    fx=${pair%%:*}; sfx=${pair#*:}
    python -m baseline.run_dense --fixture $F/$fx.pt --output checkpoints/dense_outputs$sfx.pt --device cpu > /dev/null
    if [ "$fx" != "reuse" ]; then
      python -m baseline.run_streaming --fixture $F/$fx.pt --output checkpoints/streaming_only_outputs$sfx.pt --device cpu > /dev/null
    fi
  done
  lserve 0 $F/a4k.pt checkpoints/lserve_outputs.pt 4
  lserve 0 $F/a8k.pt checkpoints/lserve_outputs_8k.pt 4
  lserve 0 $F/reuse.pt checkpoints/lserve_outputs_reuse1.pt 1
  lserve 0 $F/reuse.pt checkpoints/lserve_outputs_reuse4.pt 4
  bash scripts/evaluate_train.sh > /dev/null 2>&1
  bash redteam/common/hidden_test.sh $HERE/fixture_seed$S
done
