> Superseded: this file describes the earlier synthetic-fixture gym. The current gym and its audit are described in `briefing/evaluation.md` and `HARDENING.md`.

# Verification Report

## Initial Assessment

The workspace entered final verification at milestone `secondary_claims`. The
claim is justified as a scaled attention-level research gym for the LServe
paper: the implementation contains the paper's recognizable computation at
small scale, and the limitation that this is not the full CUDA/QServe 7B/8B
serving benchmark is documented in `PROGRESS.md` and the briefing files.

The last container job, `9e5064b9-118`, completed with return code 0 and ran
`scripts/reproduce.sh`, `scripts/evaluate_train.sh`,
`scripts/evaluate_test.sh`, and `python validate.py --compare`. The same
validation passes structurally on the login node; direct evaluator smoke tests
cannot run there because the host Python lacks `torch`, which is installed via
`environment/setup.sh` for the compute container.

## Issues Found

- Minor: Generated `jobs/` logs were still tracked by git even though `jobs/`
  is ignored and job logs are not part of the reusable gym.
- Limitation: The benchmark uses deterministic synthetic attention fixtures and
  machine-independent work proxies, not the paper's full production serving
  stack, real long-context benchmark suite, or hardware latency measurements.

## Fixes Applied

- Removed `jobs/` artifacts from git tracking with `git rm --cached`; the files
  remain on disk and are ignored for future commits.
- Rechecked method/problem separation: `briefing/problem.md`,
  `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md` stay method-agnostic;
  `eval/` and `data/` do not import from `method/`.
- Rechecked scoring: all `scores.json` experiments match `reference.json`, the
  weights sum to 1, nonzero coefficients measure scientific quantities rather
  than deviation from paper values, and no scored wall-clock metric is present.
- Rechecked train/test artifacts: train and test evaluators are present,
  independent, use matching method keys, write separate score files with slice
  markers, and discriminate the simple sparse baseline while preserving the
  reproduced method's fidelity.

## Final Judgment

The workspace is ready to serve as a scaled research gym. Improve-mode agents
can build on the included reproduction, and from-scratch agents can use the
method-agnostic problem, data, constraints, direction, and evaluation interface
without depending on `method/`.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled synthetic attention fixtures instead of full LLM serving benchmarks
