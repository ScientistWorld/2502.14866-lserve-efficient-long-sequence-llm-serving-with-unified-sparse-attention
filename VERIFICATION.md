# Verification Report

## Initial Assessment

The workspace entered final verification at milestone `secondary_claims`.
The reproduction is a scaled research gym for LServe-style long-context sparse
attention rather than the full CUDA/LLM serving benchmark from the paper, but
the code implements the paper's core computational pieces at attention level:
dense-reference comparison, static streaming heads, dynamic page selection,
hierarchical page summaries, and selector reuse.

The claimed milestone is justified for this scaled environment. The final CPU
container job `9e5064b9-118` regenerated artifacts, ran the default, train, and
test evaluators, and passed `python validate.py --compare`.

## Issues Found

- Minor: Method-agnostic scoring documentation used overly specific wording
  about sparse patterns and selection internals. This could leak too much of
  the paper's method to from-scratch scientist agents.
- Minor: `scoring/reference.json` used scaled synthetic-gym target values
  without explicit notes distinguishing them from the paper's full benchmark
  numbers.
- Limitation: The gym uses deterministic synthetic attention fixtures and
  machine-independent attention-token counts, not the paper's full LLM serving
  stack, real benchmark suite, or wall-clock latency measurements.

## Fixes Applied

- Reworded `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` to describe the
  tasks and diagnostics at a method-agnostic level.
- Added experiment-level `notes` fields to `scoring/reference.json` explaining
  that the targets are scaled gym references and why wall-clock latency is
  replaced by attention-token work and selector-call counts.
- Submitted and reviewed CPU container job `9e5064b9-118`, which refreshed the
  score artifacts with the hardened evaluator and passed structural validation.

## Final Judgment

The workspace is ready to serve as a scaled research gym. Improve-mode agents
can build on the included reproduction, and from-scratch agents can use the
method-agnostic problem, data, and evaluation interface without importing from
`method/`. The main caveat is scope: this benchmark evaluates the paper's
attention computation and serving-efficiency claims on controlled fixtures, not
end-to-end LLM latency on production kernels.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled synthetic attention fixtures instead of full LLM serving benchmarks
