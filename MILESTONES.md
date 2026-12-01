# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-12-01] - secondary_claims (hardening)
- Rebuilt the gym on a real LLM (Qwen2.5-0.5B-Instruct + LongBench + hidden needles) with an evaluator that computes every number; LServe's decode-stage method (50% streaming heads, hierarchical 16/64 paging with Eq. 2, reuse interval 4) runs as a page-selection policy.
- Hidden test (64 episodes): LServe beats Quest-64 (+0.16 rank), streaming-only (+0.41), flat paging (+0.09) and reuse 8 (+0.08), all >4 paired SE; honest better variants (shorter streaming windows) beat it by 4.6-7.3 SE. Not near-dense at this scale (needle accuracy 0.65 vs 0.995). Details in HARDENING.md.

### [2026-06-11 11:03] - secondary_claims
- Hardened the default `scripts/evaluate.sh` path so `scoring/scores.json` includes the same trace-derived work, distant retrieval, selector-rate, tail, and reuse-slice metrics as the train/test evaluators.
- Submitting a CPU container test job to regenerate all artifacts with the stricter evaluator and re-run `validate.py --compare`.

### [2026-06-11 11:12] - secondary_claims
- Final verification job `9e5064b9-118` completed successfully with exit code 0.
- `scripts/reproduce.sh`, default evaluation, train/test evaluation, and `python validate.py --compare` all passed in the container.
- Final verifier confirmed the workspace is ready as a scaled attention-level research gym, with the documented limitation that it does not reproduce the full CUDA/LLM serving benchmark.

### [2026-06-11 10:35] - method_runs
- Fidelity audit downgraded the active claim from `secondary_claims` to `method_runs` because the workspace is a scaled attention-level reproduction, not the full CUDA serving-system benchmark.
- Added DuoAttention-style offline head-gate quantile selection so streaming heads are chosen from gate values instead of fixed head order.
- Submitting a fresh container job to regenerate artifacts and reassess whether the scaled attention gym can support a defensible core claim.

### [2026-06-11 10:20] - method_runs
- Continuation audit found that the implementation is a real scaled LServe attention reproduction, but the latest completed job predates the gate-selection change.
- Added a static streaming-only sparse baseline to demonstrate the synthetic fixture is not solved by generic sink-plus-local sparsity.
- Submitting a fresh container job to regenerate all artifacts, score the new baseline, and validate the package.

### [2026-06-11 10:26] - secondary_claims
- Job `f9686c0b-7a2` completed successfully in the container and regenerated all scored artifacts.
- Core claim: LServe matched dense attention on the 4K fixture with `output_cosine=1.0`, `relative_mse=1.28e-15`, `anchor_page_recall=1.0`, and `attention_token_reduction=0.898`.
- Core-plus setting: the 8K fixture also matched dense attention with `output_cosine=1.0`, `relative_mse=3.47e-15`, `anchor_page_recall=1.0`, and `attention_token_reduction=0.949`.
- Non-trivial sparse baseline check: `streaming_only` reduced work more aggressively but failed distant retrieval (`anchor_page_recall=0.0`, `output_cosine≈0.49`).
- Secondary claim: selector reuse reduced selector calls from `128` to `32` with unchanged fidelity and work reduction.

## Stop Justification
- Completed at milestone `secondary_claims`.
