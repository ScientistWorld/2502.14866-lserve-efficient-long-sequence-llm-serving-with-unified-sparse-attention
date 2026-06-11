# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-11 10:35] - method_runs
- Fidelity audit downgraded the active claim from `secondary_claims` to `method_runs` because the workspace is a scaled attention-level reproduction, not the full CUDA serving-system benchmark.
- Added DuoAttention-style offline head-gate quantile selection so streaming heads are chosen from gate values instead of fixed head order.
- Submitting a fresh container job to regenerate artifacts and reassess whether the scaled attention gym can support a defensible core claim.

### [2026-06-11 11:20] - method_runs
- Continuation audit found that the implementation is a real scaled LServe attention reproduction, but the latest completed job predates the gate-selection change.
- Added a static streaming-only sparse baseline to demonstrate the synthetic fixture is not solved by generic sink-plus-local sparsity.
- Submitting a fresh container job to regenerate all artifacts, score the new baseline, and validate the package.

## Stop Justification
- Not stopped. A fresh validation job is being submitted after fidelity improvements.
