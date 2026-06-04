# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-04 21:30] - none
- Read the LServe paper and identified the core method: unified block sparse attention with static streaming heads, hierarchical query-aware page pruning, and reusable page selection.
- Implemented a scaled PyTorch reproduction and evaluation harness; awaiting compute-container execution before claiming `method_runs`.

### [2026-06-04 21:25] - method_runs
- Job `5e4c91aa-521` ran the dense baseline, LServe sparse attention, and evaluator end-to-end without errors.
- LServe reduced attention-token work by 89.8%, but output fidelity was poor (`output_cosine=0.453`), so this does not yet support the core claim.
- Updated the synthetic fixture to match the paper's streaming-head and reusable-selector locality assumptions before the next run.

## Stop Justification
- Completed at milestone `method_runs`.
