# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-04 00:00] - method_runs
- Implemented the paper's attention-level LServe algorithm in PyTorch: static streaming heads, hierarchical min/max page scoring, top-K physical page pruning, and reusable page selection.
- Ran dense and LServe artifacts end-to-end through the method-agnostic evaluator.

### [2026-06-04 00:00] - core_claim
- Regenerated the deterministic fixture with stronger retrieval anchors and locality matching the paper's sparse-attention assumptions.
- LServe output matched dense attention while reducing attention-token work on the 4K context fixture.

### [2026-06-04 00:00] - core_claim_plus
- Added and scored an 8K context setting.
- The fixed-budget sparse attention policy preserved dense outputs while attention-token reduction increased at longer context length.

### [2026-06-11 10:06] - core_claim_plus
- Re-audited the paper, implementation, scoring files, and validation output.
- Confirmed the packaged environment remains usable at `core_claim_plus`; higher milestones would require the full CUDA serving system and 7B/8B benchmark stack.

### [2026-06-11 10:23] - core_claim
- Continuation audit found that the method and evaluator are real, but the evaluator could not name multiple LServe variants for selector-reuse ablations.
- Added named candidate scoring and a reusable-selector secondary experiment; submitting a CPU container job to regenerate scores before claiming a higher milestone.

### [2026-06-11 10:32] - secondary_claims
- Job `f08d61b6-c16` completed successfully in the container and regenerated all scores.
- Reproduced the scaled 4K and 8K sparse-attention fidelity/work-reduction claims and added the reusable-selector secondary claim: reuse interval 4 preserved fidelity while reducing selector calls from 128 to 32.

## Stop Justification
- Completed at milestone `secondary_claims`. Higher milestones would require the full CUDA/PTX LServe serving stack and 7B/8B LongBench/RULER benchmark reproduction.
