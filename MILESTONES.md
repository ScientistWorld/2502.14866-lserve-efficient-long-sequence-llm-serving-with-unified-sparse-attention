# Reproduction Milestones

**Current: core_claim_plus**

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
