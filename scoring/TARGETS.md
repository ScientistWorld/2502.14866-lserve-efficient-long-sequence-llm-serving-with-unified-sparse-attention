# Evaluation Targets

## Primary: attention_fidelity_efficiency

Tests whether a candidate long-context serving method preserves dense-attention
outputs while reducing the amount of attention work.

- **Benefit metric**: `attention_token_reduction` (higher is better)
- **Fidelity metrics**: `output_cosine` (higher is better), `relative_mse`
  (lower is better)
- **Constraint metric**: `selector_calls` (lower is better for the same reuse
  interval and output quality)
- **Diagnostics**: `sparse_attention_tokens` and `dense_attention_tokens`
  record the absolute work counts used to compute the reduction.
- **How to run**: execute `bash scripts/reproduce.sh`, or run a candidate that
  writes the same artifact format to `checkpoints/` and then execute
  `bash scripts/evaluate.sh`.
