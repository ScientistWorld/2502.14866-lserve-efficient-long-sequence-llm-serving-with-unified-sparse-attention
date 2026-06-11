# Evaluation Targets

## Primary: attention_fidelity_efficiency and attention_fidelity_efficiency_8k

Tests whether a candidate long-context serving method preserves dense-attention
outputs while reducing the amount of attention work.

- **Reference baseline**: `dense` computes full attention and defines the output
  target.
- **Sparse baseline**: `streaming_only` applies sink-plus-local attention to all
  heads. It should reduce work but miss distant retrieval pages, demonstrating
  that the fixture is not solved by generic static sparsity.
- **Benefit metric**: `attention_token_reduction` (higher is better)
- **Fidelity metrics**: `output_cosine` (higher is better), `relative_mse`
  (lower is better)
- **Selection metric**: `anchor_page_recall` checks whether selected retrieval
  pages include the planted distant target pages.
- **Constraint metric**: `selector_calls` (lower is better for the same reuse
  interval and output quality)
- **Diagnostics**: `sparse_attention_tokens` and `dense_attention_tokens`
  record the absolute work counts used to compute the reduction.
- **How to run**: execute `bash scripts/reproduce.sh`, or run a candidate that
  writes the same artifact format to `checkpoints/` and then execute
  `bash scripts/evaluate.sh`.

## Secondary: selector_reuse_efficiency

Tests whether a candidate can reduce page-selection overhead while preserving
the same output fidelity.

- **Benefit metric**: `selector_calls` (lower is better)
- **Fidelity metrics**: `output_cosine`, `relative_mse`, and
  `anchor_page_recall`
- **Constraint metric**: `attention_token_reduction` must remain paired with
  fidelity so candidates cannot improve overhead by dropping useful context.
