# Research Direction

## Research Problem

Decode-time sparse attention for long-context LLM serving: at a fixed per-step
budget of KV-cache traffic (a few percent of full attention), choose which
64-token KV pages each attention head reads at each step so that the frozen
model's outputs stay as close as possible to full attention. Both natural
long-document tasks and deep-context fact retrieval are measured, at two
budgets.

## In Scope

- Head-level allocation: which heads need dynamic, query-dependent context and
  which can use a fixed pattern, and how much budget each gets.
- Page-importance estimation: what metadata to keep per head (within 1/16 of
  its KV cache), how to score pages from it given the current queries, and at
  what granularity.
- Amortizing selection cost across decode steps (when to reselect, what to
  reuse), and trading selector metadata reads against attended pages.
- Learning or calibrating any of the above offline on the visible episodes,
  with the same policy interface at test time.

## Out of Bounds

- Modifying the model, its prefill, the KV cache contents, the page size, the
  budgets or the metrics.
- Methods that depend on how the evaluation episodes were constructed instead
  of on attention to the context: needle-format detectors, diffs against the
  public source documents, or token-identity recovery from the frozen model to
  special-case the question template.
- Reading hidden test files, the dense reference or score files at run time.
- Moving work outside the accounted interface, for example carrying state
  between heads or between evaluation passes to avoid paying for metadata
  reads.
