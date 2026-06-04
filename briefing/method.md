# Paper's Method

## Key Contribution

LServe is a long-context LLM serving system that unifies several structured
sparse-attention patterns in one block/page-oriented attention framework. Its
central claim is that attention work can be skipped in hardware-friendly blocks
while preserving long-context accuracy.

## Approach

The method statically partitions attention heads into retrieval heads and
streaming heads. Streaming heads use an attention-sink plus local-window pattern,
which keeps their context cost nearly constant. Retrieval heads keep global
access but, during decoding, attend only to selected physical KV pages.

For dynamic page selection, LServe builds hierarchical pages. Small logical pages
store channel-wise key minima and maxima, and multiple logical pages are grouped
inside a larger hardware-friendly physical page. For each query, the selector
scores logical pages using the query and min/max key representatives, reduces
those scores to physical pages, and keeps the top pages under a fixed token
budget. Adjacent decoding steps reuse selected pages for a short interval to
reduce selector overhead.

The full paper implements these computations with fused CUDA/PTX kernels and KV
quantization. This reproduction implements the same attention-level algorithm in
PyTorch at smaller scale so that the computational steps are inspectable and
portable in the gym.

## Main Claims

- Static streaming heads and dynamic page pruning are compatible and compound
  their attention-work reductions.
- Hierarchical page selection preserves long-context retrieval quality even with
  larger physical pages.
- Reusing page selections reduces selector overhead with little output-quality
  loss.
- The full system improves prefill and decode efficiency while maintaining
  long-context benchmark accuracy.
