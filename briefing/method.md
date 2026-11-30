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
quantization. This reproduction implements LServe's decode-stage algorithm as a
page-selection policy for a real, frozen LLM (`method/lserve_policy.py`), run by
the gym's evaluator on Qwen2.5-0.5B-Instruct with 8192-token LongBench prompts:

- 50% of the KV heads are streaming heads (one 64-token sink page plus four
  local pages, i.e. sink 64 + local 256 tokens). Heads are ranked by a gate
  value, and the threshold is the median gate, as in the paper. The paper takes
  its gates from DuoAttention's optimization. Here a KV head's gate is
  calibrated on the visible episodes as the dense attention mass it puts
  outside the streaming pattern (`method/calibrate_heads.py`). This is the
  main deviation from the paper's pipeline.
- Retrieval heads use hierarchical paging: 16-token logical pages inside
  64-token physical pages, with channel-wise key min/max per logical page
  stored in fp16. Pages are scored with Eq. 2, then max-reduced to physical
  pages, and the top-K pages are kept (always including the most recent page).
  For GQA, a page's score is the max over the group's query heads.
- Reusable page selection with reuse interval 4.
- The token budget of the retrieval heads is derived from the evaluator's
  per-step work budget, after paying for the streaming heads and the amortized
  selector metadata reads. At the main budget this gives 1024 tokens (16
  pages, 12.5% of the context, the paper's LServe-4096 at 32K ratio). At the
  tight budget it gives 512 tokens.

KV quantization, prefill sparsity and wall-clock speed are not reproduced.
Work is counted as bytes of KV traffic instead of time.

## Main Claims

- Static streaming heads and dynamic page pruning are compatible and compound
  their attention-work reductions.
- Hierarchical page selection preserves long-context retrieval quality even with
  larger physical pages.
- Reusing page selections reduces selector overhead with little output-quality
  loss.
- The full system improves prefill and decode efficiency while maintaining
  long-context benchmark accuracy.
