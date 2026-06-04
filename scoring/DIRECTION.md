# Research Direction

## Research Problem

This gym studies efficient long-context attention for autoregressive language
model serving. The central question is whether a serving-time attention policy
can reduce long-context attention work while preserving dense-attention outputs.

## In Scope

Work should stay within sparse or compressed attention serving methods for a
fixed model state and fixed input tensors. In-bounds changes include page
selection policies, static or dynamic sparsity schedules, cache-budgeting
strategies, reuse policies, and implementation improvements that preserve the
same artifact and evaluation interface.

## Out of Bounds

- Replacing attention with a learned surrogate trained to imitate the output.
- Changing the evaluation fixture, context length, number of heads, or query
  count to make the task easier.
- Using extra retrieval models, rerankers, or answer-correction systems.
- Reporting attention-work reduction without the paired output-fidelity metrics.
