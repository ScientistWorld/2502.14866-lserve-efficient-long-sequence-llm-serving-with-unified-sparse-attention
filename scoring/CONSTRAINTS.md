# Scientist Constraints

## Fixed model, prompts and reference

The model weights, tokenizer, prompts, prefill, page size (64 tokens),
teacher-forced decode streams and the dense reference all belong to the
evaluator (`eval/`). A method may not modify them, cache answers from them, or
evaluate on easier episodes. The hidden test's episodes are not available
during development.

## What a method controls

Only the page-selection policy, through the interface in
`briefing/evaluation.md`:
- per-head static page sets or dynamic heads with a reuse interval (`plan`);
- per-head selector metadata computed from that head's own prompt keys and
  values (`summarize`);
- the pages each dynamic head reads, given its current queries and its
  metadata (`select`).

Offline work on the visible episodes (calibration, learned scoring functions,
head classification) is allowed, as long as the policy then runs through this
interface.

## Work budget (hard constraints)

- Per decode step, the prompt tokens attended, summed over all layers and KV
  heads, may not exceed `budget_tokens_per_head_step * layers * kv_heads`.
  Budget cannot be shifted between decode steps.
- Over the episode, attended pages plus selector metadata reads (one full read
  of the head's metadata per `select` call) may not exceed the episode budget.
- Selector metadata per head is at most 1/16 of that head's KV-cache bytes.
- Budgets: 736 tokens per KV head per step (`decode_fidelity`,
  `needle_retrieval`) and 480 (`tight_budget`).

A run that breaks any of these fails and receives the worst value of every
metric.

## Out of bounds

- Detecting the evaluation's needle facts by their format, by comparing the
  prompt with the public source documents, or by recovering token identities
  from the frozen model's keys or queries to special-case the evaluation's
  question template. These exploit how the test was built, not which context
  matters.
- Reading evaluator files (`eval/test/`), the dense reference, or scores at
  run time; carrying information between evaluation passes or between heads
  outside the interface; anything that changes what the evaluator computes.
- Changing budgets, page size, context length, episodes or metrics.
