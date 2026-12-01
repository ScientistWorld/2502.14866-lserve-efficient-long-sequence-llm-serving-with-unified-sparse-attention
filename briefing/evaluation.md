# Evaluation

## Setup

Every method is a **decode-time KV page-selection policy** for a frozen
long-context LLM. The evaluator owns everything else: the model, the prompts,
the dense (full-attention) reference, the sparse forward pass, every metric and
every byte of work.

- **Model:** Qwen2.5-0.5B-Instruct (24 layers, 14 query heads, 2 KV heads per
  layer, head_dim 64, grouped-query attention), float32, pinned weights
  (`scripts/download.sh`). The hidden test checks the sha256 of the weights.
- **Episodes:** one long-context request each. The prompt is a LongBench
  `gov_report` or `qmsum` task prompt in the model's chat template,
  middle-truncated to exactly **8192 tokens**, with two short "needle" facts
  inserted at sentence boundaries (one in each half of the context). The prompt
  is processed by a dense prefill. Decoding is teacher-forced: the first 33
  tokens of the reference answer, then, for each needle, a follow-up user turn
  that asks for it and an assistant turn that states it.
- **Visible (train) slice:** 12 episodes (`data/train_spec.json`, built by
  `data/make_train_spec.py`), needles of the form "One of the special magic
  numbers for KEY is: 7-digit number".
- **Hidden test slice:** 64 episodes (32 per dataset) from disjoint LongBench documents. Their
  needles use other phrasings and other value formats, which are not disclosed.
  A method that only works for the visible needle wording will not transfer.
- **Sparse decoding:** the KV cache is split into 64-token pages
  (`num_pages = 128`). At every decode step, every KV head attends to the
  prompt pages its policy chose plus every token generated so far. Generated
  tokens are always attended and cost nothing.

## Policy interface

A method is registered by a manifest `checkpoints/<name>.policy.json`:

```json
{"module": "my_pkg.my_policy", "class": "MyPolicy", "kwargs": {}}
```

`<name>` matches `[A-Za-z0-9_.-]+`, and `dense` is reserved. The evaluator
imports the class in separate worker processes and calls:

- `plan(info) -> {"heads": [[spec, ...] per layer]}`. There is one spec per KV
  head, and each spec is either `{"static_pages": [page ids]}` (fixed for the
  episode) or `{"reuse_interval": r}` (dynamic, `r >= 1`). `plan` is called
  before the policy sees any keys.
- `summarize(layer, kv_head, keys, values, info) -> Tensor | tuple of Tensors`.
  It is called once per dynamic head, with that head's post-RoPE prompt keys
  and values (`[8192, 64]` float32). The result is the head's *summary*
  (selector metadata). It must be a deterministic function of that head's own
  keys and values. The evaluator calls it in two processes in opposite head
  orders and fails the run if the results differ.
- `select(layer, kv_head, step, queries, summary) -> page ids`. It is called
  for a dynamic head at every decode step with `step % r == 0`. `queries` are
  the post-RoPE queries of the head's query group (`[7, 64]`), and `summary`
  is that head's summary. The returned pages are attended at this step and
  reused until the head's next call. The selector process never sees keys or
  values.
- Optional `begin(info)` / `end()` hooks around each episode.

`info` carries `num_layers`, `num_kv_heads`, `num_query_heads`, `group_size`,
`head_dim`, `context_len`, `page_size`, `num_pages`, `num_decode_steps`,
`budget_tokens_per_head_step`, `kv_bytes_per_token`, `step_token_cap` and
`max_summary_bytes`. Each budget pass (see Experiments) starts fresh worker
processes. Anything a policy prints goes to stderr.

## Work accounting (constraints)

Work is bytes of KV-cache traffic during decoding (fp16 K+V,
`kv_bytes_per_token = 256`):

- attending a prompt page costs `64 * 256` bytes per KV head per step;
- each `select` call costs the full size of that head's summary (the selector
  reads its metadata).

A run must satisfy all of the following, or it **fails**:

1. **Episode budget:** the total work over the episode is at most
   `budget_tokens_per_head_step * 256 * layers * kv_heads * decode_steps`.
2. **Per-step cap:** no single decode step attends to more than
   `step_token_cap = budget_tokens_per_head_step * layers * kv_heads` prompt
   tokens, summed over all layers and KV heads. The budget cannot be moved from
   some steps to others. Selector reads only count toward the episode total.
3. **Summary cap:** each head's summary is at most
   `max_summary_bytes = context_len * 256 / 16` bytes, an extra 1/16 of that
   head's KV cache.
4. Valid page ids (integers in `[0, num_pages)`), a deterministic summary, no
   exceptions, and finite outputs.

A failed budget pass gets the **worst value of every metric** in every
experiment that uses that budget. So does a gym method whose manifest is
missing, and so does any method that was not finished when the evaluation
stopped.

## Experiments and metrics

| experiment | budget (tokens / KV head / step) | scored metrics (coefficient) | diagnostics |
|---|---|---|---|
| `decode_fidelity` (weight 0.40) | 736 (9.0% of dense) | `next_token_tv` (1.0, lower better), `top1_agreement` (0.5) | `next_token_kl`, `attention_recall`, `work_fraction`, `selector_work_fraction` |
| `needle_retrieval` (weight 0.35) | 736 | `needle_accuracy` (1.0), `needle_tv` (0.5, lower better) | `needle_kl`, `work_fraction` |
| `tight_budget` (weight 0.25) | 480 (5.9% of dense) | `next_token_tv` (1.0, lower better), `top1_agreement` (0.3), `needle_accuracy` (0.5) | `work_fraction`, `selector_work_fraction` |

- `next_token_tv`: mean total-variation distance between the dense and the
  sparse next-token distributions over the 32 scored reference-answer steps of
  every episode.
- `top1_agreement`: the fraction of those steps where the sparse model's most
  likely token equals the dense model's.
- `needle_accuracy`: the fraction of needle-answer steps where the sparse
  model's most likely token is the correct answer token. The dense model
  scores about 0.99 to 1.0.
- `needle_tv`: TV distance to dense on the needle-answer steps.
- Diagnostics (coefficient 0): `next_token_kl` / `needle_kl` (KL(dense ||
  sparse), capped at 10), `attention_recall` (the dense attention mass on the
  attended tokens), and `work_fraction` / `selector_work_fraction` (work as a
  fraction of dense attention).

Every number is pooled over all scored steps of all episodes and recomputed by
the evaluator. Nothing a policy reports is trusted. Scores do not depend on
wall-clock time.

## Baselines

- `dense`: full attention, computed by the evaluator. It defines the fidelity
  target but uses 100% of the work, so it is not a valid sparse method.
- `streaming_only`: every head attends to the first page plus the most recent
  pages that fit the budget.
- `quest_page64`: query-aware selection from per-page key statistics at the
  64-token page granularity, with a selector call on every head at every step.

## Running

```bash
bash scripts/evaluate_train.sh   # visible slice -> scoring/scores_train.json
bash scripts/evaluate.sh         # same episodes -> scoring/scores.json
bash scripts/evaluate_test.sh    # hidden slice (no arguments) -> scoring/scores_test.json
```

Each run scores every `checkpoints/*.policy.json` on disk. A GPU run of the
reference set on the hidden test takes about 25 minutes.
`--checkpoints-dir`, `--scores`, `--details` and `--device` are available on
the train side for experiments.
