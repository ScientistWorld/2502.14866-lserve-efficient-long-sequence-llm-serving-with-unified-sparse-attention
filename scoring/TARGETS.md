# Evaluation Targets

All three experiments score a decode-time KV page-selection policy for the
frozen Qwen2.5-0.5B-Instruct model on 8192-token LongBench prompts with two
inserted needle facts (`briefing/evaluation.md` has the full protocol). The
reference row is the `lserve` row of `scoring/scores_test.json`.

## Primary: decode_fidelity (weight 0.40)

- **Benefit metrics:** `next_token_tv` (lower is better, coefficient 1.0) and
  `top1_agreement` (higher is better, 0.5) on the 32 reference-answer steps.
- **Constraint:** decode work of at most 736 tokens per KV head per step (9.0%
  of full attention), enforced per step and per episode, with selector
  metadata reads charged and metadata capped at 1/16 of the KV cache. A
  violation fails the run, and every metric gets its worst value.
- **Diagnostics:** `next_token_kl`, `attention_recall`, `work_fraction`,
  `selector_work_fraction`.
- **Baselines:** `dense` (full attention, the fidelity target, 100% work),
  `streaming_only` (sink + recent pages), `quest_page64` (query-aware page
  selection at 64-token page granularity, selector every step).

## Primary: needle_retrieval (weight 0.35)

- **Benefit metrics:** `needle_accuracy` (higher is better, 1.0) and
  `needle_tv` (lower is better, 0.5) on the needle-answer steps.
- **Constraint:** the same 736-token budget, metadata cap and failure rule.
- **Diagnostics:** `needle_kl`, `work_fraction`.
- **Expected ordering:** `dense` (about 0.99) > `lserve` > `quest_page64` >>
  `streaming_only` (near 0). The hidden test's needles use phrasings and value
  formats that do not appear in the visible slice.

## Secondary (stress / headroom): tight_budget (weight 0.25)

- **Benefit metrics:** `next_token_tv` (1.0), `top1_agreement` (0.3) and
  `needle_accuracy` (0.5) on the same episodes.
- **Constraint:** 480 tokens per KV head per step (5.9% of full attention),
  enforced the same way.
- **Diagnostics:** `work_fraction`, `selector_work_fraction`.

## How to run

`bash scripts/reproduce.sh` rebuilds the reference end to end.
`bash scripts/evaluate_test.sh` (no arguments) scores every
`checkpoints/*.policy.json` on the hidden test.
