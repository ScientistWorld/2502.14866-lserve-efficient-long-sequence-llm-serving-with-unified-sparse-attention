# Evaluation

## Metrics

The gym measures both the benefit and the constraint side of long-context
serving in a scaled attention-level benchmark.

- `output_cosine`: cosine similarity between candidate and dense-reference
  attention outputs. Higher is better.
- `relative_mse`: mean squared output error normalized by dense-reference output
  energy. Lower is better.
- `attention_token_reduction`: fraction of dense attention-token work skipped by
  the candidate. Higher is better only when output fidelity remains high.
- `selector_calls`: number of dynamic context-selection decisions made by the
  candidate. Lower is better for the same reuse interval and output quality.

## Baselines and Targets

The experiment compares candidate serving behavior against a dense reference
attention run on the same synthetic long-context fixture. Good results are not
simply the sparsest results: they must keep outputs close to the dense reference
while showing measurable reductions in attention-token work.

The target values for this workspace are stored in `scoring/reference.json`.
Those values define reference points for the scaled gym and are paired with
`scoring/scores.json`, which contains only values produced by running this
reproduction.

## Evaluation Protocol

Run the same prompts, models, maximum context settings, decoding policy, and
preprocessing for every candidate and baseline in a given experiment. Use
deterministic generation when possible so that output differences reflect the
serving system rather than sampling noise.

Evaluate `attention_fidelity_efficiency`, `attention_fidelity_efficiency_8k`,
and `selector_reuse_efficiency`. Future extensions may add natural
long-context tasks, reasoning tasks, and serving-latency comparisons, but those
are not part of the current scored gym.

For scaled runs, keep the benchmark non-trivial: use enough examples and context
lengths that a degenerate or overly aggressive serving policy loses measurable
accuracy. Report all benefit metrics and constraint metrics together.
