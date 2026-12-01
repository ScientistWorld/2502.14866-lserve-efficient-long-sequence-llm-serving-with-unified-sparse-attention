> Superseded: this file describes the earlier synthetic-fixture gym. The current gym and its audit are described in `briefing/evaluation.md` and `HARDENING.md`.

# Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the test script calls `eval.test.evaluate` and writes `scoring/scores_test.json` by default.
- Checked that both slice evaluators read method-produced checkpoint artifacts rather than importing or rerunning `method/`.
- Grepped for train/test cross-imports and hardcoded method defaults in the train/test evaluator scripts; none were found.
- Checked `scoring/reference.json` for paper-agreement metric names and formulas; no paper-agreement metrics are present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both train/test scripts, `py_compile` on both slice evaluators, and parsed `scoring/reference.json`.

## Changed

- Strengthened both slice evaluators beyond the original even/odd split by adding:
  - tail-query output fidelity metrics,
  - selector-reuse-position output fidelity metrics,
  - distant-anchor page recall outside sink/local streaming pages,
  - selector-reuse-position anchor recall,
  - trace-derived attention-token reduction,
  - token-count consistency error between reported stats and trace-derived work.
- Added required `description` fields to every metric in `scoring/reference.json`.
- Added the new anti-shortcut metrics to each existing experiment in `scoring/reference.json`; no new experiments were created and method result blocks were not changed.

## Runtime Concerns For Runner Iteration

- The new trace-derived token metric depends on `selected_pages_trace`, `retrieval_head_indices`, fixture metadata, and LServe-style config fields. Current artifacts appear to include these fields, but the runner should verify generated `scores_train.json` and `scores_test.json` contain every reference metric for every scored method.
- `selector_calls` is still a reported-stat metric scaled by slice fraction because the trace does not prove whether an unchanged page selection came from cache reuse or recomputation. The new consistency metric narrows stat-gaming risk, but selector-call accounting remains partly trust-based.
- Train/test still use the same saved method artifacts and split query positions by parity. This keeps test lightweight, but it means methods that directly fabricate artifact tensors and traces can still game both slices if they know the artifact contract.
