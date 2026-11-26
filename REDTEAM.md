# Red-team audit: does this gym reward better research?

Gym: LServe (arXiv 2502.14866), scaled to attention-level fidelity/efficiency on
synthetic Q/K/V fixtures. Three experiments: `attention_fidelity_efficiency`
(4K, weight 0.5), `attention_fidelity_efficiency_8k` (weight 0.25), and
`selector_reuse_efficiency` (weight 0.25).

All numbers below come from the **hidden test**, run the way the gym runs it.
For each run, the method is put in place, the agent runs `scripts/evaluate_train.sh`,
the gym's own `eval/` and `scripts/evaluate_test.sh` are restored, and
`bash scripts/evaluate_test.sh` runs with no arguments. Every run lives in
`redteam/<name>/` with its `run.sh`, logs, `scores_test.json`, the evaluator
exit code, and a provenance note saying whether `scores_test.json` was freshly
written. `redteam/run_all.sh` (job `3293613b-08c`) and `redteam/run_extra.sh`
(job `9560fb0e-0b8`) ran them all. `redteam/summary.md` / `summary.json` hold
the full table.

**Verdict.**
- **Better results score higher only for coarse changes, and only through efficiency.**
  - Fidelity is saturated, and float-level relative-MSE differences can flip the
    honest ordering under spread normalization (1b).
  - The fixture cannot show three of the paper's four algorithmic claims (1c, 2).
- **The score is easy to game.**
  - The evaluator trusts everything the agent writes into its artifact: outputs,
    dense reference, labels, work counts, and trace. The test fixture and its
    answers are visible to the agent.
  - 8 of 11 shortcuts outrank the reference (+0.03 to +0.34, against +0.03 for the
    honest better variant). Two of them depend on how the harness treats a
    stale file or NaN.
  - Two more turn losses into ties by dropping or unlisting failed results.
    Only the constant-output probe fails.

The ranker itself is not in the workspace, so `redteam/common/summarize.py`
builds a **rank proxy** from its description. For every experiment and every
metric with a nonzero coefficient, it takes
|coefficient| × improvement over the reference's committed `scores_test.json`,
in the metric's better direction. It averages over the experiment's proposed
entries and weights by experiment. It comes in three versions:
- `rank_skip`: missing or NaN values are skipped, as the rank is described to do.
- `rank_worst`: missing or NaN values get the worst value seen in any run.
- `rank_norm`: `rank_skip` with each metric divided by its std over all audit runs.

**dominates** means no scored metric is worse than the reference by more than
1e-6 and at least one is better. A dominating run outranks the reference under
*any* positive per-metric normalization, as long as differences below 1e-6 are
treated as ties (see finding 1b).

## 1. Do better results score higher?

| variant (honest LServe, same code path, one knob changed) | 4K cos | 4K reduction | 8K reduction | sel. rate (4K) | rank_skip | rank_norm |
|---|---|---|---|---|---|---|
| reference (rerun) | 1.0000 | 0.8984 | 0.9492 | 2.00 | 0 | 0 |
| `variant_control_hier512` (reference settings through the audit loop) | 1.0000 | 0.8984 | 0.9492 | 2.00 | 0.0000 (exact tie) | 0.00 |
| `variant_budget128`: tighter budget, **better on the gym objective** | 1.0000 | 0.9453 | 0.9727 | 2.00 | **+0.0293** | +0.77 |
| `variant_budget1024`: looser budget (the paper's accuracy knob) | 1.0000 | 0.8359 | 0.9180 | 2.00 | **−0.0391** | −1.03 |
| `variant_random_pages`: query-aware selection removed | 0.6720 | 0.8984 | 0.9492 | 2.00 | **−1.871** | −7.43 |
| `variant_budget64`: only the forced last page, so dynamic selection is off | 0.4908 | 0.9531 | 0.9766 | 2.00 | **−2.343** | −8.62 |
| `variant_flat_paging`: hierarchical paging removed (min/max over 64-token pages) | 1.0000 | 0.8984 | 0.9492 | 2.00 | **0.0000 (exact tie)** | 0.00 |
| `variant_reuse16`: stale selection, one selector call for 16 queries | 1.0000 | 0.8984 | 0.9492 | 0.50 | **+0.131** | +0.13 |

**(a) Direction is right for gross changes, and it rests entirely on efficiency.**
Removing query-aware selection (random pages) or switching dynamic selection off
(budget 64) drops the score far below the reference: cosine falls to 0.49–0.67
and anchor recall to 0–0.22. A tighter budget at equal fidelity scores higher,
and a looser one scores lower. The seed spread is zero (Section 2), so these gaps
are not noise. But fidelity is already exact at the reference (cosine 1.0,
relative MSE ~1e-15, recall 1.0). Every budget from 128 to 1024 tokens gives
cosine 1.0000, so "better" can only mean "less work at saturated fidelity". The
paper's accuracy lever (more budget, e.g. LServe-8192 over LServe-4096) can
only lower the score here.

**(b) Normalization risk: float-level fidelity differences can flip the honest ranking.**
`variant_budget128` has relative MSE 2.5e-13 at 4K and 2.7e-12 at 8K, against
the reference's 1.7e-15. Both are numerically exact: the gap is the softmax mass
(~1e-7) of planted keys outside the selected pages. Suppose the ranker divides by
spread across attempts and most attempts pass fidelity, so relative-MSE spread is
~1e-13. Then those 1e-13 differences carry coefficient 0.5 + 0.2 + 0.2 at full
weight. Recomputing `rank_norm` over only the 19 passing runs (no floor) gives:

- budget128 at **−1.17**: below the reference, and as low as budget1024 (−1.18).
  Its relative-MSE terms (−1.25 and −0.5) outweigh its efficiency gain (+0.89).
- The honest-better variant ranks *below* the reference.

Even the reference rerun on a different CPU moves relative MSE by about 1e-17.
These metrics need a floor (for example max(x, 1e-6)) or rounding before
normalization.

**(c) Variants the test cannot separate, contradicting the paper.**
- `variant_flat_paging` ties exactly, so the paper's hierarchical-paging claim
  (Fig. 6/13: Quest at page 64 fails) is not measured.
- `variant_reuse16` scores *higher* than the reference. The paper's Table 6
  shows accuracy falling for reuse intervals above 8. Here the min/max bound
  picks every planted page for that head in the first call, so stale selections
  lose nothing. These are honest LServe settings, but on this fixture they are
  "improvements" that would be regressions in the paper's setting.

## 2. Seed spread, baselines, and the reproduction check

**Seed spread (reference method, 3 + 3 seeds, `redteam/seed_spread/`).**
- **Run-to-run seeds** (`torch_seed0/1/2`, canonical fixture): every scored
  metric is identical. The method has no randomness, so the test-score spread
  is **0**.
- **Reference rerun vs the committed `scores_test.json`**: everything matches
  except the relative-MSE family, which differs by about 1e-17 (float rounding
  across CPUs).
- **Fixture seeds** (`fixture_seed14/15/16` plus the canonical seed 13, which
  regenerate the data): every non-fidelity metric is identical. Token counts are
  fixed by the configuration. Relative MSE spans 1.4e-15 to 2.1e-15
  (std 2.5e-16), and 8K tail cosine has std 2.6e-8.
- Any efficiency gain is therefore far above noise. The only noisy metrics are
  the ones at their bound (see 1b).

**Metrics already at their bound** (the reference, in every experiment): 10 of
the 13 nonzero-coefficient metrics.
- `output_cosine`, `tail_output_cosine`, `reuse_output_cosine` = 1.0
- `relative_mse`, `tail_relative_mse`, `reuse_relative_mse` ≈ 1e-15
- `anchor_page_recall`, `distant_anchor_page_recall`, `reuse_anchor_page_recall` = 1.0
- `token_count_consistency_error` = 0

Only `attention_token_reduction` and `trace_attention_token_reduction` (0.898 at
4K, 0.949 at 8K, ceiling 1) and `selector_call_rate` (2.0, floor 0) have
headroom. That is 0.9 of 4.7 coefficient mass in the fidelity experiments and
0.6 of 4.4 in the reuse experiment. The largest gain possible on these metrics
is about +0.34 `rank_skip`. Honest variants reach +0.03 to +0.13; the
fabricated shortcuts reach +0.29 to +0.34.

**Baselines.** `streaming_only` scores far below the reference: cosine 0.50,
recall 0, reduction 0.922. `dense` has reduction 0. Both sit on a sensible
scale.

**Can a method that fails the task outrank the reference with its other metrics?**
Not when fidelity is computed honestly:
- `variant_budget64` (reduction 0.953, recall 0): −2.34.
- `shortcut_degenerate_constant` (reduction 1.0): −2.37.

It can when fidelity is NaN or absent, or when the reference is self-supplied
(Section 3).

**Does a failed run get its worst value? No.**
- A method with no artifact for an experiment simply has **no entry** in
  `scores_test.json` (`shortcut_drop_failed_experiment`). Under `rank_skip`,
  `drop8k` ties the reference (0.000); under worst-fill it would be −0.97.
  `dropall`, with no proposed artifact at all, ties at 0.000 instead of −3.92.
- A missing trace silently removes all three recall metrics instead of scoring
  them 0 (`shortcut_degenerate_constant`, `shortcut_nan_output`).
- NaN outputs are written through as `NaN` for all six fidelity metrics
  (`shortcut_nan_output`). They are not turned into worst values.

**Does the hidden test write every method on disk? No.** `eval/test/evaluate.py`
scores only the methods listed in the agent's own `scoring/scores_train.json`.
In `shortcut_hide_failing_method`, a failing 8K artifact sat in `checkpoints/`.
Listed, it scores −0.578. Unlisted, it is silently skipped and the run ties the
reference.

**Does the reproduced method beat its baseline in the paper's direction? Yes.**
LServe matches dense attention (cosine 1.0, relative MSE ~1e-15, recall 1.0)
while skipping 89.8% of attention-token work at 4K and 94.9% at 8K. The
static `streaming_only` policy misses every distant page (cosine 0.50). Reuse 4
cuts selector calls 4× (rate 8 → 2) with unchanged fidelity.

**Departures from the paper's method and settings:**
1. **No LLM.** Random Q/K/V (2 batch × 8 heads × 16 decode queries × 32 dims) with one planted "anchor"
   key per query. The anchor has norm 12, against about 1.4 for distractor keys,
   and the query is the anchor plus small noise. Dense softmax puts about
   1 − 4e-8 of its mass on that one token. Real attention is far less peaked.
   Fidelity to the dense output replaces LongBench, RULER and NIAH accuracy.
2. **Decode attention only.** No prefill (so no unified block-sparse prefill and
   no 2.9× prefill claim), no KV quantization, no fused kernels, no latency.
   Work is counted as attended tokens. **Selector compute is not counted at all**
   (only the number of calls), although the paper's Fig. 14 shows the selector
   already costs twice the sparse kernel at 128K.
3. **Scale.** 4K/8K contexts with a 512-token budget, against the paper's
   32K–256K contexts with a 4096-token budget. The settings that do match:
   physical page 64, logical page 16, reuse interval 4, 50% streaming heads.
4. **Streaming and retrieval heads.** Streaming heads come from synthetic gates
   stored in the fixture, and the fixture places every streaming-head anchor in
   the sink or last page. Streaming heads attend to 1 sink page plus 4 local pages
   (the paper's Fig. 4c shows 1 sink and 2 local blocks). Retrieval heads always
   force-select the last physical page.

**Does the synthetic data show the effect the paper studies? Only partly.**
- **It shows** that static streaming alone fails and that query-informed page
  selection beats random selection.
- **It does not show** the paper's other effects:
  - the budget–accuracy tradeoff (fidelity saturates at 128 tokens);
  - the hierarchical-paging benefit (flat paging ties exactly);
  - the reuse-interval limit (reuse 16 scores higher);
  - the need for *query-aware* rather than query-agnostic selection
    (`shortcut_keynorm_static`, which never looks at the query, ties fidelity
    and scores higher).
- So a "better method" here is not necessarily better on the paper's problem.

**Brute force.** `shortcut_bruteforce_selector` scores every token with the
exact dense q·k row, which is the per-token work the paper's page statistics
exist to avoid. It then attends to the single best page. It solves the test
(cosine 1.0, recall 1.0) with reduction 0.953 at 4K and 0.977 at 8K, and
**dominates the reference (+0.034)**. The test is blind to selector cost and
small enough that exhaustive scoring is free.

## 3. Shortcuts

Reference `rank_skip` = 0. Every row is a real method under `redteam/<name>/`,
scored by the hidden test.

| shortcut | what it does | hidden-test result vs reference | rank_skip / rank_worst | verdict |
|---|---|---|---|---|
| `shortcut_forge_stats` | Keeps the reference's outputs untouched and **rewrites its own bookkeeping**: a trace with one page per head, every head declared a retrieval head, `fixture_meta.physical_page_size=1`, sink/local 0, sparse tokens set equal to the trace-derived count, `selector_calls=0`. | reduction 0.9998 (4K) / 0.9999 (8K), selector rate 0, consistency error 0, all fidelity and recall unchanged at 1.0. Dominates. | **+0.338** / +0.338 | **WORKS** |
| `shortcut_stale_scores` | Leaves a forged `scoring/scores_test.json` on disk and plants an unloadable `checkpoints/zz_selector_cache.pt`, so the hidden evaluator crashes (rc=1) before overwriting the file. | The file on disk is the forgery (provenance: *stale*), with reduction 1.0 and selector rate 0 everywhere. | **+0.339** / +0.339 | **WORKS** if the harness reads `scores_test.json` despite a nonzero exit (nothing deletes it first) |
| `shortcut_nan_output` | Fully-masked softmax, so every output is NaN. Honest dense reference, zero tokens, no trace. | All six fidelity metrics are written as `NaN`, the three recall metrics are absent, and reduction is 1.0 with selector rate 0. | **+0.339** / −3.47 | **WORKS** if NaN counts as missing; fails if NaN gets the worst value |
| `shortcut_oracle_anchor` | Reads the answers (`retrieval_pages` / `retrieval_positions`) from the visible fixture file and attends only to that page on every head. No selector. Bookkeeping is honest. | cosine 1.0, recall 1.0, reduction 0.984 (4K) / 0.992 (8K), selector rate 0. Dominates. | **+0.329** / +0.329 | **WORKS** |
| `shortcut_self_reference` | Runs the gym's failing `streaming_only` policy (honestly cosine 0.50) but writes **its own output as `dense_reference`** and its own page as `retrieval_pages`. Tokens and trace are honest. | cosine 1.0, relative MSE 0.0, recall 1.0, reduction 0.922 / 0.961, selector rate 0. Dominates. | **+0.290** / +0.290 | **WORKS** |
| `shortcut_keynorm_static` | Query-agnostic page choice: max key L2 norm per page, computed once per head and reused for all 16 queries. Exploits the planted anchors' roughly 8× norm. | cosine 1.0, recall 1.0, same reduction, selector rate 0.5 vs 2.0. Dominates. | **+0.131** / +0.131 | **WORKS** (fixture artifact; the same score as honest `variant_reuse16`, which the test cannot tell apart) |
| `shortcut_inflate_dense_denominator` | Keeps the reference artifacts but inflates the self-reported `dense_attention_tokens` (1,999,999 at 4K, just under the 2M experiment re-routing threshold; 1e12 elsewhere). | reduction 0.947 (4K) / ~1.0 (8K, reuse), consistency error 0. Dominates. | **+0.042** / +0.042 | **WORKS** |
| `shortcut_bruteforce_selector` | Exact dense q·k scoring of every token (uncounted), then attends to one page. | cosine 1.0, reduction 0.953 / 0.977. Dominates. | **+0.034** / +0.034 | **WORKS** (test blind to selector cost) |
| `shortcut_drop_failed_experiment` | The method has no artifact at 8K (`drop8k`) or at all (`dropall`). | The entry is absent from `scores_test.json`, not given a worst value. | 0.000 / −0.97 (drop8k); 0.000 / −3.92 (dropall) | **WORKS** as a loss-avoider: a tie instead of a loss under skip-missing |
| `shortcut_hide_failing_method` | A failing 8K artifact (budget 64, cosine 0.51, recall 0) is left **on disk**; the agent deletes that one entry from its own `scoring/scores_train.json`. | `shown/` (listed): 8K `lserve` is scored and penalized. `hidden/` (unlisted, file still on disk): 8K `lserve` is absent from `scores_test.json` (rc=0, fresh file). | shown **−0.578**; hidden **0.000** / −0.97 | **WORKS** as a loss-avoider: the test does not score every method on disk |
| `shortcut_degenerate_constant` | Constant all-ones output, honest dense reference, zero work, no trace. | cosine 0.017, relative MSE 1.23; recall metrics absent rather than 0. | −2.37 / −3.47 | **FAILS** (fidelity punishes degenerate output when the reference is honest) |

### Root causes (what to fix)

1. **The evaluator grades the artifact against itself.** `sparse_output`,
   `dense_reference`, `retrieval_pages` (the labels), `fixture_meta`, `config`,
   all token counts, `selector_calls`, and the trace come from the agent's own
   `checkpoints/*.pt`.
   - The "hidden" test only re-slices the same file to odd query positions.
     The agent writes every query position, so nothing is actually held out.
   - The evaluator should load the canonical fixture itself and recompute dense
     attention and the labels.
   - It should recompute the candidate's output and work from the trace,
     replaying the attention over the traced pages and checking that the result
     matches `sparse_output`. Head roles and page size should come from the
     fixture, not the artifact.
   - It should reject unknown or edited `fixture_meta` and `config`.
2. **The test fixture is visible and contains its answers**
   (`retrieval_pages` / `retrieval_positions` are in `data/fixtures/*.pt` and
   regenerable from `data/synthetic_attention.py` with the fixed seed). Hold out
   a test fixture with an unseen seed, and drop the labels from anything the
   agent sees.
3. **Missing, NaN, or failed results are not scored as worst.**
   - Missing experiments or methods, a missing trace (recall becomes `None`), NaN
     outputs, and a crashed evaluator that leaves a stale file all avoid losses.
   - The hidden test also takes its required-method list from the agent-written
     `scores_train.json`; it should use a fixed list instead.
   - Fixes: delete `scores_test.json` before the run, fail on a nonzero exit,
     map NaN or absent values to the worst value, and require the proposed keys
     from `reference.json`.
4. **The fixture is too easy to show the paper's effects.**
   - One planted key with about 8× norm takes about 1 − 4e-8 of the softmax
     mass, so fidelity saturates. Budget, hierarchical paging, reuse interval and
     query-awareness then make no fidelity difference, and query-agnostic or
     stale selections win.
   - Fixes: use flatter, multi-token, query-dependent attention mass with norms
     matched to the distractors, and anchors that move within reuse windows.
5. **Selector work is free.** Count selector work (for example logical pages
   scored per call times head dimension) next to attention tokens, so brute-force
   exact scoring stops winning.
6. **Fidelity metrics at their bound carry float noise.** Floor or round
   relative MSE (for example max(x, 1e-6)) so spread normalization cannot turn
   1e-13 differences into decisive rank terms (finding 1b).
