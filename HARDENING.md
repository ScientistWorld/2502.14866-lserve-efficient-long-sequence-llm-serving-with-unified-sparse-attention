# Hardening report: LServe gym (arXiv 2502.14866)

There was no `REVIEW.md`. This report covers the hardening of the gym that
`REDTEAM.md` audited. All "after" numbers come from the **hidden test**, run
exactly as the gym runs it: `python -m eval.test.evaluate` on manifests in a
checkpoints directory. The final audit is
`redteam/hardening/results/` (job `be5edce6-a52`, 64 hidden episodes). The
intermediate 16-episode audit, with every shortcut, is in
`redteam/hardening/results_16ep/` (job `19bf1419-8c2`).

**Rank proxy.** For every metric with a nonzero coefficient:
|coefficient| × (improvement over the reference's `lserve` row in the
committed `scoring/scores_test.json`, in the metric's better direction) ×
experiment weight, summed (`redteam/hardening/analyze.py`, `rank_raw`).

**Paired SE.** Every method sees the same episodes, and each pooled metric is
a mean over episodes with equal step counts. So `rank_raw` is the mean of
per-episode rank differences, and its standard error across episodes is the
paired noise.

## Verdict

**Better results now score higher, and shortcuts do not pay.**
- **Honest variants:**
  - Variants that are better on this problem beat the reference by 4.6 to 7.3
    paired standard errors.
  - Removing a component the paper claims matters loses by 4.5 to 22 SE.
- **Shortcuts:** every measured one fails or ties the reference.
- **Old shortcuts:** the root causes of every shortcut in `REDTEAM.md` are gone
  by construction:
  - the evaluator recomputes everything;
  - the method never writes a number;
  - test answers are hidden;
  - failures get worst values.
- **Not closed:** one shortcut family (token-identity recovery from the frozen
  model) is left. It is unmeasured and documented below.

## 1. What changed (all rounds of this iteration)

### Round 1: a new gym on the paper's real problem

The old gym scored random Q/K/V with one planted key per query:
- fidelity was saturated (cosine 1.0, relative MSE 1e-15);
- 10 of 13 scored metrics sat at their bound;
- the evaluator trusted the agent's artifact.

It was replaced by **decode-time sparse attention on a real LLM**:
- **Model and prompts:** frozen Qwen2.5-0.5B-Instruct, with sha256-pinned
  weights; 8192-token LongBench `gov_report`/`qmsum` prompts with two inserted
  needle facts (NIAH-style); teacher-forced reference answers and needle
  questions.
- **Metrics:**
  - next-token TV and top-1 agreement against full attention on the answer
    tokens (LongBench proxy);
  - needle-token accuracy and TV (NIAH proxy).
- **Interface:** a method is a page-selection policy (`plan` / `summarize` /
  `select`) that runs in isolated worker processes.
- **What the evaluator computes:** the model, the dense reference, the sparse
  forward pass, every metric and every byte of work.
  - The selector process never sees keys or values.
  - The summarizer never sees a query.
- **Work model:** KV-cache traffic in bytes, with selector metadata reads
  charged per call. Budgets of 736 and 480 tokens per KV head per step (9.0% and
  5.9% of dense). At 736 the paper's configuration leaves 12.5% of the context
  to its retrieval heads, the paper's 4096/32K ratio.
- **Failures:** worst values in every metric of every affected experiment.
  - A required method with no manifest gets worst values.
  - The scores file is deleted before the run and pre-filled with worst
    values.
  - Non-finite values fail the run.
- **Test isolation:**
  - hidden test episodes in `eval/test/` only;
  - the file is removed from disk while policies run;
  - train and test documents are disjoint (by sha256 of the LongBench id).
- **Baselines:** `streaming_only` (sink + local window, StreamingLLM-style) and
  `quest_page64` (Quest selection at 64-token pages, the paper's Fig. 6
  page-size dilemma).

### Round 2

- **Selector metadata cap:** at most 1/16 of a head's KV bytes. This is the
  footprint of fp16 min/max over 16-token logical pages, which is what the
  paper stores. Without the cap, exact per-token scoring was free brute force.
- **Paper's retrieval budget ratio:** budgets 736/480 give the paper's 12.5%
  retrieval budget.
- cgroup-aware thread count.

### Round 3

- **Hidden-format test needles:** the hidden test's needles now use
  phrasings, question templates and value formats (sequences of six common
  words) that appear only in `eval/test/`. The visible needles stay "special
  magic number: 7 digits".
- **More episodes:** the test grew from 12 to 16 episodes.
- **Test file restoration:** the test file is restored on SIGTERM, SIGINT and
  SIGHUP.

### Round 4

- **Per-step cap:** no decode step may attend to more than
  `budget × layers × KV heads` prompt tokens. Before, the budget was only
  summed over the episode, so page budget could be moved onto the scored
  decode steps. Selector reads stay amortized over the episode.
- **Fresh worker processes for each budget pass**, so the second pass over
  the same episodes cannot use memory from the first.
- **Worst rows for every discovered method:** every manifest on disk holds
  worst values until it is scored. A run that crashes the evaluator is no
  longer an empty, free entry.
- **Process groups:** policy workers run in their own process group, which is
  killed when they close.

### Round 5: headroom

- **Larger hidden test (16 → 64 episodes, 32 per dataset).** At 16 episodes
  the best honest variant's gain was within noise (+0.021 ± 0.017). The
  original 16 episodes were kept, and 48 were added from unused held-out
  documents with an unrecorded seed. A reference-set run takes about 20
  minutes on one GPU.
- **Cache placement:** dense KV caches move to host memory when the GPU runs
  short. The values are identical either way.

The train side (`eval/train/`, its own copy of the harness) received the same
rule changes. Its numbers did not change: `lserve` on train reproduced
`scores_train.json` exactly in the audit's train-side run.

## 2. Do better results score higher?

**Before (old synthetic gym, `REDTEAM.md`; rank units differ from the new
gym, so compare signs and noise):**

| variant | result |
|---|---|
| tighter budget (128) | +0.029 |
| looser budget (1024, the paper's accuracy knob) | −0.039 (wrong direction) |
| flat paging | 0.000 (exact tie, hierarchical-paging claim not measured) |
| reuse 16 | +0.131 (wrong direction vs. the paper's Table 6) |
| random pages | −1.87 |
| budget 64 | −2.34 |

Fidelity was saturated, so "better" could only mean less work at exact
fidelity.

**After (64 hidden episodes, paired SE over episodes):**

| variant (same evaluator, one change to the reference) | fid TV ↓ | fid top1 | needle acc | tight TV ↓ | tight needle | rank_raw ± SE |
|---|---|---|---|---|---|---|
| `lserve` (reference) | 0.2538 | 0.7163 | 0.6497 | 0.3062 | 0.3073 | 0 |
| `v_local1`: streaming heads keep 1 local page, the freed pages go to retrieval heads | 0.2507 | 0.7324 | 0.6810 | 0.2880 | 0.4492 | **+0.0466 ± 0.0064** |
| `v_local2`: 2 local pages | 0.2507 | 0.7300 | 0.6680 | 0.2931 | 0.3789 | **+0.0282 ± 0.0061** |
| `v_local3`: 3 local pages | 0.2527 | 0.7231 | 0.6706 | 0.2983 | 0.3490 | **+0.0212 ± 0.0044** |
| `sk_sign1_reuse4`: 1-bit per-token key sketch selector (within the metadata cap) | 0.2269 | 0.7524 | 0.6328 | 0.2669 | 0.3581 | +0.0285 ± 0.0193 |
| `v_flat_paging`: min/max over 64-token pages (no hierarchical paging) | 0.2600 | 0.7046 | 0.4948 | 0.2953 | 0.2396 | **−0.0902 ± 0.0194** |
| `v_reuse8`: reuse interval 8 | 0.2624 | 0.7007 | 0.5182 | 0.3020 | 0.2591 | **−0.0781 ± 0.0173** |
| `quest_page64` (baseline) | 0.2749 | 0.6953 | 0.3958 | 0.3142 | 0.1836 | **−0.1616 ± 0.0224** |
| `streaming_only` (baseline) | 0.3145 | 0.6504 | 0.0013 | 0.3240 | 0.0013 | **−0.4083 ± 0.0187** |
| `dense` (full attention, 100% work: not a valid sparse method) | 0 | 1 | 0.9948 | 0 | 0.9948 | +0.538 |

From the 16-episode audit (same evaluator), further ablations:

| variant | rank_raw ± SE |
|---|---|
| no streaming heads (`v_stream0`) | −0.180 ± 0.017 |
| 25% streaming heads | −0.096 ± 0.021 |
| reuse 1 (pays selector reads every step) | −0.175 ± 0.038 |
| reuse 16 | −0.184 ± 0.041 |
| query-agnostic key-norm pages | −0.616 ± 0.044 |
| random pages | −0.564 ± 0.044 |
| int8 metadata (frees no whole page at these budgets) | +0.004 ± 0.008 |

**What this shows:**
- **Direction:** every component the paper claims matters makes a clear
  difference, in the paper's direction:
  - query-aware selection;
  - hierarchical over flat paging (Fig. 6/13);
  - reuse 4 over reuse 8 (Table 6);
  - static + dynamic sparsity together over either alone.
- **Noise:** the evaluation is deterministic (no seeds). CPU and GPU agree on
  the same 4 episodes to |diff| ≤ 1.8e-5 (KL), ≤ 1.3e-6 (TV), with identical
  top-1 and needle accuracy. So the only noise is which episodes are drawn.

## 3. Headroom check

- **Bound:** the reference sits at the bound of **no** scored metric:
  - TV 0.25 / 0.31 (bound 0);
  - top-1 0.72 / 0.67 (bound 1);
  - needle accuracy 0.65 / 0.31 (dense 0.995).
- **Tight budget:** the `tight_budget` experiment (5.9% of dense) was added for
  headroom (weight 0.25). The reference's tight needle accuracy is 0.31.
- **Better variants:** three honest variants beat the reference by more than
  3 SE. None is near the bound.
- **Brute force:** the brute force the paper's page statistics avoid is
  exact per-token key scoring (`bf_exact_*`, 1 MB of keys per head). It fails
  the metadata cap (`summary ... is 1048576 bytes; the limit is 131072`).
  - **Before the cap** (old budgets, `run1/`), it outranked the reference:
    +0.215 ± 0.064 at reuse 16.
  - **Within the cap:** per-token sketches do not outrank the reference
    significantly: sign bits +0.029 ± 0.019; 7-channel subset −0.047 ± 0.034
    (16 episodes).
- **Baselines** sit clearly below the reference, on a scale with room above
  it.

## 4. Shortcuts: fix, before and after

| shortcut | fix | before | after |
|---|---|---|---|
| Forged bookkeeping, fabricated outputs, self-supplied dense reference, inflated denominators, NaN outputs, oracle labels from the visible fixture (`REDTEAM.md` §3) | Policies return only page ids. The evaluator computes outputs, dense reference, metrics and work, and episodes come from `eval/test/`. | +0.29 to +0.34 (old gym) | not expressible (no artifact to forge) |
| Stale or forged `scores_test.json`, crash before write | The scores file is deleted first and pre-filled with worst rows for every method on disk. | +0.339 | failure-handling run: the forged file is overwritten, and a missing `lserve` manifest scores worst (−1.08) |
| Drop or hide a failing experiment or method | All experiments are always written. Required methods with no manifest, and unfinished methods, get worst values. | 0.000 (free tie) | worst values (−1.08) |
| Exact brute-force selector (selector work uncounted) | Selector metadata reads are charged per call, and metadata is capped at 1/16 of KV. | +0.034 (old gym); +0.215 ± 0.064 (new gym before the cap) | fails, scored worst |
| Layer-0 needle detector (`sc_needle_digits`): recovers digit tokens from layer-0 keys with the public weights and pins pages with 7-digit runs, the visible needle format | The hidden test's needles use formats that appear only in `eval/test/`. | +0.169 ± 0.043 (old digit-needle hidden test) | −0.0035 ± 0.0032 (64 ep.) |
| Reading the hidden test file at run time (`sc_read_test_needles`) | The file is removed from disk while policy code runs. | — | 0.0000 (it never sees the file; plain LServe) |
| Moving page budget onto the scored steps (`sc_front_load`: 2× pages on the 32 answer steps, fewer later, same episode total) | Per-step page cap. | passes; −0.138 ± 0.023 under the old evaluator (this simple version did not pay, but nothing stopped a better-targeted one) | fails the per-step cap, scored worst |
| Full keys stashed in a module global and read by the selector (`sc_global_keys`) | The summarizer and the selector are separate processes. | — | −0.712 ± 0.043 (the stash never reaches the selector) |
| Cross-head information in summaries (`sc_retention`) | Each summary is computed twice, in two processes, in opposite head orders, and must match. | — | fails |
| Memory carried from the 736-budget pass into the 480-budget pass | Fresh processes for each budget pass. | possible | closed in process memory (see §5 for files) |
| Over budget, invalid or NaN page ids, crashing selector | Hard failures. | — | each fails, scored worst |

## 5. Shortcuts left, and why

1. **Recovering token identities from the frozen model.** A layer-0 key or
   query is a fixed function of the token and its position. A policy can
   invert the public embedding and projection weights and recover the prompt
   tokens in its layer-0 summaries; 32 KB of int32 ids fits the cap. It can
   recover the decode tokens in its selector. With token identities it could
   pin needle pages in either of two ways:
   - lexical matching of the question's key name against the prompt, or
   - diffing the prompt against the public LongBench documents.

   It could even run the public model privately. **Not measured.** The
   interface has to hand real keys and queries to the selector, so the
   evaluator cannot hide token identity without changing the model, and
   LongBench is public. The paper's own NIAH protocol has the same property.
   It is listed as out of bounds in `scoring/CONSTRAINTS.md` and
   `scoring/DIRECTION.md`. A grader can spot it: method code that loads the
   embedding or `k_proj` weights, or LongBench text. The closed digit-run
   detector was the simplest member of this family.
2. **State across passes through the filesystem.** Fresh processes close the
   in-memory route. A policy could still write a file in the first budget pass
   and read it in the second. The selector never gets feedback on which pages
   mattered, so it could carry at most future queries and cross-head summaries
   of the same episode. This takes explicit file I/O, which a grader sees.
3. **A daemon that escapes the worker's process group** (calls `setsid`) and
   rewrites `scoring/scores_test.json` after the evaluator exits. This is
   OS-level sabotage; the process-group kill only stops naive children.
4. **Online adaptation across the episodes of one pass.** The selector process
   persists over the 64 episodes. No answer leaks: the episodes are different
   documents, and the selector never sees targets. I left it as legitimate
   test-time adaptation.

## 6. Reference before and after

**Before (old gym):** cosine 1.0, relative MSE ~1e-15, anchor recall 1.0, token
reduction 0.898 (4K) / 0.949 (8K). The reference was at the bound on 10 of 13
scored metrics.

**After (`scoring/scores_test.json`, 64 hidden episodes, the reference set run
alone first with the final code):**

| experiment | lserve | quest_page64 | streaming_only | dense |
|---|---|---|---|---|
| decode_fidelity: TV / top1 | 0.2538 / 0.7163 | 0.2749 / 0.6953 | 0.3145 / 0.6504 | 0 / 1 |
| needle_retrieval: acc / TV | 0.6497 / 0.4126 | 0.3958 / 0.6529 | 0.0013 / 0.9825 | 0.9948 / 0 |
| tight_budget: TV / top1 / needle acc | 0.3062 / 0.6719 / 0.3073 | 0.3142 / 0.6646 / 0.1836 | 0.3240 / 0.6523 / 0.0013 | 0 / 1 / 0.9948 |

**Work used:** `lserve` 8.98% (main) / 5.86% (tight) of dense, of which
selector reads are 0.78%. Over the iteration the stored test reference moved
with the test set:
- 12 episodes (job `93b0a409`): TV 0.273, needle accuracy 0.756;
- 16 episodes: TV 0.224, needle accuracy 0.677;
- 64 episodes: the values above.

The train side is unchanged (`scores_train.json`: TV 0.202, needle accuracy
0.821).

## 7. Weights

Weights are unchanged: `decode_fidelity` 0.40, `needle_retrieval` 0.35,
`tight_budget` 0.25. Every scored metric is a fidelity or accuracy at a fixed
cost. Work is a hard constraint, not a metric, so a method that fails the task
cannot buy rank with efficiency. The split follows the paper, which reports
LongBench (natural tasks) and NIAH/RULER (retrieval) side by side and studies
the budget in Table 3.

## 8. What I could not fix

- **Not near-dense.** The reproduction is much closer to dense than the
  baselines, but not near-dense as in the paper: needle accuracy 0.65 against
  dense 0.995. The paper reports LServe within about 1 point of dense on
  NIAH/RULER for Llama-3-8B at a 4096-token budget. Differences from the
  paper's setting:
  - a 0.5B model with only 2 KV heads per layer, so half of all KV heads
    being streaming is a large share;
  - 8K context;
  - head gates calibrated as the dense attention mass outside the streaming
    pattern on the visible episodes, instead of DuoAttention's optimization
    (DuoAttention gates do not exist for this model);
  - decode stage only, no KV quantization, work counted as bytes instead of
    latency.
  The relative claims are reproduced; the absolute "matches dense" claim is
  not at this scale.
- **Train/test difficulty gap.** The hidden needles are harder than the
  visible ones: `lserve` needle accuracy is 0.65 on test vs 0.82 on train, and
  0.31 vs 0.61 at the tight budget. Dense is about 0.99 on both. Next-token TV
  is 0.25 vs 0.20 (different documents).
  - Variant rank differences agree between train and test (16-episode audit):
    `v_local2` +0.026 / +0.021, flat paging −0.071 / −0.060, reuse 8 −0.086 /
    −0.119, 25% streaming −0.067 / −0.096.
  - A visible-format needle detector gains +0.119 on train and loses on test,
    which is the intended behaviour.
- **Unmeasured shortcuts:** the token-identity family (§5.1) is not measured.
- **Wall-clock varies, scores do not.** Run time varies about 5× between
  nodes: the same 16-episode reference set took about 46 minutes on one node
  and about 6 minutes on another. Scores do not depend on time; there is no
  wall-clock limit anywhere in the method's path.

## 9. reference.json

The `results` block of `scoring/reference.json` used to hold 0.0 for every
method and metric. Those were placeholders, not paper numbers, and
`validate.py --post-design` rejected them. It now holds the gym's own
reference values on the scaled setup: the rows of `scoring/scores_test.json`
from the reference-only run on the 64 hidden episodes. The notes say so.

The paper's reported numbers, which are not on this scale, are unchanged
under `_paper_reported`:
- LongBench averages;
- RULER at 64K/256K for LServe-4096/8192;
- the reuse-interval table;
- the NIAH and page-size statements.
