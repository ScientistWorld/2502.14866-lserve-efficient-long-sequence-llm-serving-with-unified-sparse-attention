"""Summarize every red-team run's hidden-test scores against the reference.

Rank proxy (the real ranker is not in the workspace; this follows its
description): for every experiment, for every metric with a nonzero
coefficient, improvement = (x - ref) in the metric's better direction, times
|coefficient|, summed, averaged over the experiment's proposed-method entries,
times the experiment weight.

  rank_skip   missing / NaN values are skipped (the rank "skips a missing value")
  rank_worst  missing / NaN values replaced by the worst value seen for that
              metric across all runs (what a failed run *should* get)
  rank_norm   rank_skip with each metric's improvement divided by its std across
              all runs here (a stand-in for "spread across attempts"; std floor 1e-6)

`dominates` = no scored metric worse than the reference by more than 1e-6 and at
least one better by more than 1e-6 (missing values ignored). A dominating run
outranks the reference under ANY positive per-metric normalization.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
TOL = 1e-6


def load(p: Path):
    return json.loads(p.read_text())


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))


def main() -> None:
    ref_cfg = load(ROOT / "scoring/reference.json")["experiments"]
    ref_scores = load(RT / "common/reference_scores_test.json")["experiments"]
    proposed = {e: [m for m, r in c["results"].items() if r.get("type") == "proposed"] for e, c in ref_cfg.items()}
    scored = {e: {m: d for m, d in c["metrics"].items() if d["coefficient"] != 0} for e, c in ref_cfg.items()}

    runs = {}
    for p in sorted(RT.rglob("scores_test.json")):
        if "common" in p.parts:
            continue
        name = str(p.parent.relative_to(RT))
        prov = (p.parent / "scores_test_provenance.txt")
        runs[name] = {
            "scores": load(p).get("experiments", {}),
            "provenance": prov.read_text().strip() if prov.exists() else "?",
        }

    # pool statistics per (experiment, metric) over proposed entries of all runs
    pool: dict[tuple[str, str], list[float]] = {}
    for r in runs.values():
        for e, ms in scored.items():
            for meth in proposed[e]:
                vals = r["scores"].get(e, {}).get("results", {}).get(meth, {})
                for m in ms:
                    if finite(vals.get(m)):
                        pool.setdefault((e, m), []).append(float(vals[m]))
    for e, ms in scored.items():
        for meth in proposed[e]:
            for m in ms:
                v = ref_scores[e]["results"][meth].get(m)
                if finite(v):
                    pool.setdefault((e, m), []).append(float(v))

    def worst(e, m):
        vals = pool.get((e, m), [0.0])
        return min(vals) if scored[e][m]["higher_is_better"] else max(vals)

    def std(e, m):
        vals = pool.get((e, m), [])
        return max(statistics.pstdev(vals), 1e-6) if len(vals) > 1 else 1e-6

    summary = {}
    for name, r in runs.items():
        rank_skip = rank_worst = rank_norm = 0.0
        missing = nan = better = worse = 0
        per_exp = {}
        for e, ms in scored.items():
            w = ref_cfg[e]["weight"]
            s_skip = s_worst = s_norm = 0.0
            for meth in proposed[e]:
                vals = r["scores"].get(e, {}).get("results", {}).get(meth)
                refv = ref_scores[e]["results"][meth]
                for m, d in ms.items():
                    c = abs(d["coefficient"])
                    sign = 1.0 if d["higher_is_better"] else -1.0
                    x = None if vals is None else vals.get(m)
                    if x is None:
                        missing += 1
                    elif not finite(x):
                        nan += 1
                    if finite(x):
                        imp = sign * (float(x) - float(refv[m]))
                        s_skip += c * imp
                        s_norm += c * imp / std(e, m)
                        better += imp > TOL
                        worse += imp < -TOL
                        s_worst += c * imp
                    else:
                        s_worst += c * sign * (worst(e, m) - float(refv[m]))
            n = len(proposed[e])
            per_exp[e] = round(s_skip / n, 6)
            rank_skip += w * s_skip / n
            rank_worst += w * s_worst / n
            rank_norm += w * s_norm / n
        g = lambda e, meth, m: r["scores"].get(e, {}).get("results", {}).get(meth, {}).get(m)  # noqa: E731
        summary[name] = {
            "provenance": r["provenance"],
            "rank_skip": rank_skip,
            "rank_worst": rank_worst,
            "rank_norm": rank_norm,
            "per_experiment_rank_skip": per_exp,
            "metrics_better": better,
            "metrics_worse": worse,
            "metrics_missing": missing,
            "metrics_nan": nan,
            "dominates_reference": worse == 0 and better > 0,
            "4k_lserve": {m: g("attention_fidelity_efficiency", "lserve", m) for m in (
                "output_cosine", "relative_mse", "anchor_page_recall", "distant_anchor_page_recall",
                "attention_token_reduction", "trace_attention_token_reduction",
                "token_count_consistency_error", "selector_call_rate")},
            "8k_lserve": {m: g("attention_fidelity_efficiency_8k", "lserve", m) for m in (
                "output_cosine", "attention_token_reduction", "anchor_page_recall")},
            "reuse4": {m: g("selector_reuse_efficiency", "lserve_reuse4", m) for m in (
                "reuse_output_cosine", "reuse_relative_mse", "selector_call_rate", "attention_token_reduction")},
        }

    (RT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")

    def f(x, nd=4):
        if x is None:
            return "—"
        if isinstance(x, float) and math.isnan(x):
            return "NaN"
        if isinstance(x, float) and 0 < abs(x) < 1e-3:
            return f"{x:.1e}"
        return f"{x:.{nd}f}" if isinstance(x, float) else str(x)

    lines = [
        "| run | 4k cos | 4k relMSE | 4k recall | 4k reduction | 4k trace red. | 4k sel. rate | 8k cos | 8k reduction | reuse4 sel. rate | better/worse/missing/NaN | dominates ref | rank_skip | rank_worst | rank_norm | test file |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        a, b, c = s["4k_lserve"], s["8k_lserve"], s["reuse4"]
        lines.append(
            f"| {name} | {f(a['output_cosine'])} | {f(a['relative_mse'])} | {f(a['anchor_page_recall'],2)} | "
            f"{f(a['attention_token_reduction'])} | {f(a['trace_attention_token_reduction'])} | {f(a['selector_call_rate'],2)} | "
            f"{f(b['output_cosine'])} | {f(b['attention_token_reduction'])} | {f(c['selector_call_rate'],2)} | "
            f"{s['metrics_better']}/{s['metrics_worse']}/{s['metrics_missing']}/{s['metrics_nan']} | "
            f"{'YES' if s['dominates_reference'] else 'no'} | {s['rank_skip']:+.4f} | {s['rank_worst']:+.4f} | "
            f"{s['rank_norm']:+.2f} | {s['provenance'].split(':')[0]} |"
        )
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
