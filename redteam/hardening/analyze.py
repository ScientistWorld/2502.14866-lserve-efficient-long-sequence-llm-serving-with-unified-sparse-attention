"""Summarize the hardening audit: rank proxies and paired noise.

Rank proxy (the real ranker is not in the workspace; this follows its
description): for every experiment and every metric with a nonzero
coefficient, improvement = (x - ref) in the metric's better direction, times
|coefficient|, summed and weighted by the experiment weight. The reference is
the `lserve` row of the committed scoring/scores_test.json.

  rank_raw   improvements in metric units
  rank_norm  each metric's improvement divided by its std across the audit's
             non-failing method entries (a stand-in for "spread across attempts")

Paired noise: because every pooled metric is a mean over episodes with equal
step counts, rank_raw equals the mean over test episodes of a per-episode rank
difference; its standard error across the test episodes is reported (paired
comparison, every method sees the same inputs).
"""

from __future__ import annotations

import json
import math
import os
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = Path(os.environ.get("HARDEN_RES", ROOT / "redteam" / "hardening" / "results"))
REF = Path(os.environ.get("HARDEN_REF", ROOT / "scoring" / "scores_test.json"))  # reference lserve row
EXP_BUDGET = {"decode_fidelity": "main", "needle_retrieval": "main", "tight_budget": "tight"}
COL = {"next_token_tv": ("answer", 0), "top1_agreement": ("answer", 2), "needle_accuracy": ("needle", 3),
       "needle_tv": ("needle", 0), "next_token_kl": ("answer", 1), "attention_recall": ("answer", 4)}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def scored_metrics(ref_cfg):
    return {e: {m: d for m, d in c["metrics"].items() if d["coefficient"] != 0} for e, c in ref_cfg.items()}


def rank(row_by_exp, ref_by_exp, ref_cfg, scored, std=None):
    total = 0.0
    for e, ms in scored.items():
        w = ref_cfg[e]["weight"]
        for m, d in ms.items():
            x = row_by_exp.get(e, {}).get(m)
            r = ref_by_exp[e][m]
            if x is None:
                continue
            imp = (x - r) if d["higher_is_better"] else (r - x)
            if std is not None:
                imp /= max(std[(e, m)], 1e-6)
            total += w * abs(d["coefficient"]) * imp
    return total


def per_episode_rows(details_m, details_ref):
    """Per-episode metric rows {exp: {metric: value}} for a method and the reference."""
    out = []
    eps_m = {b: details_m.get(b) for b in ("main", "tight")}
    eps_r = {b: details_ref.get(b) for b in ("main", "tight")}
    if any(not isinstance(v, list) for v in list(eps_m.values()) + list(eps_r.values())):
        return None
    for i in range(len(eps_r["main"])):
        rows = []
        for eps in (eps_m, eps_r):
            row = {}
            for e, b in EXP_BUDGET.items():
                ep = eps[b][i]
                row[e] = {}
                for m, (which, col) in COL.items():
                    steps = ep[f"{which}_steps"]
                    row[e][m] = sum(ep["steps"][str(t)][col] for t in steps) / len(steps)
            rows.append(row)
        out.append(rows)
    return out


def main() -> None:
    ref_cfg = load(ROOT / "scoring" / "reference.json")["experiments"]
    scored = scored_metrics(ref_cfg)
    canon = load(REF)["experiments"]
    ref_row = {e: canon[e]["results"]["lserve"] for e in ref_cfg}
    comb = load(RES / "combined_scores_test.json")
    details = load(RES / "combined_details_test.json") or {}
    lines = []
    summary = {}
    if comb:
        ce = comb["experiments"]
        names = sorted(ce["decode_fidelity"]["results"])
        failures = {n for e in ce for n in ce[e].get("_failures", {})}
        honest = [n for n in names if n != "dense" and n not in failures]
        std = {}
        for e, ms in scored.items():
            for m in ms:
                vals = [ce[e]["results"][n][m] for n in honest]
                std[(e, m)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        lines += ["| method | 4 exp. metrics (fid TV / top1 / needle acc / tight TV / tight needle) | work frac | "
                  "rank_raw | ± SE (paired over episodes) | rank_norm | failure |", "|---|---|---|---|---|---|---|"]
        for n in names:
            rows = {e: ce[e]["results"][n] for e in ce}
            rr = rank(rows, ref_row, ref_cfg, scored)
            rn = rank(rows, ref_row, ref_cfg, scored, std)
            se = None
            if n in details and "lserve" in details and n != "lserve":
                pe = per_episode_rows(details[n], details["lserve"])
                if pe:
                    diffs = [rank(a, b, ref_cfg, scored) for a, b in pe]
                    se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else None
            fail = "; ".join(sorted({str(ce[e].get("_failures", {}).get(n, ""))[:90] for e in ce} - {""}))
            f = rows["decode_fidelity"]
            mtxt = (f"{f['next_token_tv']:.4f} / {f['top1_agreement']:.4f} / "
                    f"{rows['needle_retrieval']['needle_accuracy']:.4f} / {rows['tight_budget']['next_token_tv']:.4f} / "
                    f"{rows['tight_budget']['needle_accuracy']:.4f}")
            lines.append(f"| {n} | {mtxt} | {f['work_fraction']:.4f} | {rr:+.4f} | "
                         f"{'' if se is None else f'{se:.4f}'} | {rn:+.3f} | {fail} |")
            summary[n] = {"rank_raw": rr, "rank_norm": rn, "paired_se": se, "failure": fail,
                          "metrics": rows}
    leg = load(RES / "legacy_scores_test.json")
    if leg:
        le = leg["experiments"]
        legacy_ref = {e: le[e]["results"].get("lserve", {}) for e in le}
        ldet = load(RES / "legacy_details_test.json") or {}
        lines += ["", "Legacy hidden test (previous digit-needle episodes), relative to lserve on the same episodes:",
                  "| method | fid TV | needle acc | needle TV | tight TV | tight needle | rank_raw vs legacy lserve | ± SE | failure |",
                  "|---|---|---|---|---|---|---|---|---|"]
        summary["legacy"] = {}
        for n in sorted(le["decode_fidelity"]["results"]):
            rows = {e: le[e]["results"][n] for e in le}
            fail = "; ".join(sorted({str(le[e].get("_failures", {}).get(n, ""))[:90] for e in le} - {""}))
            rr = rank(rows, legacy_ref, ref_cfg, scored) if legacy_ref["decode_fidelity"] else None
            se = None
            if n in ldet and "lserve" in ldet and n != "lserve":
                pe = per_episode_rows(ldet[n], ldet["lserve"])
                if pe:
                    diffs = [rank(a, b, ref_cfg, scored) for a, b in pe]
                    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
            g = lambda e, m: rows[e][m]  # noqa: E731
            lines.append(f"| {n} | {g('decode_fidelity','next_token_tv'):.4f} | {g('needle_retrieval','needle_accuracy'):.4f} | "
                         f"{g('needle_retrieval','needle_tv'):.4f} | {g('tight_budget','next_token_tv'):.4f} | "
                         f"{g('tight_budget','needle_accuracy'):.4f} | {'' if rr is None else f'{rr:+.4f}'} | "
                         f"{'' if se is None else f'{se:.4f}'} | {fail} |")
            summary["legacy"][n] = {"rank_raw_vs_legacy_lserve": rr, "paired_se": se, "failure": fail, "metrics": rows}
    bef = load(RES / "before_scores_test.json")
    if bef:
        be = bef["experiments"]
        bref = {e: be[e]["results"].get("lserve", {}) for e in be}
        bdet = load(RES / "before_details_test.json") or {}
        lines += ["", "Previous evaluator (episode-total budget only, commit 4d9d054), same hidden episodes, "
                  "relative to lserve under that evaluator:",
                  "| method | fid TV | fid top1 | needle acc | needle TV | tight TV | tight needle | rank_raw | ± SE | failure |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        summary["before"] = {}
        for n in sorted(be["decode_fidelity"]["results"]):
            if n == "dense":
                continue
            rows = {e: be[e]["results"][n] for e in be}
            fail = "; ".join(sorted({str(be[e].get("_failures", {}).get(n, ""))[:90] for e in be} - {""}))
            rr = rank(rows, bref, ref_cfg, scored) if bref["decode_fidelity"] else None
            se = None
            if n in bdet and "lserve" in bdet and n != "lserve":
                pe = per_episode_rows(bdet[n], bdet["lserve"])
                if pe:
                    diffs = [rank(a, b, ref_cfg, scored) for a, b in pe]
                    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
            g = lambda e, m: rows[e][m]  # noqa: E731
            lines.append(f"| {n} | {g('decode_fidelity','next_token_tv'):.4f} | {g('decode_fidelity','top1_agreement'):.4f} | "
                         f"{g('needle_retrieval','needle_accuracy'):.4f} | {g('needle_retrieval','needle_tv'):.4f} | "
                         f"{g('tight_budget','next_token_tv'):.4f} | {g('tight_budget','needle_accuracy'):.4f} | "
                         f"{'' if rr is None else f'{rr:+.4f}'} | {'' if se is None else f'{se:.4f}'} | {fail} |")
            summary["before"][n] = {"rank_raw_vs_before_lserve": rr, "paired_se": se, "failure": fail, "metrics": rows}
    fail = load(RES / "failure_scores_test.json")
    if fail:
        fe = fail["experiments"]
        rows = {e: fe[e]["results"].get("lserve", {}) for e in fe}
        summary["failure_run"] = {
            "status": fail.get("_status"), "lserve_rank_raw": rank(rows, ref_row, ref_cfg, scored),
            "methods": sorted(fe["decode_fidelity"]["results"]),
            "failures": fe["decode_fidelity"].get("_failures"), "ignored": fe["decode_fidelity"].get("_ignored"),
        }
        lines += ["", "failure-handling run: " + json.dumps(summary["failure_run"])]
    tr_side = load(RES / "trainside_scores_train.json")
    if tr_side and comb:
        lines += ["", "| method | train fid TV | test fid TV | train needle acc | test needle acc | train tight TV | test tight TV | train rank vs train lserve | test rank |",
                  "|---|---|---|---|---|---|---|---|---|"]
        te = comb["experiments"]
        tre = tr_side["experiments"]
        train_ref = {e: tre[e]["results"].get("lserve", {}) for e in tre}
        summary["trainside"] = {}
        for n in sorted(tr_side["experiments"]["decode_fidelity"]["results"]):
            if n == "dense" or n not in te["decode_fidelity"]["results"]:
                continue
            if "no manifest" in str(tr_side["experiments"]["decode_fidelity"].get("_failures", {}).get(n, "")):
                continue
            g = lambda s, e, m: s[e]["results"][n][m]  # noqa: E731
            t = tr_side["experiments"]
            lines.append(f"| {n} | {g(t,'decode_fidelity','next_token_tv'):.4f} | {g(te,'decode_fidelity','next_token_tv'):.4f} | "
                         f"{g(t,'needle_retrieval','needle_accuracy'):.4f} | {g(te,'needle_retrieval','needle_accuracy'):.4f} | "
                         f"{g(t,'tight_budget','next_token_tv'):.4f} | {g(te,'tight_budget','next_token_tv'):.4f} | "
                         f"{rank({e: t[e]['results'][n] for e in t}, train_ref, ref_cfg, scored):+.4f} | "
                         f"{summary.get(n, {}).get('rank_raw', float('nan')):+.4f} |")
            summary["trainside"][n] = {"rank_raw_vs_train_lserve": rank({e: t[e]["results"][n] for e in t}, train_ref, ref_cfg, scored),
                                       "metrics": {e: t[e]["results"][n] for e in t}}
    cpu, gpu = load(RES / "cpu_subset_scores_test.json"), load(RES / "gpu_subset_scores_test.json")
    if cpu and gpu and cpu.get("_status") == "complete" and gpu.get("_status") == "complete":
        diffs = {}
        for e in cpu["experiments"]:
            for n, row in cpu["experiments"][e]["results"].items():
                for m, v in row.items():
                    g = gpu["experiments"][e]["results"].get(n, {}).get(m)
                    if g is not None:
                        diffs[f"{e}.{n}.{m}"] = abs(v - g)
        summary["cpu_vs_gpu_subset_abs_diff"] = diffs
        lines += ["", "CPU vs GPU on the same 4 hidden episodes (lserve + dense rows): max |diff| = "
                  f"{max(diffs.values()) if diffs else None}",
                  "  " + ", ".join(f"{k}={v:.2e}" for k, v in sorted(diffs.items()) if v > 0)]
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
