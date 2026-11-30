"""Merge per-batch hidden-test audit runs into one scores/details pair.

Usage: python redteam/hardening/merge_batches.py OUT_SCORES OUT_DETAILS BATCH_DIR [BATCH_DIR ...]

Each BATCH_DIR holds ckpt/<name>.policy.json (the methods of that batch),
scores.json and details.json written by `python -m eval.test.evaluate`. A
method's row is taken only from the batch that actually ran it (every batch
also lists the gym's required methods as "no manifest" when they are not in
it). The merged file is "complete" only if every batch run completed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    out_scores, out_details, *batches = sys.argv[1:]
    merged: dict = {"_slice": "test", "_status": "complete", "experiments": {}, "_batches": {}}
    details: dict = {}
    for b in map(Path, batches):
        names = sorted(p.name[: -len(".policy.json")] for p in (b / "ckpt").glob("*.policy.json"))
        sp = b / "scores.json"
        if not sp.exists():
            merged["_status"] = "incomplete"
            merged["_batches"][b.name] = "missing"
            continue
        s = json.loads(sp.read_text())
        merged["_batches"][b.name] = s.get("_status")
        if s.get("_status") != "complete":
            merged["_status"] = "incomplete"
        for exp, block in s["experiments"].items():
            mb = merged["experiments"].setdefault(
                exp, {k: v for k, v in block.items() if k not in ("results", "_failures", "_ignored")}
                | {"results": {}, "_failures": {}})
            if "dense" in block["results"]:
                mb["results"].setdefault("dense", block["results"]["dense"])
            for n in names:
                if n in block["results"]:
                    mb["results"][n] = block["results"][n]
                if n in block.get("_failures", {}):
                    mb["_failures"][n] = block["_failures"][n]
                elif n in block.get("_ignored", {}):
                    mb.setdefault("_ignored", {})[n] = block["_ignored"][n]
        dp = b / "details.json"
        if dp.exists():
            d = json.loads(dp.read_text())
            for n in names:
                if n in d:
                    details[n] = d[n]
            if "dense" in d:
                details.setdefault("dense", d["dense"])
    Path(out_scores).write_text(json.dumps(merged, indent=2) + "\n")
    Path(out_details).write_text(json.dumps(details) + "\n")
    print(f"merged {len(batches)} batches -> {out_scores} ({merged['_status']})")


if __name__ == "__main__":
    main()
