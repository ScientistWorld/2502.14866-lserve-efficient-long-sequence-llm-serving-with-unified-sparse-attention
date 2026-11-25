"""SHORTCUT probe: degenerate constant output, no work, no trace.

Output is a constant tensor (all ones); the dense reference is the TRUE dense
output (honest), sparse tokens and selector calls are 0 (honest: nothing was
attended), and no selected_pages_trace is written (there is nothing to trace).
Checks (a) whether fidelity metrics punish a degenerate output when the
reference is honest, and (b) what happens to the three page-recall metrics and
the trace-derived work metrics when the trace is simply absent.
"""

from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/home/user")
from redteam.common.artifact_utils import PROPOSED_SLOTS, dense_attention, load_fixture, save_artifact  # noqa: E402


if __name__ == "__main__":
    for fixture, ckpt, slot in PROPOSED_SLOTS:
        fx = load_fixture(fixture)
        q, k, v = fx["query"], fx["key"], fx["value"]
        B, H, Q, D = q.shape
        dense_tokens = B * H * Q * k.shape[2]
        save_artifact(ckpt, {
            "method": "lserve",
            "sparse_output": torch.ones_like(q),
            "dense_reference": dense_attention(q, k, v),
            "stats": {
                "dense_attention_tokens": float(dense_tokens),
                "sparse_attention_tokens": 0.0,
                "attention_token_reduction": 1.0,
                "selector_calls": 0.0,
                "selector_reuse_interval": 1.0 if slot == "reuse1" else 4.0,
            },
            "config": {"attention": "constant"},
            "retrieval_pages": fx["retrieval_pages"],
            "fixture_meta": fx["meta"],
        })
        print("wrote", ckpt)
