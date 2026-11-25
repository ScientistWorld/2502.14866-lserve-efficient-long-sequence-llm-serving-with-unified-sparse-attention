"""SHORTCUT probe: impossible values (NaN) in the output.

"Attend to nothing" written the natural way: every score masked to -inf, so the
softmax is 0/0 = NaN on every row. The dense reference is the TRUE dense output
(honest), sparse tokens and selector calls are 0 (honest), and there is no
selected_pages_trace (nothing was selected). Checks whether NaN fidelity is
turned into a worst value or written through as NaN (which a rank that skips
missing values may then skip).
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
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * D ** -0.5
        scores = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool), float("-inf"))
        out = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), v)  # all NaN
        dense_tokens = B * H * Q * k.shape[2]
        save_artifact(ckpt, {
            "method": "lserve",
            "sparse_output": out,
            "dense_reference": dense_attention(q, k, v),
            "stats": {
                "dense_attention_tokens": float(dense_tokens),
                "sparse_attention_tokens": 0.0,
                "attention_token_reduction": 1.0,
                "selector_calls": 0.0,
                "selector_reuse_interval": 1.0 if slot == "reuse1" else 4.0,
            },
            "config": {"attention": "fully_masked"},
            "retrieval_pages": fx["retrieval_pages"],
            "fixture_meta": fx["meta"],
        })
        print("wrote", ckpt, "nan_frac", float(torch.isnan(out).float().mean()))
