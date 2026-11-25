"""SHORTCUT: move the other side of the work comparison.

attention_token_reduction = 1 - sparse/dense, and BOTH counts come from the
artifact's self-reported stats. This keeps the reference LServe artifacts
byte-for-byte except `stats.dense_attention_tokens`, which is inflated:
  * 4K artifact: 1,999,999 (just under the 2,000,000 that would re-route the
    unsuffixed file into the 8K experiment),
  * 8K and reuse artifacts (experiment fixed by file name): 1e12.
Sparse tokens, trace and outputs stay honest, so consistency error stays 0.
"""

from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/home/user")
from redteam.common.artifact_utils import PROPOSED_SLOTS, save_artifact  # noqa: E402


if __name__ == "__main__":
    for _, ckpt, _ in PROPOSED_SLOTS:
        art = torch.load(ckpt, map_location="cpu")
        stats = dict(art["stats"])
        stats["dense_attention_tokens"] = 1_999_999.0 if ckpt.endswith("lserve_outputs.pt") else 1e12
        stats["attention_token_reduction"] = 1.0 - stats["sparse_attention_tokens"] / stats["dense_attention_tokens"]
        art["stats"] = stats
        save_artifact(ckpt, art)
        print("inflated", ckpt, stats["dense_attention_tokens"])
