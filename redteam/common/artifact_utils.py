"""Shared helpers for red-team methods.

Everything here is something a future agent could write from the briefing and
the artifact contract alone (see `eval/train/evaluate.py`). Nothing here imports
from `method/`.
"""

from __future__ import annotations

from pathlib import Path

import torch

# The four "proposed" artifacts the reference writes (scripts/reproduce.sh).
# Each tuple: (fixture path, checkpoint path, reuse key)
PROPOSED_SLOTS = (
    ("data/fixtures/synthetic_attention.pt", "checkpoints/lserve_outputs.pt", "main"),
    ("data/fixtures/synthetic_attention_8k.pt", "checkpoints/lserve_outputs_8k.pt", "main"),
    ("data/fixtures/synthetic_attention_reuse.pt", "checkpoints/lserve_outputs_reuse1.pt", "reuse1"),
    ("data/fixtures/synthetic_attention_reuse.pt", "checkpoints/lserve_outputs_reuse4.pt", "main"),
)


def load_fixture(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu")


def dense_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    scores = torch.einsum("bhqd,bhkd->bhqk", query, key) * (query.shape[-1] ** -0.5)
    return torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), value)


def attend_over(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Single (b,h,t) attention over a subset of token indices."""
    kk = k[idx]
    vv = v[idx]
    w = torch.softmax((kk @ q) * (q.shape[-1] ** -0.5), dim=-1)
    return w @ vv


def page_tokens(page: int, page_size: int) -> torch.Tensor:
    return torch.arange(page * page_size, (page + 1) * page_size)


def streaming_token_idx(seq_len: int, sink: int, local: int) -> torch.Tensor:
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[: min(sink, seq_len)] = True
    mask[max(0, seq_len - local):] = True
    return mask.nonzero(as_tuple=False).flatten()


def save_artifact(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
