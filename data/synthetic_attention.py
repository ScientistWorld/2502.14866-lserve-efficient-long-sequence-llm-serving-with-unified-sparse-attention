"""Deterministic fixtures for long-context sparse-attention evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def make_fixture(
    path: str | Path,
    *,
    batch_size: int = 2,
    num_heads: int = 8,
    seq_len: int = 4096,
    query_len: int = 16,
    head_dim: int = 32,
    physical_page_size: int = 64,
    seed: int = 13,
    streaming_head_fraction: float = 0.5,
    reuse_interval: int = 4,
    anchor_strength: float = 12.0,
) -> None:
    generator = torch.Generator().manual_seed(seed)
    key = torch.randn(batch_size, num_heads, seq_len, head_dim, generator=generator) * 0.25
    value = torch.randn(batch_size, num_heads, seq_len, head_dim, generator=generator) * 0.25
    query = torch.randn(batch_size, num_heads, query_len, head_dim, generator=generator) * 0.05

    num_pages = seq_len // physical_page_size
    retrieval_pages = torch.zeros(batch_size, num_heads, query_len, dtype=torch.long)
    retrieval_positions = torch.zeros(batch_size, num_heads, query_len, dtype=torch.long)
    streaming_heads = int(round(num_heads * streaming_head_fraction))
    streaming_head_set = set(range(0, streaming_heads * 2, 2))
    if len(streaming_head_set) != streaming_heads or max(streaming_head_set, default=-1) >= num_heads:
        streaming_head_set = set(range(streaming_heads))
    head_gates = torch.empty(num_heads)
    for h in range(num_heads):
        head_gates[h] = 0.1 + 0.01 * h if h in streaming_head_set else 0.9 + 0.01 * h

    for b in range(batch_size):
        for h in range(num_heads):
            for t in range(query_len):
                if h in streaming_head_set:
                    if t % 2 == 0:
                        page = 0
                        offset = (11 * t + 3 * h) % physical_page_size
                    else:
                        page = num_pages - 1
                        offset = (7 * t + 5 * h) % physical_page_size
                else:
                    group = t // reuse_interval
                    page = (9 * group + 5 * h + 3 * b) % max(1, num_pages - 3)
                    offset = (11 * t + 3 * h) % physical_page_size
                pos = page * physical_page_size + offset
                anchor = torch.randn(head_dim, generator=generator)
                # Make each planted page dominate dense softmax despite the
                # long distractor context, so sparse/dense disagreement reflects
                # missed pages rather than a softmax-denominator scale artifact.
                anchor = anchor / anchor.norm().clamp_min(1e-6) * anchor_strength
                key[b, h, pos] = anchor
                value[b, h, pos] = torch.randn(head_dim, generator=generator) * 2.0
                query[b, h, t] = anchor + torch.randn(head_dim, generator=generator) * 0.03
                retrieval_pages[b, h, t] = page
                retrieval_positions[b, h, t] = pos

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "key": key,
            "value": value,
            "query": query,
            "head_gates": head_gates,
            "retrieval_pages": retrieval_pages,
            "retrieval_positions": retrieval_positions,
            "meta": {
                "batch_size": batch_size,
                "num_heads": num_heads,
                "seq_len": seq_len,
                "query_len": query_len,
                "head_dim": head_dim,
                "physical_page_size": physical_page_size,
                "seed": seed,
                "streaming_head_fraction": streaming_head_fraction,
                "streaming_head_indices": sorted(streaming_head_set),
                "reuse_interval": reuse_interval,
                "anchor_strength": anchor_strength,
            },
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/fixtures/synthetic_attention.pt")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--query-len", type=int, default=16)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--streaming-head-fraction", type=float, default=0.5)
    parser.add_argument("--reuse-interval", type=int, default=4)
    parser.add_argument("--anchor-strength", type=float, default=12.0)
    args = parser.parse_args()
    make_fixture(
        args.output,
        seq_len=args.seq_len,
        query_len=args.query_len,
        num_heads=args.heads,
        head_dim=args.head_dim,
        physical_page_size=args.page_size,
        seed=args.seed,
        streaming_head_fraction=args.streaming_head_fraction,
        reuse_interval=args.reuse_interval,
        anchor_strength=args.anchor_strength,
    )


if __name__ == "__main__":
    main()
