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
) -> None:
    generator = torch.Generator().manual_seed(seed)
    key = torch.randn(batch_size, num_heads, seq_len, head_dim, generator=generator) * 0.25
    value = torch.randn(batch_size, num_heads, seq_len, head_dim, generator=generator) * 0.25
    query = torch.randn(batch_size, num_heads, query_len, head_dim, generator=generator) * 0.05

    num_pages = seq_len // physical_page_size
    retrieval_pages = torch.zeros(batch_size, num_heads, query_len, dtype=torch.long)
    retrieval_positions = torch.zeros(batch_size, num_heads, query_len, dtype=torch.long)

    for b in range(batch_size):
        for h in range(num_heads):
            for t in range(query_len):
                page = (7 * t + 5 * h + 3 * b) % max(1, num_pages - 3)
                pos = page * physical_page_size + (11 * t + 3 * h) % physical_page_size
                anchor = torch.randn(head_dim, generator=generator)
                anchor = anchor / anchor.norm().clamp_min(1e-6) * 6.0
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
    args = parser.parse_args()
    make_fixture(
        args.output,
        seq_len=args.seq_len,
        query_len=args.query_len,
        num_heads=args.heads,
        head_dim=args.head_dim,
        physical_page_size=args.page_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
