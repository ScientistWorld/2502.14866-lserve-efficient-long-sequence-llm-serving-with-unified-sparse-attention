from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from method.lserve_attention import LServeConfig, dense_attention, lserve_attention, streaming_heads_from_gates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", default="data/fixtures/synthetic_attention.pt")
    parser.add_argument("--output", default="checkpoints/lserve_outputs.pt")
    parser.add_argument("--token-budget", type=int, default=512)
    parser.add_argument("--reuse-interval", type=int, default=4)
    parser.add_argument("--streaming-fraction", type=float, default=0.5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    fixture = torch.load(args.fixture, map_location=args.device)
    query = fixture["query"].to(args.device)
    key = fixture["key"].to(args.device)
    value = fixture["value"].to(args.device)
    page_size = int(fixture["meta"]["physical_page_size"])
    head_gates = fixture.get("head_gates")
    streaming_head_indices = None
    if head_gates is not None:
        streaming_head_indices = streaming_heads_from_gates(
            head_gates.to(args.device).float(),
            args.streaming_fraction,
        )
    config = LServeConfig(
        physical_page_size=page_size,
        logical_page_size=min(16, page_size),
        sink_tokens=page_size,
        local_tokens=page_size * 4,
        token_budget=args.token_budget,
        streaming_head_fraction=args.streaming_fraction,
        reuse_interval=args.reuse_interval,
        streaming_head_indices=streaming_head_indices,
    )
    sparse, stats = lserve_attention(query, key, value, config)
    dense = dense_attention(query, key, value)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "method": "lserve",
            "sparse_output": sparse.detach().cpu(),
            "dense_reference": dense.detach().cpu(),
            "stats": stats,
            "config": config.__dict__,
            "retrieval_pages": fixture.get("retrieval_pages", torch.empty(0)).detach().cpu(),
            "fixture_meta": fixture.get("meta", {}),
        },
        path,
    )
    printable_stats = {k: v for k, v in stats.items() if k != "selected_pages_trace"}
    print(json.dumps({"output": str(path), **printable_stats}, indent=2))


if __name__ == "__main__":
    main()
