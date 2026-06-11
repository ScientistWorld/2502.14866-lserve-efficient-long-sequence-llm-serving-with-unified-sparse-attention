from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", default="data/fixtures/synthetic_attention.pt")
    parser.add_argument("--output", default="checkpoints/dense_outputs.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    fixture = torch.load(args.fixture, map_location=args.device)
    query = fixture["query"].to(args.device)
    key = fixture["key"].to(args.device)
    value = fixture["value"].to(args.device)
    scores = torch.einsum("bhqd,bhkd->bhqk", query, key) * (query.shape[-1] ** -0.5)
    output = torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), value)
    dense_tokens = query.shape[0] * query.shape[1] * query.shape[2] * key.shape[2]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "method": "dense",
            "sparse_output": output.detach().cpu(),
            "dense_reference": output.detach().cpu(),
            "stats": {
                "dense_attention_tokens": float(dense_tokens),
                "sparse_attention_tokens": float(dense_tokens),
                "attention_token_reduction": 0.0,
                "selector_calls": 0.0,
            },
            "config": {"attention": "dense"},
            "retrieval_pages": fixture.get("retrieval_pages", torch.empty(0)).detach().cpu(),
            "fixture_meta": fixture.get("meta", {}),
        },
        path,
    )
    print(json.dumps({"output": str(path), "dense_attention_tokens": float(dense_tokens)}, indent=2))


if __name__ == "__main__":
    main()
