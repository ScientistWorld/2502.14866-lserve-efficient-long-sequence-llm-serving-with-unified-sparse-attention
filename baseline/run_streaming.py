from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def _dense_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    scores = torch.einsum("bhqd,bhkd->bhqk", query, key) * (query.shape[-1] ** -0.5)
    return torch.einsum("bhqk,bhkd->bhqd", torch.softmax(scores, dim=-1), value)


def _attention_over_shared_indices(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    batch, heads, query_len, dim = query.shape
    output = torch.empty_like(query)
    scale = dim ** -0.5
    for b in range(batch):
        for h in range(heads):
            k = key[b, h, indices]
            v = value[b, h, indices]
            scores = torch.einsum("qd,kd->qk", query[b, h], k) * scale
            output[b, h] = torch.softmax(scores, dim=-1) @ v
    return output


def _streaming_indices(seq_len: int, sink_tokens: int, local_tokens: int, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    mask[: min(sink_tokens, seq_len)] = True
    mask[max(0, seq_len - local_tokens) :] = True
    return mask.nonzero(as_tuple=False).flatten()


def _selected_page_trace(
    *,
    batch_size: int,
    retrieval_heads: list[int],
    query_len: int,
    indices: torch.Tensor,
    physical_page_size: int,
) -> list[list[list[list[int]]]]:
    pages = torch.unique(indices // physical_page_size, sorted=True).tolist()
    return [
        [[list(pages) for _ in retrieval_heads] for _ in range(batch_size)]
        for _ in range(query_len)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", default="data/fixtures/synthetic_attention.pt")
    parser.add_argument("--output", default="checkpoints/streaming_only_outputs.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    fixture = torch.load(args.fixture, map_location=args.device)
    query = fixture["query"].to(args.device)
    key = fixture["key"].to(args.device)
    value = fixture["value"].to(args.device)
    meta = fixture.get("meta", {})
    page_size = int(meta["physical_page_size"])
    stream_idx = _streaming_indices(
        key.shape[2],
        sink_tokens=page_size,
        local_tokens=page_size * 4,
        device=query.device,
    )

    output = _attention_over_shared_indices(query, key, value, stream_idx)
    dense = _dense_attention(query, key, value)
    dense_tokens = query.shape[0] * query.shape[1] * query.shape[2] * key.shape[2]
    sparse_tokens = query.shape[0] * query.shape[1] * query.shape[2] * int(stream_idx.numel())

    streaming_heads = set(int(h) for h in meta.get("streaming_head_indices", []))
    retrieval_heads = [h for h in range(query.shape[1]) if h not in streaming_heads]
    stats = {
        "dense_attention_tokens": float(dense_tokens),
        "sparse_attention_tokens": float(sparse_tokens),
        "attention_token_reduction": 1.0 - float(sparse_tokens) / float(dense_tokens),
        "selector_calls": 0.0,
        "retrieval_head_indices": retrieval_heads,
        "selected_pages_trace": _selected_page_trace(
            batch_size=query.shape[0],
            retrieval_heads=retrieval_heads,
            query_len=query.shape[2],
            indices=stream_idx.detach().cpu(),
            physical_page_size=page_size,
        ),
    }

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "method": "streaming_only",
            "sparse_output": output.detach().cpu(),
            "dense_reference": dense.detach().cpu(),
            "stats": stats,
            "config": {"attention": "sink_local_streaming_all_heads"},
            "retrieval_pages": fixture.get("retrieval_pages", torch.empty(0)).detach().cpu(),
            "fixture_meta": meta,
        },
        path,
    )
    printable_stats = {k: v for k, v in stats.items() if k != "selected_pages_trace"}
    print(json.dumps({"output": str(path), **printable_stats}, indent=2))


if __name__ == "__main__":
    main()
