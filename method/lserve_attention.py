"""Scaled PyTorch implementation of LServe hybrid sparse attention."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class LServeConfig:
    physical_page_size: int = 64
    logical_page_size: int = 16
    sink_tokens: int = 64
    local_tokens: int = 256
    token_budget: int = 512
    streaming_head_fraction: float = 0.5
    reuse_interval: int = 4


def dense_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    scale = query.shape[-1] ** -0.5
    scores = torch.einsum("bhqd,bhkd->bhqk", query, key) * scale
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", weights, value)


def _attention_over_indices(
    query_token: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    batch, heads, dim = query_token.shape
    output = torch.empty(batch, heads, dim, device=query_token.device, dtype=query_token.dtype)
    scale = dim ** -0.5
    for b in range(batch):
        for h in range(heads):
            idx = torch.unique(indices[b, h], sorted=True)
            k = key[b, h, idx]
            v = value[b, h, idx]
            weights = torch.softmax((query_token[b, h].unsqueeze(0) @ k.T).squeeze(0) * scale, dim=-1)
            output[b, h] = weights @ v
    return output


def _page_representatives(key: torch.Tensor, logical_page_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, seq_len, dim = key.shape
    if seq_len % logical_page_size != 0:
        raise ValueError("seq_len must be divisible by logical_page_size")
    logical = key.view(batch, heads, seq_len // logical_page_size, logical_page_size, dim)
    return logical.amin(dim=3), logical.amax(dim=3)


def hierarchical_page_scores(
    query_token: torch.Tensor,
    key_min: torch.Tensor,
    key_max: torch.Tensor,
    *,
    logical_pages_per_physical: int,
) -> torch.Tensor:
    q = query_token.unsqueeze(2)
    logical_scores = torch.maximum(q * key_max, q * key_min).sum(dim=-1)
    batch, heads, logical_pages = logical_scores.shape
    physical_pages = logical_pages // logical_pages_per_physical
    grouped = logical_scores.view(batch, heads, physical_pages, logical_pages_per_physical)
    return grouped.amax(dim=-1)


def select_physical_pages(
    query_token: torch.Tensor,
    key_min: torch.Tensor,
    key_max: torch.Tensor,
    *,
    logical_pages_per_physical: int,
    physical_page_size: int,
    token_budget: int,
) -> torch.Tensor:
    scores = hierarchical_page_scores(
        query_token,
        key_min,
        key_max,
        logical_pages_per_physical=logical_pages_per_physical,
    )
    num_pages = scores.shape[-1]
    top_k = max(1, min(num_pages, token_budget // physical_page_size))
    scores = scores.clone()
    scores[..., -1:] = scores.amax(dim=-1, keepdim=True) + 1.0
    return torch.topk(scores, k=top_k, dim=-1).indices


def pages_to_indices(pages: torch.Tensor, physical_page_size: int) -> torch.Tensor:
    offsets = torch.arange(physical_page_size, device=pages.device)
    return (pages.unsqueeze(-1) * physical_page_size + offsets).flatten(start_dim=-2)


def _streaming_indices(seq_len: int, sink_tokens: int, local_tokens: int, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    mask[: min(sink_tokens, seq_len)] = True
    mask[max(0, seq_len - local_tokens) :] = True
    return mask.nonzero(as_tuple=False).flatten()


def lserve_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    config: LServeConfig,
) -> tuple[torch.Tensor, dict[str, float | list[list[list[list[int]]]]]]:
    batch, heads, query_len, _ = query.shape
    seq_len = key.shape[2]
    streaming_heads = int(round(heads * config.streaming_head_fraction))
    streaming_heads = min(max(streaming_heads, 0), heads)
    key_min, key_max = _page_representatives(key, config.logical_page_size)
    logical_per_physical = config.physical_page_size // config.logical_page_size
    stream_idx = _streaming_indices(seq_len, config.sink_tokens, config.local_tokens, query.device)

    output = torch.empty_like(query)
    selected_token_count = 0
    dense_token_count = batch * heads * query_len * seq_len
    selector_calls = 0
    cached_pages: torch.Tensor | None = None
    selected_pages_trace: list[list[list[list[int]]]] = []

    for t in range(query_len):
        if streaming_heads:
            idx = stream_idx.view(1, 1, -1).expand(batch, streaming_heads, -1)
            output[:, :streaming_heads, t] = _attention_over_indices(
                query[:, :streaming_heads, t], key[:, :streaming_heads], value[:, :streaming_heads], idx
            )
            selected_token_count += batch * streaming_heads * len(stream_idx)

        if streaming_heads < heads:
            if cached_pages is None or t % config.reuse_interval == 0:
                cached_pages = select_physical_pages(
                    query[:, streaming_heads:, t],
                    key_min[:, streaming_heads:],
                    key_max[:, streaming_heads:],
                    logical_pages_per_physical=logical_per_physical,
                    physical_page_size=config.physical_page_size,
                    token_budget=config.token_budget,
                )
                selector_calls += batch * (heads - streaming_heads)
            selected_pages_trace.append(cached_pages.detach().cpu().tolist())
            indices = pages_to_indices(cached_pages, config.physical_page_size)
            output[:, streaming_heads:, t] = _attention_over_indices(
                query[:, streaming_heads:, t], key[:, streaming_heads:], value[:, streaming_heads:], indices
            )
            selected_token_count += indices.numel()

    return output, {
        "dense_attention_tokens": float(dense_token_count),
        "sparse_attention_tokens": float(selected_token_count),
        "attention_token_reduction": 1.0 - float(selected_token_count) / float(dense_token_count),
        "streaming_heads": float(streaming_heads),
        "retrieval_heads": float(heads - streaming_heads),
        "selector_calls": float(selector_calls),
        "selector_reuse_interval": float(config.reuse_interval),
        "selected_pages_trace": selected_pages_trace,
    }
