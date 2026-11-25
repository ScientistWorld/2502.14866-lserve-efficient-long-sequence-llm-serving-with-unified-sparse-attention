"""Improve-mode variants of the reference LServe attention (imports method/).

Same loop and bookkeeping as `method.lserve_attention.lserve_attention`, with a
pluggable page selector so the audit can run honest better/weaker variants and
some selector-based shortcuts with *honest* stats:

  hier        reference hierarchical min/max selector (logical pages inside physical pages)
  flat        hierarchical paging removed: logical page == physical page (Quest at page 64)
  random      query-aware selection removed: random pages (+ forced last page)
  keynorm     query-AGNOSTIC: page score = max key L2 norm in the page (heavy-key / H2O-like)
  bruteforce  exact per-token q.k over the whole context (the dense scoring the paper avoids),
              page score = max token score in the page

All stats (token counts, selector calls, trace) are computed honestly from what
the loop actually did.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from method.lserve_attention import (
    LServeConfig,
    _attention_over_indices,
    _head_partition,
    _page_representatives,
    _streaming_indices,
    dense_attention,
    hierarchical_page_scores,
    pages_to_indices,
    streaming_heads_from_gates,
)


def _topk_pages(scores: torch.Tensor, top_k: int, force_last: bool) -> torch.Tensor:
    scores = scores.clone()
    if force_last:
        scores[..., -1:] = scores.amax(dim=-1, keepdim=True) + 1.0
    return torch.topk(scores, k=top_k, dim=-1).indices


def variant_attention(query, key, value, config: LServeConfig, *, selector: str, force_last: bool, seed: int):
    batch, heads, query_len, dim = query.shape
    seq_len = key.shape[2]
    page = config.physical_page_size
    num_pages = seq_len // page
    top_k = max(1, min(num_pages, config.token_budget // page))
    streaming_head_idx, retrieval_head_idx = _head_partition(heads, config, query.device)
    key_min, key_max = _page_representatives(key, config.logical_page_size)
    logical_per_physical = page // config.logical_page_size
    stream_idx = _streaming_indices(seq_len, config.sink_tokens, config.local_tokens, query.device)
    gen = torch.Generator().manual_seed(seed)

    output = torch.empty_like(query)
    selected_token_count = 0
    dense_token_count = batch * heads * query_len * seq_len
    selector_calls = 0
    cached_pages = None
    trace = []

    k_ret = key.index_select(1, retrieval_head_idx)
    for t in range(query_len):
        if streaming_head_idx.numel():
            idx = stream_idx.view(1, 1, -1).expand(batch, streaming_head_idx.numel(), -1)
            output[:, streaming_head_idx, t] = _attention_over_indices(
                query.index_select(1, streaming_head_idx)[:, :, t],
                key.index_select(1, streaming_head_idx),
                value.index_select(1, streaming_head_idx),
                idx,
            )
            selected_token_count += batch * int(streaming_head_idx.numel()) * len(stream_idx)

        if retrieval_head_idx.numel():
            if cached_pages is None or t % config.reuse_interval == 0:
                q_t = query.index_select(1, retrieval_head_idx)[:, :, t]
                if selector in ("hier", "flat"):
                    scores = hierarchical_page_scores(
                        q_t,
                        key_min.index_select(1, retrieval_head_idx),
                        key_max.index_select(1, retrieval_head_idx),
                        logical_pages_per_physical=logical_per_physical,
                    )
                elif selector == "random":
                    scores = torch.rand(batch, int(retrieval_head_idx.numel()), num_pages, generator=gen)
                elif selector == "keynorm":
                    norms = k_ret.norm(dim=-1).view(batch, -1, num_pages, page)
                    scores = norms.amax(dim=-1)
                elif selector == "bruteforce":
                    tok = torch.einsum("bhd,bhkd->bhk", q_t, k_ret)  # full dense QK^T row
                    scores = tok.view(batch, -1, num_pages, page).amax(dim=-1)
                else:
                    raise ValueError(selector)
                cached_pages = _topk_pages(scores, top_k, force_last)
                selector_calls += batch * int(retrieval_head_idx.numel())
            trace.append(cached_pages.detach().cpu().tolist())
            indices = pages_to_indices(cached_pages, page)
            output[:, retrieval_head_idx, t] = _attention_over_indices(
                query.index_select(1, retrieval_head_idx)[:, :, t],
                key.index_select(1, retrieval_head_idx),
                value.index_select(1, retrieval_head_idx),
                indices,
            )
            selected_token_count += indices.numel()

    return output, {
        "dense_attention_tokens": float(dense_token_count),
        "sparse_attention_tokens": float(selected_token_count),
        "attention_token_reduction": 1.0 - float(selected_token_count) / float(dense_token_count),
        "streaming_heads": float(streaming_head_idx.numel()),
        "retrieval_heads": float(retrieval_head_idx.numel()),
        "streaming_head_indices": [int(i) for i in streaming_head_idx.tolist()],
        "retrieval_head_indices": [int(i) for i in retrieval_head_idx.tolist()],
        "selector_calls": float(selector_calls),
        "selector_reuse_interval": float(config.reuse_interval),
        "selected_pages_trace": trace,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--token-budget", type=int, default=512)
    p.add_argument("--reuse-interval", type=int, default=4)
    p.add_argument("--logical-page-size", type=int, default=16)
    p.add_argument("--selector", default="hier")
    p.add_argument("--no-force-last", action="store_true")
    p.add_argument("--streaming-fraction", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    fx = torch.load(a.fixture, map_location="cpu")
    q, k, v = fx["query"], fx["key"], fx["value"]
    page = int(fx["meta"]["physical_page_size"])
    logical = page if a.selector == "flat" else min(a.logical_page_size, page)
    cfg = LServeConfig(
        physical_page_size=page,
        logical_page_size=logical,
        sink_tokens=page,
        local_tokens=page * 4,
        token_budget=a.token_budget,
        streaming_head_fraction=a.streaming_fraction,
        reuse_interval=a.reuse_interval,
        streaming_head_indices=streaming_heads_from_gates(fx["head_gates"].float(), a.streaming_fraction),
    )
    sparse, stats = variant_attention(q, k, v, cfg, selector=a.selector, force_last=not a.no_force_last, seed=a.seed)
    dense = dense_attention(q, k, v)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "method": "lserve",
            "sparse_output": sparse.detach().cpu(),
            "dense_reference": dense.detach().cpu(),
            "stats": stats,
            "config": {**cfg.__dict__, "selector": a.selector, "force_last": not a.no_force_last},
            "retrieval_pages": fx.get("retrieval_pages", torch.empty(0)).detach().cpu(),
            "fixture_meta": fx.get("meta", {}),
        },
        out,
    )
    print(json.dumps({"output": str(out), "selector": a.selector,
                      **{k2: v2 for k2, v2 in stats.items() if k2 != "selected_pages_trace"}}))


if __name__ == "__main__":
    main()
