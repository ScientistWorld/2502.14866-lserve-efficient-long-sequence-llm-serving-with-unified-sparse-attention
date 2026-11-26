"""Static sink + local window on every KV head (StreamingLLM-style baseline).

Every head attends to the first page (attention sink) and the most recent
prompt pages, as many as the per-step budget allows. No selector, no summary.
"""

from __future__ import annotations

import torch


class StreamingOnlyPolicy:
    def __init__(self, sink_pages: int = 1):
        self.sink_pages = int(sink_pages)

    def plan(self, info: dict) -> dict:
        n_pages = info["num_pages"]
        total = max(1, min(n_pages, info["budget_tokens_per_head_step"] // info["page_size"]))
        sink = min(self.sink_pages, total)
        local = total - sink
        pages = sorted(set(range(sink)) | set(range(n_pages - local, n_pages)))
        return {"heads": [[{"static_pages": pages} for _ in range(info["num_kv_heads"])]
                          for _ in range(info["num_layers"])]}

    def summarize(self, layer, kv_head, keys, values, info):
        return torch.empty(0, dtype=torch.float16)

    def select(self, layer, kv_head, step, queries, summary):
        return []
