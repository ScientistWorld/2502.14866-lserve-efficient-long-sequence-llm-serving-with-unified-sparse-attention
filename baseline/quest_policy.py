"""Quest-style query-aware page selection at the physical page size (baseline).

Quest (Tang et al., 2024) keeps channel-wise key min/max per page and scores
pages with the same upper bound as LServe's Eq. 2, selecting pages for every
query. With a 64-token physical page this is the "page size dilemma" setting
of the paper (Fig. 6): statistics are pooled over the whole 64-token page,
there are no streaming heads, and the selector runs every decode step.
"""

from __future__ import annotations

import math

import torch


class QuestPolicy:
    def __init__(self, stat_page_size: int = 64, reuse_interval: int = 1, force_last_page: bool = True):
        self.stat = int(stat_page_size)
        self.reuse = int(reuse_interval)
        self.force_last = bool(force_last_page)
        self.top_k = 1
        self.page = 64

    def plan(self, info: dict) -> dict:
        self.page = info["page_size"]
        M = info["num_decode_steps"]
        summary_tokens = (info["context_len"] // self.stat) * 2 * info["head_dim"] * 2 / info["kv_bytes_per_token"]
        per_step = summary_tokens * math.ceil(M / self.reuse) / M
        budget = int(math.floor(info["budget_tokens_per_head_step"] - per_step + 1e-9))
        self.top_k = max(1, min(info["num_pages"], budget // self.page))
        return {"heads": [[{"reuse_interval": self.reuse} for _ in range(info["num_kv_heads"])]
                          for _ in range(info["num_layers"])]}

    def summarize(self, layer, kv_head, keys, values, info):
        S, D = keys.shape
        blocks = keys.view(S // self.stat, self.stat, D)
        return torch.stack([blocks.amin(1), blocks.amax(1)]).to(torch.float16)

    def select(self, layer, kv_head, step, queries, summary):
        kmin, kmax = summary[0].float(), summary[1].float()
        q = queries.float()[:, None, :]
        scores = torch.maximum(q * kmax[None], q * kmin[None]).sum(-1).amax(0)
        if self.stat != self.page:
            scores = scores.view(-1, self.page // self.stat).amax(-1)
        if self.force_last:
            scores[-1] = float("inf")
        return torch.topk(scores, k=min(self.top_k, scores.numel())).indices.tolist()
