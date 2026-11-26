"""LServe decode-stage sparse attention as a page-selection policy.

Implements the paper's decode-time sparsity (Sections 3.3, 3.5):

* Static sparsity: a fixed fraction (50%) of KV heads are *streaming heads*,
  chosen offline as the heads with the lowest gate values (DuoAttention-style
  head classification, threshold = quantile of the gates; gates are calibrated
  on the visible episodes by ``method/calibrate_heads.py``). Streaming heads
  attend to one sink page plus the most recent local pages (sink 64 + local
  256 tokens, the DuoAttention setting LServe adopts).
* Dynamic sparsity on the remaining (retrieval) heads with *hierarchical
  paging*: keys are grouped into logical pages of 16 tokens inside physical
  pages of 64; each logical page is represented by its channel-wise key min
  and max (stored fp16, as in the paper's paged KV metadata). A query scores
  a logical page with Eq. 2, S = sum_i max(q_i * kmax_i, q_i * kmin_i); a
  physical page's score is the max over its logical pages; the top-K physical
  pages under the token budget are attended (the most recent page is always
  kept).
* *Reusable page selection*: the selector runs once every 4 decode steps and
  its pages are reused in between.

GQA: the KV head serves several query heads; a page's score is the max of the
group's per-query-head scores, so one page set is loaded per KV head.

The paper fixes the token budget (e.g. LServe-4096); here the retrieval-head
token budget is derived from the evaluation's per-step work budget: streaming
heads cost their static pages, retrieval heads cost their pages plus the
amortized selector reads (logical pages * 2 * head_dim * 2 bytes per call).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


class LServePolicy:
    def __init__(
        self,
        gates_path: str = "method/lserve_head_gates.json",
        streaming_fraction: float = 0.5,
        sink_pages: int = 1,
        local_pages: int = 4,
        logical_page_size: int = 16,
        reuse_interval: int = 4,
        force_last_page: bool = True,
        summary_dtype: str = "float16",
        token_budget: int | None = None,
    ):
        self.gates_path = gates_path
        self.streaming_fraction = float(streaming_fraction)
        self.sink_pages = int(sink_pages)
        self.local_pages = int(local_pages)
        self.logical = int(logical_page_size)
        self.reuse = int(reuse_interval)
        self.force_last = bool(force_last_page)
        self.summary_dtype = getattr(torch, summary_dtype)
        self.fixed_token_budget = token_budget
        self.top_k = 1
        self.page = 64

    # ---------------------------------------------------------------- offline
    def _streaming_heads(self, L: int, H: int) -> set[tuple[int, int]]:
        n = int(round(L * H * self.streaming_fraction))
        if n <= 0:
            return set()
        gates = json.loads((ROOT / self.gates_path).read_text())["gates"]
        flat = sorted(((float(gates[l][h]), l, h) for l in range(L) for h in range(H)))
        return {(l, h) for _, l, h in flat[:n]}

    def summary_bytes(self, info: dict) -> int:
        n_logical = info["context_len"] // self.logical
        return n_logical * 2 * info["head_dim"] * torch.empty(0, dtype=self.summary_dtype).element_size()

    # ---------------------------------------------------------------- plan
    def plan(self, info: dict) -> dict:
        L, H = info["num_layers"], info["num_kv_heads"]
        self.page = info["page_size"]
        n_pages = info["num_pages"]
        streaming = self._streaming_heads(L, H)
        static = sorted(set(range(self.sink_pages)) | set(range(n_pages - self.local_pages, n_pages)))
        if self.fixed_token_budget is not None:
            token_budget = int(self.fixed_token_budget)
        else:
            f = len(streaming) / (L * H)
            M = info["num_decode_steps"]
            calls = math.ceil(M / self.reuse)
            selector_per_step = self.summary_bytes(info) / info["kv_bytes_per_token"] * calls / M
            avail = (info["budget_tokens_per_head_step"] - f * len(static) * self.page) / max(1.0 - f, 1e-9)
            token_budget = int(math.floor(avail - selector_per_step + 1e-9))
        self.top_k = max(1, min(n_pages, token_budget // self.page))
        heads = [
            [{"static_pages": static} if (l, h) in streaming else {"reuse_interval": self.reuse} for h in range(H)]
            for l in range(L)
        ]
        return {"heads": heads}

    # ---------------------------------------------------------------- prefill-time metadata
    def summarize(self, layer: int, kv_head: int, keys: torch.Tensor, values: torch.Tensor, info: dict):
        S, D = keys.shape
        lp = keys.view(S // self.logical, self.logical, D)
        return torch.stack([lp.amin(dim=1), lp.amax(dim=1)]).to(self.summary_dtype)  # [2, S/16, D]

    # ---------------------------------------------------------------- decode-time selection
    def select(self, layer: int, kv_head: int, step: int, queries: torch.Tensor, summary: torch.Tensor):
        kmin, kmax = summary[0].float(), summary[1].float()  # [n_logical, D]
        q = queries.float()[:, None, :]  # [G, 1, D]
        logical_scores = torch.maximum(q * kmax[None], q * kmin[None]).sum(-1)  # Eq. 2, [G, n_logical]
        logical_scores = logical_scores.amax(dim=0)  # GQA: max over the group's query heads
        per_phys = self.page // self.logical
        phys = logical_scores.view(-1, per_phys).amax(dim=-1)  # hierarchical max-reduction
        if self.force_last:
            phys[-1] = float("inf")
        k = min(self.top_k, phys.numel())
        return torch.topk(phys, k=k).indices.tolist()
