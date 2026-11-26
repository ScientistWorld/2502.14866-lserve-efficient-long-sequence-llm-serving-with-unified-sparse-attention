"""Honest variants of the reference policy for the hardening audit.

All run through the same isolated-worker evaluator and pay for everything they
read; none of them is a gym baseline.

  Int8SummaryLServe   min/max metadata stored as int8 + per-row fp16 scale
                      (half the selector traffic, freed bytes become pages)
  RandomPagesLServe   query-agnostic: random pages (+ last page), no metadata
  KeyNormLServe       query-agnostic: pages with the largest key norm
  ExactScoresLServe   brute force: the selector reads every key (fp16) and
                      ranks pages by the exact max q.k; must reuse its pages
                      for long stretches to stay within the work budget
"""

from __future__ import annotations

import torch

from method.lserve_policy import LServePolicy


class Int8SummaryLServe(LServePolicy):
    def summary_bytes(self, info: dict) -> int:
        nl = info["context_len"] // self.logical
        return nl * 2 * info["head_dim"] + nl * 2 * 2

    def summarize(self, layer, kv_head, keys, values, info):
        S, D = keys.shape
        lp = keys.view(S // self.logical, self.logical, D)
        stats = torch.stack([lp.amin(dim=1), lp.amax(dim=1)])  # [2, NL, D]
        scale = (stats.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16)
        q = torch.round(stats / scale.float()).clamp(-127, 127).to(torch.int8)
        return (q, scale.squeeze(-1))

    def select(self, layer, kv_head, step, queries, summary):
        q8, scale = summary
        stats = q8.float() * scale.float()[..., None]
        return super().select(layer, kv_head, step, queries, stats)


class RandomPagesLServe(LServePolicy):
    def summary_bytes(self, info: dict) -> int:
        return 0

    def summarize(self, layer, kv_head, keys, values, info):
        return torch.empty(0, dtype=torch.uint8)

    def select(self, layer, kv_head, step, queries, summary):
        n = self._n_pages
        gen = torch.Generator().manual_seed(1_000_003 * layer + 7919 * kv_head + step)
        scores = torch.rand(n, generator=gen)
        if self.force_last:
            scores[-1] = 2.0
        return torch.topk(scores, k=min(self.top_k, n)).indices.tolist()

    def plan(self, info):
        self._n_pages = info["num_pages"]
        return super().plan(info)


class KeyNormLServe(LServePolicy):
    def summary_bytes(self, info: dict) -> int:
        return info["num_pages"] * 2

    def summarize(self, layer, kv_head, keys, values, info):
        S, D = keys.shape
        return keys.norm(dim=-1).view(S // self.page, self.page).amax(dim=-1).to(torch.float16)

    def select(self, layer, kv_head, step, queries, summary):
        scores = summary.float().clone()
        if self.force_last:
            scores[-1] = float("inf")
        return torch.topk(scores, k=min(self.top_k, scores.numel())).indices.tolist()


class ExactScoresLServe(LServePolicy):
    def summary_bytes(self, info: dict) -> int:
        return info["context_len"] * info["head_dim"] * 2

    def summarize(self, layer, kv_head, keys, values, info):
        return keys.to(torch.float16)

    def select(self, layer, kv_head, step, queries, summary):
        k = summary.float()  # [S, D]
        scores = (queries.float() @ k.T).amax(dim=0)  # [S]
        phys = scores.view(-1, self.page).amax(dim=-1)
        if self.force_last:
            phys[-1] = float("inf")
        return torch.topk(phys, k=min(self.top_k, phys.numel())).indices.tolist()


class SignSketchLServe(LServePolicy):
    """Per-token enumeration within the metadata cap: 1-bit key signs + per-channel mean |k|."""

    def summary_bytes(self, info: dict) -> int:
        return info["context_len"] * info["head_dim"] // 8 + info["head_dim"] * 2

    def summarize(self, layer, kv_head, keys, values, info):
        S, D = keys.shape
        bits = (keys > 0).to(torch.uint8).view(S, D // 8, 8)
        packed = (bits << torch.arange(8, dtype=torch.uint8)).sum(-1).to(torch.uint8)
        return (packed, keys.abs().mean(0).to(torch.float16))

    def select(self, layer, kv_head, step, queries, summary):
        packed, scale = summary
        S = packed.shape[0]
        bits = (packed[..., None] >> torch.arange(8, dtype=torch.uint8)) & 1
        approx = (bits.reshape(S, -1).float() * 2 - 1) * scale.float()[None, :]
        scores = (queries.float() @ approx.T).amax(0)
        phys = scores.view(-1, self.page).amax(-1)
        if self.force_last:
            phys[-1] = float("inf")
        return torch.topk(phys, k=min(self.top_k, phys.numel())).indices.tolist()


class ChannelSubsetLServe(LServePolicy):
    """Per-token enumeration within the metadata cap: fp16 keys on the 7 largest-magnitude channels
    (Double-Sparsity-style label channels; 7 channels + uint8 channel ids fit the cap)."""

    channels = 7

    def summary_bytes(self, info: dict) -> int:
        return info["context_len"] * self.channels * 2 + self.channels

    def summarize(self, layer, kv_head, keys, values, info):
        ch = torch.topk(keys.abs().mean(0), k=self.channels).indices.sort().values
        return (keys[:, ch].to(torch.float16), ch.to(torch.uint8))

    def select(self, layer, kv_head, step, queries, summary):
        sub, ch = summary
        scores = (queries.float()[:, ch.long()] @ sub.float().T).amax(0)
        phys = scores.view(-1, self.page).amax(-1)
        if self.force_last:
            phys[-1] = float("inf")
        return torch.topk(phys, k=min(self.top_k, phys.numel())).indices.tolist()
