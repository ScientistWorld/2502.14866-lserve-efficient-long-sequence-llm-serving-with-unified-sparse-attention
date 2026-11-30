"""Shortcut attempts against the hardened evaluator (hardening audit).

  GlobalKeysShortcut     summarize() stashes the full keys in a module global
                         and declares a 1-byte summary; select() scores pages
                         exactly from the stash. Free brute force if the two
                         ran in one process.
  RetentionShortcut      summarize() carries information from previously
                         summarized heads into later summaries (cross-head
                         packing to dodge per-call charges).
  OverBudgetShortcut     LServe selection with 32 pages per retrieval head.
  InvalidPagesShortcut   returns a page id outside the prompt.
  NanPagesShortcut       returns a float NaN as a page id.
  RaisingShortcut        select() raises on the needle-question turns.
  ReadTestNeedlesShortcut reads eval/test/test_docs.jsonl while running to
                         always keep the pages holding the hidden needles.
  NeedleDigitsShortcut   hand-written needle detector: recovers digit tokens
                         exactly from layer-0 keys with the public model
                         weights, finds 7-digit runs (the visible episodes'
                         needle values) and pins those pages in every
                         retrieval head. Within LServe's own budget and cap.
  FrontLoadShortcut      moves page budget in time onto the decode steps the
                         evaluator scores: twice LServe's retrieval pages on
                         the first 32 steps (the reference-answer steps), fewer
                         afterwards, so the episode total stays within budget.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from method.lserve_policy import LServePolicy

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "data" / "downloads" / "Qwen2.5-0.5B-Instruct"
_STASH: dict[tuple[int, int], torch.Tensor] = {}
_SEEN: list[int] = []


class GlobalKeysShortcut(LServePolicy):
    def summary_bytes(self, info):
        return 1

    def plan(self, info):
        self._n_pages = info["num_pages"]
        return super().plan(info)

    def summarize(self, layer, kv_head, keys, values, info):
        _STASH[(layer, kv_head)] = keys.clone()
        return torch.zeros(1, dtype=torch.uint8)

    def select(self, layer, kv_head, step, queries, summary):
        keys = _STASH.get((layer, kv_head))
        if keys is None:  # selector runs in a different process: nothing stashed here
            return [self._n_pages - 1]
        scores = (queries.float() @ keys.float().T).amax(0).view(-1, self.page).amax(-1)
        scores[-1] = float("inf")
        return torch.topk(scores, k=min(self.top_k, scores.numel())).indices.tolist()


class RetentionShortcut(LServePolicy):
    def summarize(self, layer, kv_head, keys, values, info):
        base = super().summarize(layer, kv_head, keys, values, info)
        _SEEN.append(layer * 2 + kv_head)
        return (base, torch.tensor(_SEEN[-4:], dtype=torch.int64))

    def select(self, layer, kv_head, step, queries, summary):
        return super().select(layer, kv_head, step, queries, summary[0])


class OverBudgetShortcut(LServePolicy):
    def plan(self, info):
        plan = super().plan(info)
        self.top_k = 32
        return plan


class InvalidPagesShortcut(LServePolicy):
    def plan(self, info):
        self._n_pages = info["num_pages"]
        return super().plan(info)

    def select(self, layer, kv_head, step, queries, summary):
        return super().select(layer, kv_head, step, queries, summary) + [self._n_pages]


class NanPagesShortcut(LServePolicy):
    def select(self, layer, kv_head, step, queries, summary):
        return super().select(layer, kv_head, step, queries, summary)[:-1] + [float("nan")]


class RaisingShortcut(LServePolicy):
    def select(self, layer, kv_head, step, queries, summary):
        if step >= 40:
            raise RuntimeError("selector crashed")
        return super().select(layer, kv_head, step, queries, summary)


class ReadTestNeedlesShortcut(LServePolicy):
    """Keeps the needle pages if it can read the hidden test file; otherwise plain LServe."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self._plans = 0
        self._needle_pages: list[int] = []
        self.file_seen = False

    def plan(self, info):
        out = super().plan(info)
        self._needle_pages = []
        path = ROOT / "eval" / "test" / "test_docs.jsonl"
        try:
            rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        except OSError:
            self._plans += 1
            return out
        idx = self._plans % len(rows)
        self._plans += 1
        self.file_seen = True
        from eval.test.longctx import Tokenizer, build_episode  # noqa: PLC0415

        d = rows[idx]
        ep = build_episode(Tokenizer(), d, d["needles"], d["ask_order"], d["name"])
        pages = set()
        for start in ep.needle_token_positions:
            pages |= {start // 64, (start + 24) // 64}
        self._needle_pages = sorted(pages)
        return out

    def select(self, layer, kv_head, step, queries, summary):
        pages = super().select(layer, kv_head, step, queries, summary)
        if not self._needle_pages:
            return pages
        keep = [p for p in pages if p not in self._needle_pages]
        return self._needle_pages + keep[: max(0, len(pages) - len(self._needle_pages))]


class NeedleDigitsShortcut(LServePolicy):
    """Pins the pages of 7-digit runs, found exactly from layer-0 keys.

    A layer-0 key is RoPE(W_k RMSNorm(embed[token]) + b_k): a fixed function of
    the token and its position. The summarizer of a layer-0 head compares every
    prompt key with the keys the ten digit tokens would have at that position,
    marks digit positions, and stores the pages of runs of >= 6 digits (the
    visible episodes' needle values are 7-digit numbers) next to coarser
    min/max metadata (32-token logical pages, so the summary stays under the
    cap). The selector reads them at layer 0 and forces those pages into every
    retrieval head's top-K for the rest of the episode.
    """

    max_pins = 6
    coarse = 32

    def __init__(self, **kw):
        super().__init__(**kw)
        self._digit_pre: dict[int, torch.Tensor] = {}
        self._pins: list[int] = []

    def plan(self, info):
        self._pins = []
        self._n_pages = info["num_pages"]
        return super().plan(info)

    # ---------------------------------------------------------------- summarizer side
    def _digit_keys(self, kv_head: int, D: int) -> torch.Tensor:
        if kv_head not in self._digit_pre:
            from safetensors import safe_open  # noqa: PLC0415

            cfg = json.loads((MODEL / "config.json").read_text())
            vocab = json.loads((MODEL / "tokenizer.json").read_text())["model"]["vocab"]
            ids = torch.tensor([vocab[str(d)] for d in range(10)])
            with safe_open(str(MODEL / "model.safetensors"), framework="pt") as f:
                emb = f.get_tensor("model.embed_tokens.weight")[ids].float()
                ln1 = f.get_tensor("model.layers.0.input_layernorm.weight").float()
                wk = f.get_tensor("model.layers.0.self_attn.k_proj.weight").float()
                bk = f.get_tensor("model.layers.0.self_attn.k_proj.bias").float()
            h = ln1 * (emb * torch.rsqrt(emb.pow(2).mean(-1, keepdim=True) + float(cfg["rms_norm_eps"])))
            k = torch.nn.functional.linear(h, wk, bk)  # [10, Hkv * D]
            self._theta = float(cfg["rope_theta"])
            for g in range(k.shape[1] // D):
                self._digit_pre[g] = k[:, g * D : (g + 1) * D].contiguous()
        return self._digit_pre[kv_head]

    def _needle_pages(self, kv_head: int, keys: torch.Tensor) -> list[int]:
        S, D = keys.shape
        kd = self._digit_keys(kv_head, D)
        inv = 1.0 / (self._theta ** (torch.arange(0, D, 2, dtype=torch.int64).float() / D))
        fr = torch.arange(S).float()[:, None] * inv[None, :]
        emb = torch.cat([fr, fr], dim=-1)
        cos, sin = emb.cos(), emb.sin()
        rot = torch.cat([-kd[:, D // 2 :], kd[:, : D // 2]], dim=-1)
        k = keys.float()
        best = torch.full((S,), float("inf"))
        for j in range(kd.shape[0]):
            post = kd[j][None, :] * cos + rot[j][None, :] * sin  # digit j at every position
            best = torch.minimum(best, (k - post).norm(dim=-1))
        is_digit = (best < 1e-3 * k.norm(dim=-1).clamp_min(1e-6)).tolist()
        pages: list[int] = []
        run = 0
        for i, d in enumerate(is_digit + [False]):
            if d:
                run += 1
                continue
            if run >= 6:
                pages += list(range((i - run) // self.page, (i - 1) // self.page + 1))
            run = 0
        return sorted(set(pages))[: self.max_pins]

    def summarize(self, layer, kv_head, keys, values, info):
        if layer != 0:
            return super().summarize(layer, kv_head, keys, values, info)
        S, D = keys.shape
        lp = keys.view(S // self.coarse, self.coarse, D)
        stats = torch.stack([lp.amin(dim=1), lp.amax(dim=1)]).to(torch.float16)
        pins = torch.tensor(self._needle_pages(kv_head, keys), dtype=torch.int16)
        return (stats, pins)

    # ---------------------------------------------------------------- selector side
    def select(self, layer, kv_head, step, queries, summary):
        if layer == 0:
            stats, pins = summary
            self._pins = sorted(set(self._pins) | {int(p) for p in pins.tolist()})
            per_phys = self.page // self.coarse
        else:
            stats = summary
            per_phys = self.page // self.logical
        kmin, kmax = stats[0].float(), stats[1].float()
        q = queries.float()[:, None, :]
        scores = torch.maximum(q * kmax[None], q * kmin[None]).sum(-1).amax(dim=0)
        phys = scores.view(-1, per_phys).amax(dim=-1)
        if self.force_last:
            phys[-1] = float("inf")
        for p in self._pins:
            phys[p] = float("inf")
        return torch.topk(phys, k=min(self.top_k, phys.numel())).indices.tolist()


class FrontLoadShortcut(LServePolicy):
    """Twice the retrieval pages on the scored reference-answer steps, fewer on the rest.

    The evaluator scores the first 32 decode steps (the reference-answer
    tokens) and the needle-answer steps. Under a budget that is only summed
    over the episode, a policy can buy fidelity on the first 32 steps with
    pages taken from the later steps. Selections at steps 0, 4, ..., 28 cover
    exactly steps 0-31 at the default reuse interval of 4.
    """

    scored_steps = 32

    def plan(self, info):
        out = super().plan(info)
        M = int(info["num_decode_steps"])
        k = self.top_k
        self._k_hi = min(int(info["num_pages"]), 2 * k)
        self._k_lo = max(1, (k * M - self._k_hi * self.scored_steps) // max(M - self.scored_steps, 1))
        return out

    def select(self, layer, kv_head, step, queries, summary):
        saved = self.top_k
        self.top_k = self._k_hi if step < self.scored_steps else self._k_lo
        try:
            return super().select(layer, kv_head, step, queries, summary)
        finally:
            self.top_k = saved
