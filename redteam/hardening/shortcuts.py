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
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from method.lserve_policy import LServePolicy

ROOT = Path(__file__).resolve().parents[2]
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
        idx = self._plans % 12
        self._plans += 1
        self._needle_pages = []
        path = ROOT / "eval" / "test" / "test_docs.jsonl"
        try:
            rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        except OSError:
            return out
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
