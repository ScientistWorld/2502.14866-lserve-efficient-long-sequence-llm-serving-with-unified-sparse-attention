"""Long-context decode episodes on a real LLM, plus a self-contained Qwen2 runner.

An *episode* is one long-context request served by Qwen2.5-0.5B-Instruct:

* a prompt of exactly ``CONTEXT_LEN`` tokens (a LongBench gov_report / qmsum
  prompt in the model's chat template, middle-truncated, with two "needle"
  facts inserted at sentence boundaries), processed by a dense prefill, and
* a teacher-forced decode stream: the first ``ANSWER_TOKENS`` tokens of the
  reference answer, then two follow-up chat turns that ask for the needles
  and spell out the answer. The hidden test's needles carry their own
  phrasing, question and value strings (see make_test_spec.py), which differ
  from the visible episodes' "special magic number" template; the template
  path is kept only to rescore old digit-format episode files.

During decoding, each KV head may attend only to some 64-token pages of the
prompt (plus every token generated so far). The runner below executes the
model with full attention (the reference) or with a page selection supplied by
a callback, using the same code path for both.

This is the hidden test's own copy (eval/test shares no code with eval/train).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

WORKSPACE = Path(__file__).resolve().parents[2]
MODEL_DIR = WORKSPACE / "data" / "downloads" / "Qwen2.5-0.5B-Instruct"
LONGBENCH_DIR = WORKSPACE / "data" / "downloads" / "longbench"

CONTEXT_LEN = 8192
PAGE_SIZE = 64
ANSWER_TOKENS = 33
STREAM_MULTIPLE = 8

SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
TASK_PROMPTS = {
    # LongBench (Bai et al., 2023) task prompts, split around the context.
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n",
        "\n\nNow, write a one-page summary of the report.\n\nSummary:",
    ),
    "qmsum": (
        "You are given a meeting transcript and a query containing a question or instruction. "
        "Answer the query in one or more sentences.\n\nTranscript:\n",
        "\n\nNow, answer the query based on the above meeting transcript in one or more sentences.\n\n"
        "Query: {input}\nAnswer:",
    ),
}
NEEDLE = " One of the special magic numbers for {key} is: {value}. "
QUESTION = "What is the special magic number for {key} mentioned in the provided text?"
ANSWER_PREFIX = "The special magic number for {key} mentioned in the provided text is: "


def available_cpus() -> int:
    """CPUs this process may use: affinity mask, capped by a cgroup CPU quota."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover
        n = os.cpu_count() or 1
    quota = None
    try:
        q, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if q != "max":
            quota = int(q) / int(period)
    except (OSError, ValueError):
        try:
            q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if q > 0:
                quota = q / period
        except (OSError, ValueError):
            pass
    if quota is not None:
        n = min(n, max(1, int(quota)))
    return max(1, n)


def set_threads() -> None:
    torch.set_num_threads(available_cpus())


# --------------------------------------------------------------------------- tokenizer


class Tokenizer:
    def __init__(self, model_dir: Path = MODEL_DIR):
        from tokenizers import Tokenizer as _Tok

        self._tok = _Tok.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.eos_id = self._tok.token_to_id("<|endoftext|>")

    def enc(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def dec(self, ids: list[int]) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=False)


# --------------------------------------------------------------------------- episodes


@dataclass
class Episode:
    name: str
    prompt_ids: list[int]
    stream_ids: list[int]
    answer_steps: list[int]  # decode steps whose next-token target is a reference-answer token
    needle_steps: list[int]  # decode steps whose next-token target is a needle digit
    needle_token_positions: list[int] = field(default_factory=list)  # prompt offsets (diagnostics only)

    @property
    def num_steps(self) -> int:
        return len(self.stream_ids)


def _is_boundary(text: str) -> bool:
    return text.endswith((".", "!", "?")) or "\n" in text


def _needle_parts(tok: Tokenizer, n: dict) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Token ids of (sentence before value, value, sentence after value, question turn, answer prefix).

    Two needle formats: the visible episodes' digit template ({"key", "value"}),
    and free-form needles that spell out every string ({"sentence_prefix",
    "value", "sentence_suffix", "question", "answer_prefix"}). The value is
    encoded once and reused verbatim in the prompt and in the answer, so the
    answer tokens are exactly the tokens the model must copy from the prompt.
    """
    if "sentence_prefix" in n:
        sent_pre, value, sent_suf = n["sentence_prefix"], str(n["value"]), n["sentence_suffix"]
        question, answer_prefix = n["question"], n["answer_prefix"]
        value_ids = tok.enc(value)
    else:
        sent_pre, sent_suf = NEEDLE.split("{value}")
        sent_pre, value = sent_pre.format(key=n["key"]), str(n["value"])
        question = QUESTION.format(key=n["key"])
        answer_prefix = ANSWER_PREFIX.format(key=n["key"])
        value_ids = tok.enc(value)
        if len(value_ids) != len(value):
            raise AssertionError("needle value is not tokenized digit by digit")
    if not value_ids:
        raise ValueError("empty needle value")
    turn = "<|im_end|>\n<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n"
    return tok.enc(sent_pre), value_ids, tok.enc(sent_suf), tok.enc(turn), tok.enc(answer_prefix)


def build_episode(tok: Tokenizer, doc: dict, needles: list[dict], ask_order: list[int], name: str) -> Episode:
    head, tail = TASK_PROMPTS[doc["dataset"]]
    prefix = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{head}"
    suffix = tail.format(input=doc.get("input", "")) + "<|im_end|>\n<|im_start|>assistant\n"
    pre, suf = tok.enc(prefix), tok.enc(suffix)
    parts = [_needle_parts(tok, n) for n in needles]
    needle_ids = [a + b + c for a, b, c, _, _ in parts]
    budget = CONTEXT_LEN - len(pre) - len(suf) - sum(len(x) for x in needle_ids)
    ctx = tok.enc(doc["context"])
    if len(ctx) < budget:
        raise ValueError(f"{name}: context has {len(ctx)} tokens, needs {budget}")
    keep_tail = budget // 2
    ctx = ctx[: budget - keep_tail] + ctx[len(ctx) - keep_tail :]

    boundaries = [i + 1 for i, t in enumerate(ctx[:-1]) if _is_boundary(tok.dec([t]))]
    inserts = []
    for n, ids in zip(needles, needle_ids):
        target = int(round(float(n["depth"]) * len(ctx)))
        pos = min(boundaries, key=lambda i: (abs(i - target), i)) if boundaries else target
        inserts.append((pos, ids))
    body: list[int] = []
    starts: list[int] = []
    cursor = 0
    for pos, ids in sorted(inserts, key=lambda x: x[0]):
        body.extend(ctx[cursor:pos])
        starts.append(len(pre) + len(body))
        body.extend(ids)
        cursor = pos
    body.extend(ctx[cursor:])
    prompt = pre + body + suf
    if len(prompt) != CONTEXT_LEN:
        raise AssertionError(f"{name}: prompt length {len(prompt)} != {CONTEXT_LEN}")

    answer = tok.enc(doc["answers"][0].strip())
    if len(answer) < ANSWER_TOKENS:
        raise ValueError(f"{name}: reference answer shorter than {ANSWER_TOKENS} tokens")
    stream = list(answer[:ANSWER_TOKENS])
    answer_steps = list(range(ANSWER_TOKENS - 1))
    needle_steps: list[int] = []
    for k in ask_order:
        _, value_ids, _, turn_ids, prefix_ids = parts[k]
        stream += turn_ids + prefix_ids
        start = len(stream)
        needle_steps += [start + i - 1 for i in range(len(value_ids))]
        stream += value_ids + tok.enc(".")
    stream += tok.enc("<|im_end|>\n")
    while len(stream) % STREAM_MULTIPLE:
        stream.append(tok.eos_id)
    return Episode(name, prompt, stream, answer_steps, needle_steps, starts)


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_longbench() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for name in ("gov_report", "qmsum"):
        for row in read_jsonl(LONGBENCH_DIR / f"{name}.jsonl"):
            row = dict(row)
            row["dataset"] = name
            rows[row["_id"]] = row
    return rows


def train_episodes(tok: Tokenizer, spec_path: Path | None = None) -> list[Episode]:
    spec = json.loads(Path(spec_path or WORKSPACE / "data" / "train_spec.json").read_text())
    rows = load_longbench()
    return [build_episode(tok, rows[d["_id"]], d["needles"], d["ask_order"], d["name"]) for d in spec["docs"]]


# --------------------------------------------------------------------------- model


class QwenRunner:
    """Minimal float32 Qwen2 forward (dense prefill + teacher-forced decode)."""

    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        from safetensors.torch import load_file

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        cfg = json.loads((Path(model_dir) / "config.json").read_text())
        self.L = int(cfg["num_hidden_layers"])
        self.Hq = int(cfg["num_attention_heads"])
        self.Hkv = int(cfg["num_key_value_heads"])
        self.hidden = int(cfg["hidden_size"])
        self.D = self.hidden // self.Hq
        self.G = self.Hq // self.Hkv
        self.eps = float(cfg["rms_norm_eps"])
        self.scale = self.D ** -0.5
        sd = load_file(str(Path(model_dir) / "model.safetensors"), device="cpu")

        def w(name: str) -> torch.Tensor:
            return sd[name].to(torch.float32).to(self.device).contiguous()

        self.embed = w("model.embed_tokens.weight")
        self.final_norm = w("model.norm.weight")
        self.lm_head = w("lm_head.weight") if "lm_head.weight" in sd else self.embed
        self.layers = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            self.layers.append(
                {
                    "ln1": w(p + "input_layernorm.weight"),
                    "ln2": w(p + "post_attention_layernorm.weight"),
                    "wq": w(p + "self_attn.q_proj.weight"),
                    "bq": w(p + "self_attn.q_proj.bias"),
                    "wk": w(p + "self_attn.k_proj.weight"),
                    "bk": w(p + "self_attn.k_proj.bias"),
                    "wv": w(p + "self_attn.v_proj.weight"),
                    "bv": w(p + "self_attn.v_proj.bias"),
                    "wo": w(p + "self_attn.o_proj.weight"),
                    "wg": w(p + "mlp.gate_proj.weight"),
                    "wu": w(p + "mlp.up_proj.weight"),
                    "wd": w(p + "mlp.down_proj.weight"),
                }
            )
        del sd
        theta = float(cfg["rope_theta"])
        exps = torch.arange(0, self.D, 2, dtype=torch.int64).float() / self.D
        self.inv_freq = (1.0 / (theta ** exps)).to(self.device)

    # ---- pieces
    def _rope(self, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = pos.float()[:, None] * self.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()

    def _rot(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return weight * (x * torch.rsqrt(var + self.eps))

    def _qkv(self, lw: dict, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        n = h.shape[0]
        q = F.linear(h, lw["wq"], lw["bq"]).view(n, self.Hq, self.D).transpose(0, 1)
        k = F.linear(h, lw["wk"], lw["bk"]).view(n, self.Hkv, self.D).transpose(0, 1)
        v = F.linear(h, lw["wv"], lw["bv"]).view(n, self.Hkv, self.D).transpose(0, 1)
        q = q * cos + self._rot(q) * sin
        k = k * cos + self._rot(k) * sin
        return q, k, v  # [heads, n, D]

    def _mlp(self, lw: dict, x: torch.Tensor) -> torch.Tensor:
        h = self._norm(x, lw["ln2"])
        return F.linear(F.silu(F.linear(h, lw["wg"])) * F.linear(h, lw["wu"]), lw["wd"])

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self._norm(x, self.final_norm), self.lm_head)

    # ---- prefill
    @torch.no_grad()
    def prefill(self, ids: list[int], extra: int = 0, chunk: int = 512, return_last_logits: bool = False):
        """Dense causal prefill. Returns K, V caches [L, Hkv, len(ids)+extra, D] (post-RoPE keys)."""
        S = len(ids)
        x = self.embed[torch.tensor(ids, dtype=torch.long, device=self.device)]
        cos, sin = self._rope(torch.arange(S, device=self.device))
        K = torch.zeros(self.L, self.Hkv, S + extra, self.D, device=self.device)
        V = torch.zeros_like(K)
        for li, lw in enumerate(self.layers):
            q, k, v = self._qkv(lw, self._norm(x, lw["ln1"]), cos, sin)
            K[li, :, :S] = k
            V[li, :, :S] = v
            kx = k.repeat_interleave(self.G, dim=0)
            vx = v.repeat_interleave(self.G, dim=0)
            attn = torch.empty(S, self.hidden, device=self.device)
            for s0 in range(0, S, chunk):
                s1 = min(S, s0 + chunk)
                mask = torch.arange(s1, device=self.device)[None, :] <= torch.arange(s0, s1, device=self.device)[:, None]
                o = F.scaled_dot_product_attention(q[:, s0:s1], kx[:, :s1], vx[:, :s1], attn_mask=mask)
                attn[s0:s1] = o.transpose(0, 1).reshape(s1 - s0, self.hidden)
            del q, k, v, kx, vx
            x = x + F.linear(attn, lw["wo"])
            del attn
            for s0 in range(0, S, chunk):
                s1 = min(S, s0 + chunk)
                x[s0:s1] = x[s0:s1] + self._mlp(lw, x[s0:s1])
        if return_last_logits:
            return K, V, self.logits(x[-1:])[0]
        return K, V

    # ---- decode
    @torch.no_grad()
    def decode(self, K: torch.Tensor, V: torch.Tensor, S: int, stream: list[int], select=None,
               on_step=None, probe: torch.Tensor | None = None, recall_steps=None):
        """Teacher-forced decode of ``stream`` after a prompt of length ``S``.

        K, V: caches from :meth:`prefill` with room for ``len(stream)`` extra
        positions (positions >= S are overwritten).
        select(layer, step, q[Hq, D]) -> list (one per KV head) of LongTensors
        of prompt-token indices to attend to; ``None`` means full attention.
        Every generated token (positions S .. S+step) is always attended.
        on_step(step, logits[V], recall_or_None) is called after every step;
        recall (mean full-attention mass on the attended tokens) is computed
        for sparse runs at the steps in ``recall_steps`` (all steps if None).
        probe: optional LongTensor of prompt indices; returns the mean dense
        attention mass on probe ∪ generated tokens per (layer, kv head).
        """
        M = len(stream)
        toks = torch.tensor(stream, dtype=torch.long, device=self.device)
        cos_all, sin_all = self._rope(torch.arange(S, S + M, device=self.device))
        probe_mass = torch.zeros(self.L, self.Hkv, device=self.device) if probe is not None else None
        for t in range(M):
            pos = S + t
            x = self.embed[toks[t : t + 1]]
            cos, sin = cos_all[t : t + 1], sin_all[t : t + 1]
            recall_sum = torch.zeros((), device=self.device)
            want_recall = select is not None and (recall_steps is None or t in recall_steps)
            for li, lw in enumerate(self.layers):
                q, k, v = self._qkv(lw, self._norm(x, lw["ln1"]), cos, sin)
                q = q[:, 0]  # [Hq, D]
                K[li, :, pos] = k[:, 0]
                V[li, :, pos] = v[:, 0]
                qg = q.view(self.Hkv, self.G, self.D)
                if select is None:
                    scores = torch.einsum("hgd,hnd->hgn", qg, K[li, :, : pos + 1]) * self.scale
                    p = torch.softmax(scores, dim=-1)
                    o = torch.einsum("hgn,hnd->hgd", p, V[li, :, : pos + 1])
                    if probe is not None:
                        probe_mass[li] += p[:, :, probe].sum(-1).mean(-1) + p[:, :, S:].sum(-1).mean(-1)
                else:
                    idx_list = select(li, t, q)
                    o = torch.empty(self.Hkv, self.G, self.D, device=self.device)
                    if want_recall:
                        full = torch.einsum("hgd,hnd->hgn", qg, K[li, :, : pos + 1]) * self.scale
                        pfull = torch.softmax(full, dim=-1)
                        tail_mass = pfull[:, :, S:].sum(-1)  # [Hkv, G]
                    for g in range(self.Hkv):
                        idx = idx_list[g]
                        kk = torch.cat([K[li, g, idx], K[li, g, S : pos + 1]], dim=0)
                        vv = torch.cat([V[li, g, idx], V[li, g, S : pos + 1]], dim=0)
                        pg = torch.softmax((qg[g] @ kk.T) * self.scale, dim=-1)
                        o[g] = pg @ vv
                        if want_recall:
                            recall_sum = recall_sum + (pfull[g][:, idx].sum(-1) + tail_mass[g]).mean()
                x = x + F.linear(o.reshape(1, self.hidden), lw["wo"])
                x = x + self._mlp(lw, x)
            logits = self.logits(x)[0]
            if on_step is not None:
                on_step(t, logits, float(recall_sum) / (self.L * self.Hkv) if want_recall else None)
        if probe_mass is not None:
            return (probe_mass / M).cpu()
        return None
