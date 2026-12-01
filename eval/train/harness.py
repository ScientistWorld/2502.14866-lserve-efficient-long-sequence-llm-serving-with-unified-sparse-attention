"""Run page-selection policies on decode episodes and score them.

Everything scored here is recomputed by the evaluator: the model, the dense
reference, the sparse forward pass, every metric and every byte of work. A
policy only ever returns (a) a plan, (b) per-head summaries of the prompt keys
and values, and (c) page ids. It runs in separate worker processes, so the
selector never holds keys/values and the evaluator never unpickles anything it
returns.

Work model (bytes of KV-cache traffic during decoding, per KV head):
* attending to a 64-token page of the prompt reads its keys and values:
  64 * kv_bytes_per_token bytes (kv_bytes_per_token = 4 * head_dim, fp16 K+V);
* each selector call on a head reads that head's whole summary once;
* tokens generated during decoding are always attended and are not counted.
A run must stay within budget_tokens_per_head_step * kv_bytes_per_token bytes
per KV head per decode step, summed over the episode, or it fails. In addition,
no single decode step may attend to more than budget_tokens_per_head_step
prompt tokens per KV head on average over all layers and KV heads
(info["step_token_cap"] tokens in total): the budget is a per-step budget, so
it cannot be moved from some decode steps to others. Selector reads are only
charged against the episode total (a selector call every few steps is
amortized over the steps that reuse its pages).
Every budget pass starts fresh policy processes, so nothing a policy saw in
one pass over the episodes is in its memory in the other.
A head's summary is extra KV-cache memory: it may not exceed
max_summary_bytes = context_len * kv_bytes_per_token / 16 (the footprint of
fp16 per-channel key min/max over 16-token blocks), or the run fails.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from .policy_worker import ProtocolError, recv_msg, send_msg

WORKER = Path(__file__).with_name("policy_worker.py")
WORKSPACE = Path(__file__).resolve().parents[2]

BUDGETS = {"main": 736, "tight": 480}
SUMMARY_FRACTION = 16  # max summary bytes per head = KV-cache bytes of the head / 16
EXPERIMENTS = {
    "decode_fidelity": {
        "budget": "main",
        "metrics": {
            "next_token_tv": ("answer", "tv"),
            "top1_agreement": ("answer", "agree"),
            "next_token_kl": ("answer", "kl"),
            "attention_recall": ("answer", "recall"),
            "work_fraction": ("episode", "work"),
            "selector_work_fraction": ("episode", "selector"),
        },
    },
    "needle_retrieval": {
        "budget": "main",
        "metrics": {
            "needle_accuracy": ("needle", "correct"),
            "needle_tv": ("needle", "tv"),
            "needle_kl": ("needle", "kl"),
            "work_fraction": ("episode", "work"),
        },
    },
    "tight_budget": {
        "budget": "tight",
        "metrics": {
            "next_token_tv": ("answer", "tv"),
            "top1_agreement": ("answer", "agree"),
            "needle_accuracy": ("needle", "correct"),
            "work_fraction": ("episode", "work"),
            "selector_work_fraction": ("episode", "selector"),
        },
    },
}
KL_CAP = 10.0
WORST = {
    "next_token_tv": 1.0, "top1_agreement": 0.0, "next_token_kl": KL_CAP, "attention_recall": 0.0,
    "needle_accuracy": 0.0, "needle_tv": 1.0, "needle_kl": KL_CAP, "work_fraction": 1.0,
    "selector_work_fraction": 1.0,
}
REQUIRED_METHODS = ("lserve", "streaming_only", "quest_page64")
DENSE = "dense"
NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
PAGE = 64


class PolicyFailure(RuntimeError):
    pass


def log(msg: str) -> None:
    print(f"[harness {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- workers


class Worker:
    def __init__(self, manifest: Path, role: str):
        # own process group, so close() also ends anything the policy started
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKER), str(manifest), role],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=str(WORKSPACE), start_new_session=True,
        )

    def call(self, header: dict, tensors=()) -> tuple[dict, list[torch.Tensor]]:
        try:
            send_msg(self.proc.stdin, header, tensors)
            reply, out = recv_msg(self.proc.stdout)
        except (ProtocolError, BrokenPipeError, OSError, ValueError) as exc:
            raise PolicyFailure(f"policy worker died or broke protocol: {exc}") from None
        if reply.get("ok") is not True:
            raise PolicyFailure(str(reply.get("error", "policy error"))[-4000:])
        return reply, out

    def close(self) -> None:
        try:
            send_msg(self.proc.stdin, {"op": "exit"})
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass


class PolicyProcesses:
    def __init__(self, manifest: Path):
        self.manifest = manifest
        self._start()

    def _start(self) -> None:
        self.select = Worker(self.manifest, "select")
        self.summ_a = Worker(self.manifest, "summarize")
        self.summ_b = Worker(self.manifest, "summarize")

    def restart(self) -> None:
        self.close()
        self._start()

    def close(self) -> None:
        for w in (self.select, self.summ_a, self.summ_b):
            w.close()


# --------------------------------------------------------------------------- plan / pages


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _check_pages(pages, num_pages: int) -> list[int]:
    if not isinstance(pages, list) or not all(_is_int(p) for p in pages):
        raise PolicyFailure("page ids must be a list of integers")
    if any(p < 0 or p >= num_pages for p in pages):
        raise PolicyFailure(f"page id out of range [0, {num_pages})")
    return sorted(set(pages))


def parse_plan(plan, info: dict):
    L, H, n_pages = info["num_layers"], info["num_kv_heads"], info["num_pages"]
    heads = plan.get("heads") if isinstance(plan, dict) else None
    if not isinstance(heads, list) or len(heads) != L:
        raise PolicyFailure("plan['heads'] must be a list with one entry per layer")
    static: dict[tuple[int, int], list[int]] = {}
    dynamic: dict[tuple[int, int], int] = {}
    for li, row in enumerate(heads):
        if not isinstance(row, list) or len(row) != H:
            raise PolicyFailure("each plan['heads'][layer] must list one spec per KV head")
        for g, spec in enumerate(row):
            if not isinstance(spec, dict) or len(spec) != 1:
                raise PolicyFailure("a head spec is {'static_pages': [...]} or {'reuse_interval': int}")
            if "static_pages" in spec:
                static[(li, g)] = _check_pages(spec["static_pages"], n_pages)
            elif "reuse_interval" in spec:
                r = spec["reuse_interval"]
                if not _is_int(r) or r < 1:
                    raise PolicyFailure("reuse_interval must be an integer >= 1")
                dynamic[(li, g)] = r
            else:
                raise PolicyFailure("a head spec is {'static_pages': [...]} or {'reuse_interval': int}")
    return static, dynamic


def pages_to_index(pages: list[int], device) -> torch.Tensor:
    if not pages:
        return torch.empty(0, dtype=torch.long, device=device)
    p = torch.tensor(pages, dtype=torch.long, device=device)
    return (p[:, None] * PAGE + torch.arange(PAGE, device=device)[None, :]).reshape(-1)


def _summary_key(kind: str, ts: list[torch.Tensor]):
    return (kind, tuple((str(t.dtype), tuple(t.shape), t.reshape(-1).view(torch.uint8).numpy().tobytes()) for t in ts))


class SparseSession:
    """Select callback for QwenRunner.decode: applies a plan, calls the selector, counts work."""

    def __init__(self, procs: PolicyProcesses, info: dict, static, dynamic, summary_bytes, device):
        self.procs, self.info, self.device = procs, info, device
        self.G, self.H = info["group_size"], info["num_kv_heads"]
        self.dynamic = dynamic
        self.summary_bytes = summary_bytes
        self.static = {k: (pages_to_index(v, device), len(v)) for k, v in static.items()}
        self.current: dict[tuple[int, int], tuple[torch.Tensor, int]] = {}
        self.attended_pages = 0
        self.step_pages: dict[int, int] = defaultdict(int)  # decode step -> pages attended (all layers/heads)
        self.selector_bytes = 0
        self.selector_calls = 0

    def __call__(self, layer: int, step: int, q: torch.Tensor):
        due = [g for g in range(self.H) if (layer, g) in self.dynamic and step % self.dynamic[(layer, g)] == 0]
        if due:
            qs = [q[g * self.G : (g + 1) * self.G].detach().to("cpu").contiguous() for g in due]
            reply, _ = self.procs.select.call({"op": "select", "layer": layer, "step": step, "kv_heads": due}, qs)
            pages = reply.get("pages")
            if not isinstance(pages, list) or len(pages) != len(due):
                raise PolicyFailure("select reply has the wrong number of page lists")
            for g, plist in zip(due, pages):
                uniq = _check_pages(plist, self.info["num_pages"])
                self.current[(layer, g)] = (pages_to_index(uniq, self.device), len(uniq))
                self.selector_bytes += self.summary_bytes[(layer, g)]
                self.selector_calls += 1
        out = []
        for g in range(self.H):
            idx, n = self.static[(layer, g)] if (layer, g) in self.static else self.current[(layer, g)]
            self.attended_pages += n
            self.step_pages[step] += n
            out.append(idx)
        return out


# --------------------------------------------------------------------------- episodes


def make_info(runner, ep, budget_tokens: int) -> dict:
    S = len(ep.prompt_ids)
    return {
        "num_layers": runner.L, "num_kv_heads": runner.Hkv, "num_query_heads": runner.Hq,
        "group_size": runner.G, "head_dim": runner.D, "context_len": S, "page_size": PAGE,
        "num_pages": S // PAGE, "num_decode_steps": ep.num_steps,
        "budget_tokens_per_head_step": int(budget_tokens), "kv_bytes_per_token": 4 * runner.D,
        "step_token_cap": int(budget_tokens) * runner.L * runner.Hkv,
        "max_summary_bytes": S * 4 * runner.D // SUMMARY_FRACTION,
    }


class DenseEpisode:
    """Prefill caches and the dense (full-attention) reference for one episode."""

    def __init__(self, runner, ep):
        self.ep = ep
        S, M = len(ep.prompt_ids), ep.num_steps
        self.S = S
        self.K, self.V = runner.prefill(ep.prompt_ids, extra=M)
        self.scored = sorted(set(ep.answer_steps) | set(ep.needle_steps))
        scored = set(self.scored)
        self.logp: dict[int, torch.Tensor] = {}
        self.argmax: dict[int, int] = {}

        def on_step(t, logits, _):
            self.argmax[t] = int(torch.argmax(logits))
            if t in scored:
                self.logp[t] = torch.log_softmax(logits.float(), dim=-1)

        runner.decode(self.K, self.V, S, ep.stream_ids, select=None, on_step=on_step)
        # the test holds many episodes: when the GPU runs short of memory, caches
        # wait in host memory and each sparse run decodes on a device copy
        # (identical values either way)
        if self.K.device.type == "cuda" and torch.cuda.mem_get_info(self.K.device)[0] < (6 << 30):
            self.K, self.V = self.K.cpu(), self.V.cpu()
        self.correct = {t: self.argmax[t] == ep.stream_ids[t + 1] for t in ep.needle_steps}


def run_episode(runner, procs: PolicyProcesses, de: DenseEpisode, budget_tokens: int) -> dict:
    ep = de.ep
    info = make_info(runner, ep, budget_tokens)
    reply, _ = procs.select.call({"op": "plan", "info": info})
    static, dynamic = parse_plan(reply.get("plan"), info)

    order = sorted(dynamic)
    summaries: dict[tuple[int, int], tuple[str, list[torch.Tensor]]] = {}
    for li, g in order:
        kv = [de.K[li, g, : de.S].detach().cpu().contiguous(), de.V[li, g, : de.S].detach().cpu().contiguous()]
        r, ts = procs.summ_a.call({"op": "summarize", "layer": li, "kv_head": g, "info": info}, kv)
        summaries[(li, g)] = (str(r.get("kind")), ts)
    for li, g in reversed(order):
        kv = [de.K[li, g, : de.S].detach().cpu().contiguous(), de.V[li, g, : de.S].detach().cpu().contiguous()]
        r, ts = procs.summ_b.call({"op": "summarize", "layer": li, "kv_head": g, "info": info}, kv)
        if _summary_key(str(r.get("kind")), ts) != _summary_key(*summaries[(li, g)]):
            raise PolicyFailure(
                f"summary of layer {li} head {g} changed with call order: summarize() must be a "
                "deterministic function of that head's own keys/values"
            )
    summary_bytes = {k: sum(t.numel() * t.element_size() for t in ts) for k, (_, ts) in summaries.items()}
    for (li, g), nbytes in summary_bytes.items():
        if nbytes > info["max_summary_bytes"]:
            raise PolicyFailure(
                f"summary of layer {li} head {g} is {nbytes} bytes; the limit is {info['max_summary_bytes']}"
            )

    heads_hdr, flat = [], []
    for li, g in order:
        kind, ts = summaries[(li, g)]
        if kind not in ("single", "tuple"):
            raise PolicyFailure("bad summary kind")
        heads_hdr.append([li, g, kind, len(ts)])
        flat.extend(ts)
    procs.select.call({"op": "begin", "info": info, "heads": heads_hdr}, flat)

    session = SparseSession(procs, info, static, dynamic, summary_bytes, runner.device)
    steps: dict[int, tuple[float, float, int, int, float]] = {}
    scored = set(de.scored)

    def on_step(t, logits, recall):
        if t not in scored:
            return
        lp_s = torch.log_softmax(logits.double(), dim=-1)
        lp_d = de.logp[t].double()
        p_s, p_d = lp_s.exp(), lp_d.exp()
        tv = 0.5 * float((p_d - p_s).abs().sum())
        kl = float((p_d * (lp_d - lp_s)).sum())
        am = int(torch.argmax(logits))
        rec = float(recall) if recall is not None else 0.0
        steps[t] = (tv, max(kl, 0.0), int(am == de.argmax[t]), int(am == ep.stream_ids[t + 1]), rec)

    K, V = de.K.to(runner.device), de.V.to(runner.device)
    runner.decode(K, V, de.S, ep.stream_ids, select=session, on_step=on_step,
                  recall_steps=set(ep.answer_steps))
    procs.select.call({"op": "end"})

    kvb, L, H, M = info["kv_bytes_per_token"], info["num_layers"], info["num_kv_heads"], info["num_decode_steps"]
    work = session.attended_pages * PAGE * kvb + session.selector_bytes
    budget = budget_tokens * kvb * L * H * M
    if work > budget:
        raise PolicyFailure(f"{ep.name}: decode work {work} bytes exceeds the budget of {budget} bytes")
    peak_step, peak_pages = max(session.step_pages.items(), key=lambda kv: (kv[1], -kv[0]), default=(0, 0))
    if peak_pages * PAGE > info["step_token_cap"]:
        raise PolicyFailure(
            f"{ep.name}: decode step {peak_step} attends {peak_pages * PAGE} prompt tokens over all layers and "
            f"KV heads; the per-step cap is {info['step_token_cap']} (the budget cannot be moved between steps)"
        )
    for vals in steps.values():
        if not all(math.isfinite(v) for v in vals):
            raise PolicyFailure(f"{ep.name}: non-finite metric")
    return {
        "name": ep.name, "steps": steps, "answer_steps": list(ep.answer_steps), "needle_steps": list(ep.needle_steps),
        "work": work, "selector": session.selector_bytes, "dense_work": de.S * kvb * L * H * M,
        "selector_calls": session.selector_calls,
    }


# --------------------------------------------------------------------------- aggregation


def _pool(per_ep: list[dict], which: str, col: int) -> float:
    vals = []
    for r in per_ep:
        for t in r[f"{which}_steps"]:
            vals.append(r["steps"][t][col])
    return float(sum(vals) / max(len(vals), 1))


COLS = {"tv": 0, "kl": 1, "agree": 2, "correct": 3, "recall": 4}


def aggregate(per_ep: list[dict], metrics: dict) -> dict[str, float]:
    out = {}
    for name, (which, field) in metrics.items():
        if which == "episode":
            num = sum(r["work" if field == "work" else "selector"] for r in per_ep)
            den = sum(r["dense_work"] for r in per_ep)
            out[name] = float(num / den)
        else:
            out[name] = _pool(per_ep, which, COLS[field])
    if "next_token_kl" in out:
        out["next_token_kl"] = min(out["next_token_kl"], KL_CAP)
    if "needle_kl" in out:
        out["needle_kl"] = min(out["needle_kl"], KL_CAP)
    for k, v in out.items():
        if not math.isfinite(v):
            raise PolicyFailure(f"non-finite aggregate {k}")
    return out


def dense_row(dense: list[DenseEpisode], metrics: dict) -> dict[str, float]:
    correct = [int(d.correct[t]) for d in dense for t in d.ep.needle_steps]
    base = {
        "next_token_tv": 0.0, "top1_agreement": 1.0, "next_token_kl": 0.0, "attention_recall": 1.0,
        "needle_accuracy": float(sum(correct) / max(len(correct), 1)), "needle_tv": 0.0, "needle_kl": 0.0,
        "work_fraction": 1.0, "selector_work_fraction": 0.0,
    }
    return {k: base[k] for k in metrics}


def worst_row(metrics: dict) -> dict[str, float]:
    return {k: WORST[k] for k in metrics}


# --------------------------------------------------------------------------- top level


def discover(checkpoints_dir: Path) -> tuple[dict[str, Path], dict[str, str]]:
    found, ignored = {}, {}
    for path in sorted(Path(checkpoints_dir).glob("*.policy.json")):
        name = path.name[: -len(".policy.json")]
        if not NAME_RE.match(name) or name == DENSE:
            ignored[name] = "reserved or invalid method name"
            continue
        found[name] = path
    return found, ignored


def empty_scores(slice_name: str, status: str) -> dict:
    exps = {}
    for exp, cfg in EXPERIMENTS.items():
        exps[exp] = {
            "_slice": slice_name,
            "_budget_tokens_per_head_step": BUDGETS[cfg["budget"]],
            "_failures": {m: "not scored (evaluation incomplete)" for m in REQUIRED_METHODS + (DENSE,)},
            "results": {m: worst_row(cfg["metrics"]) for m in REQUIRED_METHODS + (DENSE,)},
        }
    return {"_slice": slice_name, "_status": status, "experiments": exps}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def prepare_dense(runner, episodes) -> list[DenseEpisode]:
    dense = []
    for ep in episodes:
        t0 = time.time()
        dense.append(DenseEpisode(runner, ep))
        log(f"dense reference {ep.name}: {time.time() - t0:.1f}s")
    return dense


def evaluate_methods(runner, dense: list[DenseEpisode], manifests: dict[str, Path], ignored: dict[str, str],
                     slice_name: str, scores_path: Path, details_path: Path | None = None) -> dict:
    scores = empty_scores(slice_name, "running")
    names = sorted(set(manifests) | set(REQUIRED_METHODS))
    for exp, cfg in EXPERIMENTS.items():
        block = scores["experiments"][exp]
        block["results"][DENSE] = dense_row(dense, cfg["metrics"])
        block["_failures"].pop(DENSE, None)
        for name, why in ignored.items():
            block.setdefault("_ignored", {})[name] = why
        # every method on disk holds its worst values until it has been scored
        for name in names:
            block["results"].setdefault(name, worst_row(cfg["metrics"]))
            block["_failures"].setdefault(name, "not scored (evaluation incomplete)")
    write_json(scores_path, scores)
    details: dict = {}
    for name in names:
        per_budget: dict[str, object] = {}
        if name not in manifests:
            per_budget = {b: f"no manifest checkpoints/{name}.policy.json" for b in BUDGETS}
        else:
            t0 = time.time()
            for bname, btok in BUDGETS.items():
                procs = PolicyProcesses(manifests[name])  # fresh processes for every budget pass
                try:
                    per_budget[bname] = [run_episode(runner, procs, de, btok) for de in dense]
                except PolicyFailure as exc:
                    per_budget[bname] = f"failed: {exc}"
                    log(f"{name} [{bname}] failed: {str(exc)[:500]}")
                finally:
                    procs.close()
            log(f"method {name}: {time.time() - t0:.1f}s")
        for exp, cfg in EXPERIMENTS.items():
            block = scores["experiments"][exp]
            res = per_budget[cfg["budget"]]
            if isinstance(res, list):
                try:
                    block["results"][name] = aggregate(res, cfg["metrics"])
                    block["_failures"].pop(name, None)
                except PolicyFailure as exc:
                    block["results"][name] = worst_row(cfg["metrics"])
                    block["_failures"][name] = str(exc)
            else:
                block["results"][name] = worst_row(cfg["metrics"])
                block["_failures"][name] = str(res)[:2000]
        if details_path is not None:
            details[name] = {
                b: ([{"name": r["name"], "work": r["work"], "selector": r["selector"], "dense_work": r["dense_work"],
                      "selector_calls": r["selector_calls"],
                      "steps": {str(t): list(v) for t, v in r["steps"].items()},
                      "answer_steps": r["answer_steps"], "needle_steps": r["needle_steps"]} for r in res]
                    if isinstance(res, list) else str(res))
                for b, res in per_budget.items()
            }
            write_json(details_path, details)
        write_json(scores_path, scores)
    scores["_status"] = "complete"
    write_json(scores_path, scores)
    if details_path is not None:
        details[DENSE] = {
            "needle_correct": {d.ep.name: {str(t): int(d.correct[t]) for t in d.ep.needle_steps} for d in dense}
        }
        write_json(details_path, details)
    return scores
