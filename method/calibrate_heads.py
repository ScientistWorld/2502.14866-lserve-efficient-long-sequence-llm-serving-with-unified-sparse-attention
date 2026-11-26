"""Offline head classification for LServe's static sparsity (Section 3.3).

The paper takes per-head gate values from DuoAttention's optimization-based
identification and makes the heads with gates below a quantile threshold
streaming heads. DuoAttention gates are not available for this model, so the
gate of a KV head is calibrated on the visible (train) episodes as the dense
attention mass it places *outside* the streaming pattern (sink page + local
pages + generated tokens), averaged over decode steps, layers' query heads in
the group, and episodes: heads that already attend almost only to sink/local
tokens get low gates and become streaming heads.

Writes method/lserve_head_gates.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.longctx import CONTEXT_LEN, PAGE_SIZE, QwenRunner, Tokenizer, set_threads, train_episodes

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "method" / "lserve_head_gates.json"))
    ap.add_argument("--sink-pages", type=int, default=1)
    ap.add_argument("--local-pages", type=int, default=4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    set_threads()
    tok = Tokenizer()
    runner = QwenRunner(device=a.device)
    episodes = train_episodes(tok)
    n_pages = CONTEXT_LEN // PAGE_SIZE
    pages = sorted(set(range(a.sink_pages)) | set(range(n_pages - a.local_pages, n_pages)))
    probe = (torch.tensor(pages)[:, None] * PAGE_SIZE + torch.arange(PAGE_SIZE)[None, :]).reshape(-1).to(runner.device)
    total = torch.zeros(runner.L, runner.Hkv)
    for ep in episodes:
        K, V = runner.prefill(ep.prompt_ids, extra=ep.num_steps)
        total += runner.decode(K, V, len(ep.prompt_ids), ep.stream_ids, select=None, probe=probe)
        print(f"calibrated on {ep.name}", flush=True)
    mass = total / len(episodes)
    gates = (1.0 - mass).clamp(0.0, 1.0)
    Path(a.output).write_text(json.dumps({
        "definition": "gate = 1 - mean dense attention mass on the streaming pattern "
                      "(sink pages + local pages + generated tokens), train episodes",
        "streaming_pattern_pages": pages,
        "episodes": [ep.name for ep in episodes],
        "gates": [[round(float(x), 6) for x in row] for row in gates],
    }, indent=1) + "\n")
    print(json.dumps({"gates_min": float(gates.min()), "gates_median": float(gates.median()),
                      "gates_max": float(gates.max())}))


if __name__ == "__main__":
    main()
