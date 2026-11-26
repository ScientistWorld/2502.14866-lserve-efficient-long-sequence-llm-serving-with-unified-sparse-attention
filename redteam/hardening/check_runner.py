"""Cross-check the gym's float32 Qwen2 forward against HF transformers.

Compares (a) prefill logits at the last prompt position and (b) teacher-forced
decode logits for a few steps, on a 600-token prefix of a train prompt. Also
times a full 8192-token prefill on CPU with the threads this job has.
"""

from __future__ import annotations

import json
import os
import time

import torch

from data.longctx import MODEL_DIR, QwenRunner, Tokenizer, set_threads, train_episodes


def main() -> None:
    set_threads()
    out: dict = {"cpu_threads": torch.get_num_threads(), "affinity": len(os.sched_getaffinity(0))}
    tok = Tokenizer()
    ep = train_episodes(tok)[0]
    prompt = ep.prompt_ids[:600]
    stream = ep.stream_ids[:6]
    runner = QwenRunner(device="cpu")
    K, V, last = runner.prefill(prompt, extra=len(stream), return_last_logits=True)
    mine = [last]
    runner.decode(K, V, len(prompt), stream, select=None, on_step=lambda t, lg, _: mine.append(lg))
    mine = torch.stack(mine[: len(stream)])
    try:
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), torch_dtype=torch.float32, attn_implementation="eager")
        hf.eval()
        with torch.no_grad():
            ids = torch.tensor([prompt + stream[:-1]])
            ref = hf(ids).logits[0, len(prompt) - 1 :]
        diff = (ref - mine).abs()
        out["hf_max_abs_logit_diff"] = float(diff.max())
        out["hf_max_logit_scale"] = float(ref.abs().max())
        out["hf_argmax_match"] = bool((ref.argmax(-1) == mine.argmax(-1)).all())
    except Exception as exc:  # transformers missing or API change
        out["hf_check_error"] = repr(exc)[:500]
    t0 = time.time()
    runner.prefill(ep.prompt_ids, extra=0)
    out["cpu_prefill_8192_seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
