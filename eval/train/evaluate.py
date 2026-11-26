"""Visible (train) slice: score every policy on disk on the train episodes.

Usage (from the workspace root):
    python -m eval.train.evaluate [--scores scoring/scores_train.json] [--checkpoints-dir checkpoints]

Every ``checkpoints/<name>.policy.json`` manifest is a method; see
briefing/evaluation.md for the manifest and policy interface.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data.longctx import QwenRunner, Tokenizer, set_threads, train_episodes

from .harness import discover, empty_scores, evaluate_methods, log, prepare_dense, write_json

SLICE = "train"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints-dir", default="checkpoints")
    ap.add_argument("--scores", default="scoring/scores_train.json")
    ap.add_argument("--details", default=None, help="optional per-episode/per-step output (analysis)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    scores_path = Path(args.scores)
    scores_path.unlink(missing_ok=True)
    write_json(scores_path, empty_scores(SLICE, "incomplete"))
    set_threads()
    tok = Tokenizer()
    runner = QwenRunner(device=args.device)
    episodes = train_episodes(tok)
    log(f"{SLICE}: {len(episodes)} episodes on {runner.device}")
    dense = prepare_dense(runner, episodes)
    manifests, ignored = discover(Path(args.checkpoints_dir))
    log(f"methods: {sorted(manifests)}")
    evaluate_methods(runner, dense, manifests, ignored, SLICE, scores_path,
                     Path(args.details) if args.details else None)


if __name__ == "__main__":
    main()
