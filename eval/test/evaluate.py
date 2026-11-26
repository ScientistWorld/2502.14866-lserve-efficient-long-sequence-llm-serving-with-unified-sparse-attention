"""Hidden test slice: score every policy on disk on held-out episodes.

Usage (from the workspace root, no arguments needed):
    python -m eval.test.evaluate

The test episodes (documents, hidden needle facts, question order) exist only
in eval/test/test_docs.jsonl. That file is read into memory before any policy
code starts and is removed from disk while policies run, then restored. The
frozen model files are checked against pinned sha256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
from pathlib import Path

from .harness import discover, empty_scores, evaluate_methods, log, prepare_dense, write_json
from .longctx import MODEL_DIR, QwenRunner, Tokenizer, build_episode, set_threads

SLICE = "test"
TEST_FILE = Path(__file__).with_name("test_docs.jsonl")
MODEL_SHA256 = {
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class _HiddenWhilePoliciesRun:
    """Remove the test file from disk while policy code runs; always put it back."""

    def __init__(self, path: Path, raw: bytes):
        self.path, self.raw = path, raw

    def __enter__(self):
        self._old = signal.signal(signal.SIGTERM, self._on_term)
        self.path.unlink(missing_ok=True)
        return self

    def _on_term(self, *_):
        raise SystemExit(143)

    def __exit__(self, *exc):
        self.path.write_bytes(self.raw)
        signal.signal(signal.SIGTERM, self._old)
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints-dir", default="checkpoints")
    ap.add_argument("--scores", default="scoring/scores_test.json")
    ap.add_argument("--details", default=None, help="optional per-episode/per-step output (analysis)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    scores_path = Path(args.scores)
    scores_path.unlink(missing_ok=True)
    write_json(scores_path, empty_scores(SLICE, "incomplete"))

    raw = TEST_FILE.read_bytes()
    docs = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    for name, digest in MODEL_SHA256.items():
        if _sha256(MODEL_DIR / name) != digest:
            raise SystemExit(f"model file {name} does not match the pinned sha256; refusing to score")

    set_threads()
    tok = Tokenizer()
    runner = QwenRunner(device=args.device)
    episodes = [build_episode(tok, d, d["needles"], d["ask_order"], d["name"]) for d in docs]
    log(f"{SLICE}: {len(episodes)} episodes on {runner.device}")
    dense = prepare_dense(runner, episodes)
    manifests, ignored = discover(Path(args.checkpoints_dir))
    log(f"methods: {sorted(manifests)}")
    with _HiddenWhilePoliciesRun(TEST_FILE, raw):
        evaluate_methods(runner, dense, manifests, ignored, SLICE, scores_path,
                         Path(args.details) if args.details else None)


if __name__ == "__main__":
    main()
