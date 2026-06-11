from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from eval.train.evaluate import (
    _anchor_page_recall,
    _derived_sparse_tokens,
    _method_name_from_path,
    _output_metrics,
    _reuse_indices,
    _tail_indices,
    _scale_count,
)


def _query_indices(query_len: int) -> torch.Tensor:
    if query_len <= 0:
        raise ValueError("artifact has no query positions")
    return torch.arange(0, query_len, dtype=torch.long)


def score_artifact(path: str | Path) -> dict[str, float]:
    artifact = torch.load(path, map_location="cpu")
    predicted_full = artifact["sparse_output"].float()
    reference_full = artifact["dense_reference"].float()
    if predicted_full.shape != reference_full.shape:
        raise ValueError(
            f"{path}: sparse_output and dense_reference shapes differ: "
            f"{tuple(predicted_full.shape)} vs {tuple(reference_full.shape)}"
        )

    query_len = int(predicted_full.shape[2])
    indices = _query_indices(query_len)
    stats = artifact.get("stats", {})
    dense_tokens = _scale_count(stats.get("dense_attention_tokens", 0.0), 1.0)
    sparse_tokens = _scale_count(stats.get("sparse_attention_tokens", 0.0), 1.0)
    if dense_tokens > 0.0:
        reduction = 1.0 - sparse_tokens / dense_tokens
    else:
        reduction = float(stats.get("attention_token_reduction", 0.0))

    result = _output_metrics(predicted_full, reference_full, indices)
    result.update(_output_metrics(predicted_full, reference_full, _tail_indices(indices, query_len), prefix="tail_"))
    reuse_positions = _reuse_indices(indices, artifact)
    result.update(_output_metrics(predicted_full, reference_full, reuse_positions, prefix="reuse_"))

    selector_calls = _scale_count(stats.get("selector_calls", 0.0), 1.0)
    result.update(
        {
            "attention_token_reduction": float(reduction),
            "sparse_attention_tokens": float(sparse_tokens),
            "dense_attention_tokens": float(dense_tokens),
            "selector_calls": selector_calls,
            "selector_call_rate": float(selector_calls / max(float(indices.numel()), 1.0)),
        }
    )

    derived_sparse_tokens = _derived_sparse_tokens(artifact, indices)
    if derived_sparse_tokens is not None and dense_tokens > 0.0:
        result["trace_attention_token_reduction"] = float(1.0 - derived_sparse_tokens / dense_tokens)
        result["token_count_consistency_error"] = float(abs(sparse_tokens - derived_sparse_tokens) / dense_tokens)
    else:
        result["trace_attention_token_reduction"] = float(reduction)
        result["token_count_consistency_error"] = 0.0

    page_recall = _anchor_page_recall(artifact, indices)
    if page_recall is not None:
        result["anchor_page_recall"] = page_recall
    distant_recall = _anchor_page_recall(artifact, indices, distant_only=True)
    if distant_recall is not None:
        result["distant_anchor_page_recall"] = distant_recall
    reuse_recall = _anchor_page_recall(artifact, reuse_positions)
    if reuse_recall is not None:
        result["reuse_anchor_page_recall"] = reuse_recall
    return result


def _experiment_from_path(path: Path, artifact: dict | None = None) -> str:
    name = path.stem
    if "reuse" in name:
        return "selector_reuse_efficiency"
    if "8k" in name:
        return "attention_fidelity_efficiency_8k"

    dense_tokens = None
    if artifact is not None:
        dense_tokens = artifact.get("stats", {}).get("dense_attention_tokens")
    try:
        if dense_tokens is not None and float(dense_tokens) >= 2_000_000:
            return "attention_fidelity_efficiency_8k"
    except (TypeError, ValueError):
        pass
    return "attention_fidelity_efficiency"


def _discover_artifacts(checkpoints_dir: Path) -> dict[str, dict[str, Path]]:
    experiments: dict[str, dict[str, Path]] = {}
    for path in sorted(checkpoints_dir.glob("*.pt")):
        try:
            artifact = torch.load(path, map_location="cpu")
        except Exception as exc:  # pragma: no cover - defensive for unrelated checkpoints
            raise RuntimeError(f"could not read checkpoint artifact {path}") from exc
        if "sparse_output" not in artifact or "dense_reference" not in artifact:
            continue
        experiment = _experiment_from_path(path, artifact)
        method_name = str(artifact.get("score_name") or artifact.get("method_name") or _method_name_from_path(path))
        experiments.setdefault(experiment, {})[method_name] = path
    return experiments


def _explicit_artifacts(args: argparse.Namespace) -> dict[str, dict[str, Path]]:
    methods: dict[str, Path] = {}
    if args.dense and Path(args.dense).exists():
        dense_path = Path(args.dense)
        methods[args.dense_name or _method_name_from_path(dense_path)] = dense_path
    if args.lserve and Path(args.lserve).exists():
        lserve_path = Path(args.lserve)
        methods[args.lserve_name or _method_name_from_path(lserve_path)] = lserve_path
    return {args.experiment: methods} if methods else {}


def _load_scores(path: Path, append: bool) -> dict:
    if append and path.exists():
        return json.loads(path.read_text())
    return {"experiments": {}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="attention_fidelity_efficiency")
    parser.add_argument("--lserve", default="")
    parser.add_argument("--lserve-name", default=None)
    parser.add_argument("--dense", default="")
    parser.add_argument("--dense-name", default=None)
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    args = parser.parse_args()

    scores_path = Path(args.scores)
    scores = _load_scores(scores_path, args.append)

    artifacts = _explicit_artifacts(args)
    if not artifacts:
        artifacts = _discover_artifacts(Path(args.checkpoints_dir))
    if not artifacts:
        raise FileNotFoundError(
            f"no scoreable artifacts found in {args.checkpoints_dir}; expected saved method outputs"
        )

    for experiment, methods in sorted(artifacts.items()):
        results = scores.setdefault("experiments", {}).setdefault(experiment, {"results": {}})
        for method_name, artifact_path in sorted(methods.items()):
            results["results"][method_name] = score_artifact(artifact_path)

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
