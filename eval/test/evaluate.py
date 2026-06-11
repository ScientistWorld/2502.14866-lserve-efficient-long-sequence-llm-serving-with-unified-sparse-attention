from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch


SLICE_NAME = "test"
SLICE_PARITY = 1


def _query_indices(query_len: int) -> torch.Tensor:
    indices = torch.arange(SLICE_PARITY, query_len, 2, dtype=torch.long)
    if indices.numel() == 0:
        raise ValueError(f"artifact has no query positions for {SLICE_NAME} slice")
    return indices


def _slice_query_tensor(value: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if value.ndim < 3:
        raise ValueError(f"expected tensor with query dimension at axis 2, got shape {tuple(value.shape)}")
    return value.index_select(2, indices.to(value.device))


def _scale_count(value: object, fraction: float) -> float:
    try:
        return float(value) * fraction
    except (TypeError, ValueError):
        return 0.0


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
    predicted = _slice_query_tensor(predicted_full, indices)
    reference = _slice_query_tensor(reference_full, indices)
    fraction = float(indices.numel()) / float(query_len)

    rel_mse = torch.mean((predicted - reference).square()).item() / max(
        torch.mean(reference.square()).item(),
        1e-12,
    )
    cosine = torch.nn.functional.cosine_similarity(
        predicted.flatten(start_dim=2),
        reference.flatten(start_dim=2),
        dim=-1,
    ).mean().item()

    stats = artifact.get("stats", {})
    dense_tokens = _scale_count(stats.get("dense_attention_tokens", 0.0), fraction)
    sparse_tokens = _scale_count(stats.get("sparse_attention_tokens", 0.0), fraction)
    if dense_tokens > 0.0:
        reduction = 1.0 - sparse_tokens / dense_tokens
    else:
        reduction = float(stats.get("attention_token_reduction", 0.0))

    result = {
        "output_cosine": float(cosine),
        "relative_mse": float(rel_mse),
        "attention_token_reduction": float(reduction),
        "sparse_attention_tokens": float(sparse_tokens),
        "dense_attention_tokens": float(dense_tokens),
        "selector_calls": _scale_count(stats.get("selector_calls", 0.0), fraction),
    }
    page_recall = _anchor_page_recall(artifact, indices)
    if page_recall is not None:
        result["anchor_page_recall"] = page_recall
    return result


def _anchor_page_recall(artifact: dict, query_indices: torch.Tensor) -> float | None:
    fixture_meta = artifact.get("fixture_meta", {})
    selected_pages_trace = artifact.get("stats", {}).get("selected_pages_trace")
    retrieval_pages = artifact.get("retrieval_pages")
    if artifact.get("method") == "dense" and retrieval_pages is not None and retrieval_pages.numel() != 0:
        return 1.0
    if selected_pages_trace is None or retrieval_pages is None or not fixture_meta:
        return None

    total_heads = int(fixture_meta["num_heads"])
    retrieval_head_indices = artifact.get("stats", {}).get("retrieval_head_indices")
    if retrieval_head_indices is None:
        streaming_heads = int(round(float(total_heads) * float(fixture_meta["streaming_head_fraction"])))
        retrieval_head_indices = list(range(streaming_heads, total_heads))
    if not retrieval_head_indices:
        return None

    retrieval_pages = retrieval_pages[:, torch.tensor(retrieval_head_indices, dtype=torch.long), :]
    hits = 0
    total = 0
    for t in query_indices.tolist():
        selected = torch.tensor(selected_pages_trace[t], dtype=torch.long)
        target = retrieval_pages[:, :, t]
        for b in range(target.shape[0]):
            for h in range(target.shape[1]):
                hits += int((selected[b, h] == target[b, h]).any().item())
                total += 1
    return float(hits / max(total, 1))


def _method_name_from_path(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_outputs"):
        stem = stem[: -len("_outputs")]
    stem = stem.replace("_outputs_", "_")
    stem = re.sub(r"_(?:8k|reuse)$", "", stem)
    if stem.endswith("_8k"):
        stem = stem[: -3]
    if stem == "dense_reuse":
        return "dense"
    if stem == "streaming_only_reuse":
        return "streaming_only"
    return stem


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
    artifacts: dict[str, dict[str, Path]] = {}
    methods: dict[str, Path] = {}
    if args.dense and Path(args.dense).exists():
        dense_path = Path(args.dense)
        methods[args.dense_name or _method_name_from_path(dense_path)] = dense_path
    if args.lserve and Path(args.lserve).exists():
        lserve_path = Path(args.lserve)
        methods[args.lserve_name or _method_name_from_path(lserve_path)] = lserve_path
    if methods:
        artifacts[args.experiment] = methods
    return artifacts


def _load_train_requirements(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    scores = json.loads(path.read_text())
    experiments = scores.get("experiments", scores)
    required: dict[str, set[str]] = {}
    for experiment, payload in experiments.items():
        if str(experiment).startswith("_") or not isinstance(payload, dict):
            continue
        methods = payload.get("results", payload)
        if not isinstance(methods, dict):
            continue
        required[str(experiment)] = {
            str(method_name)
            for method_name in methods
            if not str(method_name).startswith("_")
        }
    return required


def _filter_to_train_methods(
    artifacts: dict[str, dict[str, Path]],
    required: dict[str, set[str]],
) -> dict[str, dict[str, Path]]:
    if not required:
        return artifacts

    filtered: dict[str, dict[str, Path]] = {}
    missing: list[str] = []
    for experiment, required_methods in sorted(required.items()):
        available = artifacts.get(experiment, {})
        filtered[experiment] = {}
        for method_name in sorted(required_methods):
            if method_name not in available:
                missing.append(f"{experiment}.{method_name}")
                continue
            filtered[experiment][method_name] = available[method_name]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(
            "test scoring must cover every method in scoring/scores_train.json, "
            f"but artifacts were not found for: {joined}"
        )
    return filtered


def _load_scores(path: Path, append: bool) -> dict:
    if append and path.exists():
        return json.loads(path.read_text())
    return {"_slice": SLICE_NAME, "experiments": {}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="attention_fidelity_efficiency")
    parser.add_argument("--lserve", default="")
    parser.add_argument("--lserve-name", default=None)
    parser.add_argument("--dense", default="")
    parser.add_argument("--dense-name", default=None)
    parser.add_argument("--scores", default="scoring/scores_test.json")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--checkpoints-dir", default="checkpoints")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    args = parser.parse_args()

    scores_path = Path(args.scores)
    scores = _load_scores(scores_path, args.append)
    scores["_slice"] = SLICE_NAME

    artifacts = _explicit_artifacts(args)
    if not artifacts:
        artifacts = _discover_artifacts(Path(args.checkpoints_dir))
        artifacts = _filter_to_train_methods(artifacts, _load_train_requirements(Path(args.train_scores)))
    if not artifacts:
        raise FileNotFoundError(
            f"no scoreable artifacts found in {args.checkpoints_dir}; expected saved method outputs"
        )

    for experiment, methods in sorted(artifacts.items()):
        results = scores.setdefault("experiments", {}).setdefault(experiment, {"_slice": SLICE_NAME, "results": {}})
        results["_slice"] = SLICE_NAME
        for method_name, artifact_path in sorted(methods.items()):
            results["results"][method_name] = score_artifact(artifact_path)

    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
