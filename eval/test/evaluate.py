from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch


SLICE_NAME = "test"
SLICE_PARITY = 1
EMITTED_PREFIXED_METRICS = (
    "tail_output_cosine",
    "tail_relative_mse",
    "reuse_output_cosine",
    "reuse_relative_mse",
)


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


def _output_metrics(
    predicted_full: torch.Tensor,
    reference_full: torch.Tensor,
    indices: torch.Tensor,
    *,
    prefix: str = "",
) -> dict[str, float]:
    predicted = _slice_query_tensor(predicted_full, indices)
    reference = _slice_query_tensor(reference_full, indices)
    rel_mse = torch.mean((predicted - reference).square()).item() / max(
        torch.mean(reference.square()).item(),
        1e-12,
    )
    cosine = torch.nn.functional.cosine_similarity(
        predicted.flatten(start_dim=2),
        reference.flatten(start_dim=2),
        dim=-1,
    ).mean().item()
    return {
        f"{prefix}output_cosine": float(cosine),
        f"{prefix}relative_mse": float(rel_mse),
    }


def _tail_indices(indices: torch.Tensor, query_len: int) -> torch.Tensor:
    tail = indices[indices >= query_len // 2]
    return tail if tail.numel() else indices


def _reuse_indices(indices: torch.Tensor, artifact: dict) -> torch.Tensor:
    fixture_meta = artifact.get("fixture_meta", {})
    stats = artifact.get("stats", {})
    interval = int(float(stats.get("selector_reuse_interval", fixture_meta.get("reuse_interval", 0)) or 0))
    if interval <= 1:
        return indices
    reuse = indices[(indices % interval) != 0]
    return reuse if reuse.numel() else indices


def _selector_calls_for_slice(artifact: dict, indices: torch.Tensor, query_len: int, fraction: float) -> float:
    stats = artifact.get("stats", {})
    try:
        total_calls = float(stats.get("selector_calls", 0.0))
    except (TypeError, ValueError):
        return 0.0
    if total_calls == 0.0:
        return 0.0

    fixture_meta = artifact.get("fixture_meta", {})
    try:
        interval = int(float(stats.get("selector_reuse_interval", fixture_meta.get("reuse_interval", 1)) or 1))
    except (TypeError, ValueError):
        interval = 1
    if interval <= 1:
        return _scale_count(total_calls, fraction)

    recompute_all = len(range(0, query_len, interval))
    if recompute_all <= 0:
        return _scale_count(total_calls, fraction)
    recompute_slice = int(((indices % interval) == 0).sum().item())
    return float(total_calls * recompute_slice / recompute_all)


def _streaming_pages(seq_len: int, page_size: int, sink_tokens: int, local_tokens: int) -> set[int]:
    pages: set[int] = set()
    for pos in range(0, min(sink_tokens, seq_len)):
        pages.add(pos // page_size)
    for pos in range(max(0, seq_len - local_tokens), seq_len):
        pages.add(pos // page_size)
    return pages


def _derived_sparse_tokens(artifact: dict, query_indices: torch.Tensor) -> float | None:
    if artifact.get("method") == "dense":
        stats = artifact.get("stats", {})
        fraction = float(query_indices.numel()) / float(artifact["sparse_output"].shape[2])
        return _scale_count(stats.get("dense_attention_tokens", 0.0), fraction)

    stats = artifact.get("stats", {})
    selected_pages_trace = stats.get("selected_pages_trace")
    if selected_pages_trace is None:
        return None

    fixture_meta = artifact.get("fixture_meta", {})
    config = artifact.get("config", {})
    try:
        batch_size = int(fixture_meta["batch_size"])
        num_heads = int(fixture_meta["num_heads"])
        seq_len = int(fixture_meta["seq_len"])
        page_size = int(fixture_meta["physical_page_size"])
    except (KeyError, TypeError, ValueError):
        return None

    streaming_heads = stats.get("streaming_head_indices", fixture_meta.get("streaming_head_indices", []))
    retrieval_heads = stats.get("retrieval_head_indices")
    if retrieval_heads is None:
        retrieval_heads = [h for h in range(num_heads) if h not in set(int(x) for x in streaming_heads)]

    sink_tokens = int(config.get("sink_tokens", page_size))
    local_tokens = int(config.get("local_tokens", page_size * 4))
    stream_page_count = len(_streaming_pages(seq_len, page_size, sink_tokens, local_tokens))
    stream_tokens_per_query = batch_size * len(streaming_heads) * stream_page_count * page_size

    total = 0
    for t in query_indices.tolist():
        total += stream_tokens_per_query
        if t >= len(selected_pages_trace):
            return None
        selected = selected_pages_trace[t]
        for b in range(min(batch_size, len(selected))):
            for h in range(min(len(retrieval_heads), len(selected[b]))):
                total += len(set(int(page) for page in selected[b][h])) * page_size
    return float(total)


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
    fraction = float(indices.numel()) / float(query_len)

    stats = artifact.get("stats", {})
    dense_tokens = _scale_count(stats.get("dense_attention_tokens", 0.0), fraction)
    sparse_tokens = _scale_count(stats.get("sparse_attention_tokens", 0.0), fraction)
    if dense_tokens > 0.0:
        reduction = 1.0 - sparse_tokens / dense_tokens
    else:
        reduction = float(stats.get("attention_token_reduction", 0.0))

    result = _output_metrics(predicted_full, reference_full, indices)
    tail_positions = _tail_indices(indices, query_len)
    result.update(_output_metrics(predicted_full, reference_full, tail_positions, prefix="tail_"))
    reuse_positions = _reuse_indices(indices, artifact)
    result.update(_output_metrics(predicted_full, reference_full, reuse_positions, prefix="reuse_"))
    selector_calls = _selector_calls_for_slice(artifact, indices, query_len, fraction)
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
        trace_reduction = 1.0 - derived_sparse_tokens / dense_tokens
        result["trace_attention_token_reduction"] = float(trace_reduction)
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


def _anchor_page_recall(artifact: dict, query_indices: torch.Tensor, *, distant_only: bool = False) -> float | None:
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
    distant_pages: set[int] | None = None
    if distant_only:
        try:
            seq_len = int(fixture_meta["seq_len"])
            page_size = int(fixture_meta["physical_page_size"])
            config = artifact.get("config", {})
            distant_pages = _streaming_pages(
                seq_len,
                page_size,
                int(config.get("sink_tokens", page_size)),
                int(config.get("local_tokens", page_size * 4)),
            )
        except (KeyError, TypeError, ValueError):
            return None
    hits = 0
    total = 0
    for t in query_indices.tolist():
        selected = torch.tensor(selected_pages_trace[t], dtype=torch.long)
        target = retrieval_pages[:, :, t]
        for b in range(target.shape[0]):
            for h in range(target.shape[1]):
                if distant_pages is not None and int(target[b, h]) in distant_pages:
                    continue
                hits += int((selected[b, h] == target[b, h]).any().item())
                total += 1
    if total == 0:
        return None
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
