from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def score_artifact(path: str | Path) -> dict[str, float]:
    artifact = torch.load(path, map_location="cpu")
    predicted = artifact["sparse_output"].float()
    reference = artifact["dense_reference"].float()
    rel_mse = torch.mean((predicted - reference).square()).item() / max(torch.mean(reference.square()).item(), 1e-12)
    cosine = torch.nn.functional.cosine_similarity(
        predicted.flatten(start_dim=2),
        reference.flatten(start_dim=2),
        dim=-1,
    ).mean().item()
    stats = artifact.get("stats", {})
    result = {
        "output_cosine": float(cosine),
        "relative_mse": float(rel_mse),
        "attention_token_reduction": float(stats.get("attention_token_reduction", 0.0)),
        "sparse_attention_tokens": float(stats.get("sparse_attention_tokens", 0.0)),
        "dense_attention_tokens": float(stats.get("dense_attention_tokens", 0.0)),
        "selector_calls": float(stats.get("selector_calls", 0.0)),
    }
    page_recall = _anchor_page_recall(artifact)
    if page_recall is not None:
        result["anchor_page_recall"] = page_recall
    return result


def _anchor_page_recall(artifact: dict) -> float | None:
    fixture_meta = artifact.get("fixture_meta", {})
    selected_pages_trace = artifact.get("stats", {}).get("selected_pages_trace")
    retrieval_pages = artifact.get("retrieval_pages")
    if artifact.get("method") == "dense" and retrieval_pages is not None and not retrieval_pages.numel() == 0:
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
    for t, selected_for_t in enumerate(selected_pages_trace):
        selected = torch.tensor(selected_for_t, dtype=torch.long)
        target = retrieval_pages[:, :, t]
        for b in range(target.shape[0]):
            for h in range(target.shape[1]):
                hits += int((selected[b, h] == target[b, h]).any().item())
                total += 1
    return float(hits / max(total, 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="attention_fidelity_efficiency")
    parser.add_argument("--lserve", default="checkpoints/lserve_outputs.pt")
    parser.add_argument("--lserve-name", default="lserve")
    parser.add_argument("--dense", default="checkpoints/dense_outputs.pt")
    parser.add_argument("--dense-name", default="dense")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()

    scores_path = Path(args.scores)
    if args.append and scores_path.exists():
        scores = json.loads(scores_path.read_text())
    else:
        scores = {"experiments": {}}

    results = scores.setdefault("experiments", {}).setdefault(args.experiment, {"results": {}})
    if args.dense and Path(args.dense).exists():
        results["results"][args.dense_name] = score_artifact(args.dense)
    if args.lserve and Path(args.lserve).exists():
        results["results"][args.lserve_name] = score_artifact(args.lserve)

    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
