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
    return {
        "output_cosine": float(cosine),
        "relative_mse": float(rel_mse),
        "attention_token_reduction": float(stats.get("attention_token_reduction", 0.0)),
        "sparse_attention_tokens": float(stats.get("sparse_attention_tokens", 0.0)),
        "dense_attention_tokens": float(stats.get("dense_attention_tokens", 0.0)),
        "selector_calls": float(stats.get("selector_calls", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lserve", default="checkpoints/lserve_outputs.pt")
    parser.add_argument("--dense", default="checkpoints/dense_outputs.pt")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    results: dict[str, dict[str, dict[str, float]]] = {
        "attention_fidelity_efficiency": {"results": {}}
    }
    if Path(args.dense).exists():
        results["attention_fidelity_efficiency"]["results"]["dense"] = score_artifact(args.dense)
    if Path(args.lserve).exists():
        results["attention_fidelity_efficiency"]["results"]["lserve"] = score_artifact(args.lserve)

    scores = {"experiments": results}
    Path(args.scores).parent.mkdir(parents=True, exist_ok=True)
    Path(args.scores).write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
