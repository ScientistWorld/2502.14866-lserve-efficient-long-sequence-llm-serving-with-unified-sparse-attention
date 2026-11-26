"""Write data/train_spec.json: the visible (train) episodes of the gym.

Stdlib only. Train documents come from the half of eligible LongBench
gov_report / qmsum documents whose sha256(_id) starts with 0-7; the hidden test
draws from the other half. Each document gets two needle facts at random
depths (one in each half of the context) and a random question order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADJ = """amber brisk cobalt dusty eager fuzzy gentle hollow icy jolly keen lavish mellow nimble olive
plucky quiet rustic silent tawny upbeat vivid witty young zesty bold calm daring frosty golden""".split()
NOUN = """badger canyon dolphin ember falcon glacier harbor island jaguar kettle lantern meadow nectar
orchard pepper quarry raven saddle tundra urchin violet walrus yarrow zephyr anchor beacon cedar""".split()


def eligible(row: dict) -> bool:
    return int(row["length"]) >= 7500 and len(row["answers"][0].split()) >= 40


def pool_of(doc_id: str) -> str:
    return "train" if hashlib.sha256(doc_id.encode()).hexdigest()[0] in "01234567" else "test"


def needles_for(rng: random.Random) -> tuple[list[dict], list[int]]:
    keys: set[str] = set()
    while len(keys) < 2:
        keys.add(f"{rng.choice(ADJ)}-{rng.choice(NOUN)}")
    keys_l = sorted(keys)
    rng.shuffle(keys_l)
    needles = [
        {"key": keys_l[0], "value": rng.randint(1_000_000, 9_999_999), "depth": round(rng.uniform(0.08, 0.45), 4)},
        {"key": keys_l[1], "value": rng.randint(1_000_000, 9_999_999), "depth": round(rng.uniform(0.55, 0.92), 4)},
    ]
    order = [0, 1]
    rng.shuffle(order)
    return needles, order


def select_docs(pool: str, per_dataset: int, rng: random.Random) -> list[dict]:
    chosen = []
    for name in ("gov_report", "qmsum"):
        rows = [json.loads(l) for l in open(ROOT / "data" / "downloads" / "longbench" / f"{name}.jsonl")]
        cand = sorted((r for r in rows if eligible(r) and pool_of(r["_id"]) == pool), key=lambda r: r["_id"])
        for r in rng.sample(cand, per_dataset):
            r = dict(r)
            r["dataset"] = name
            chosen.append(r)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20250214)
    ap.add_argument("--output", default=str(ROOT / "data" / "train_spec.json"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    docs = []
    for i, r in enumerate(select_docs("train", a.per_dataset, rng)):
        needles, order = needles_for(rng)
        docs.append({"name": f"train{i:02d}_{r['dataset']}", "dataset": r["dataset"], "_id": r["_id"],
                     "needles": needles, "ask_order": order})
    Path(a.output).write_text(json.dumps({"seed": a.seed, "docs": docs}, indent=1) + "\n")
    print(f"wrote {len(docs)} train episodes to {a.output}")


if __name__ == "__main__":
    main()
