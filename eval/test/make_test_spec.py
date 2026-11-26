"""Write eval/test/test_docs.jsonl: the hidden test episodes (stdlib only).

Documents come from the half of eligible LongBench gov_report / qmsum
documents whose sha256(_id) starts with 8-f (train uses 0-7). The needle facts
(keys, 7-digit values, depths) and question order come from --seed, which is
deliberately not recorded anywhere: the committed test_docs.jsonl is the only
copy of the test answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADJ = """amber brisk cobalt dusty eager fuzzy gentle hollow icy jolly keen lavish mellow nimble olive
plucky quiet rustic silent tawny upbeat vivid witty young zesty bold calm daring frosty golden""".split()
NOUN = """badger canyon dolphin ember falcon glacier harbor island jaguar kettle lantern meadow nectar
orchard pepper quarry raven saddle tundra urchin violet walrus yarrow zephyr anchor beacon cedar""".split()


def eligible(row: dict) -> bool:
    return int(row["length"]) >= 7500 and len(row["answers"][0].split()) >= 40


def pool_of(doc_id: str) -> str:
    return "train" if hashlib.sha256(doc_id.encode()).hexdigest()[0] in "01234567" else "test"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--per-dataset", type=int, default=6)
    ap.add_argument("--output", default=str(Path(__file__).with_name("test_docs.jsonl")))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = []
    for name in ("gov_report", "qmsum"):
        rows = [json.loads(l) for l in open(ROOT / "data" / "downloads" / "longbench" / f"{name}.jsonl")]
        cand = sorted((r for r in rows if eligible(r) and pool_of(r["_id"]) == "test"), key=lambda r: r["_id"])
        for r in rng.sample(cand, a.per_dataset):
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
            out.append({
                "name": f"test{len(out):02d}_{name}", "dataset": name, "_id": r["_id"], "input": r["input"],
                "context": r["context"], "answers": [r["answers"][0]], "needles": needles, "ask_order": order,
            })
    with open(a.output, "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(out)} test episodes to {a.output}")


if __name__ == "__main__":
    main()
