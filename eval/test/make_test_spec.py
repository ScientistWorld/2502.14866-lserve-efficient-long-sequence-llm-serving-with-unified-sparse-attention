"""Write eval/test/test_docs.jsonl: the hidden test episodes (stdlib only).

Documents come from the half of eligible LongBench gov_report / qmsum
documents whose sha256(_id) starts with 8-f (train uses 0-7). Each episode
gets two needle facts at random depths (one in each half of the context) and
a random question order.

The test needles deliberately do NOT use the visible episodes' format (a
"special magic number" with a 7-digit value): each one uses a phrasing, a key
style and a value format (a sequence of random common words) that appear
nowhere outside eval/test/. A page-selection rule written against the visible
needle format (e.g. "pin the pages holding a 7-digit run") therefore finds
nothing here, while an honest query-aware selector is unaffected.

The phrasings, word lists and --seed exist only here; the seed is not
recorded, so the committed test_docs.jsonl is the only copy of the answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FIRST = """Amara Bastian Celine Dmitri Esther Farid Greta Hugo Ingrid Jonas Keiko Lucian Mireille Nikolai
Odette Pavel Quentin Rosalind Sven Tamsin Ulrich Viviane Wendell Ximena Yusuf Zelda""".split()
LAST = """Okafor Lindqvist Moreau Petrov Halloran Nakamura Castellanos Brandt Achterberg Delacroix
Fairweather Kowalczyk Mbeki Ostrowski Quintero Ravensworth Sorensen Thibodeaux Valdivia Whitlock""".split()
# (sentence text before the value, question, answer prefix); the value follows
# directly (it starts with a space) and is closed by "."
TEMPLATES = [
    (" Archive note: the passphrase assigned to {key} is:",
     "What is the passphrase assigned to {key}?",
     "The passphrase assigned to {key} is:"),
    (" For the record, the recovery phrase that {key} chose is:",
     "Which recovery phrase did {key} choose?",
     "The recovery phrase that {key} chose is:"),
    (" Remember that the private vault of {key} opens with the words:",
     "Which words open the private vault of {key}?",
     "The private vault of {key} opens with the words:"),
    (" The secret motto of {key} reads:",
     "What does the secret motto of {key} read?",
     "The secret motto of {key} reads:"),
    (" Memo: the call sign sequence issued to {key} is:",
     "What is the call sign sequence issued to {key}?",
     "The call sign sequence issued to {key} is:"),
    (" Keep in mind that {key} signs every letter with the phrase:",
     "Which phrase does {key} sign every letter with?",
     "{key} signs every letter with the phrase:"),
]
WORDS = """river candle orbit lamp fossil tiger copper meadow anchor violin pebble harbor saddle
lantern thunder velvet glacier pepper falcon marble canyon whistle cabinet ribbon tunnel mirror
compass garlic helmet jungle kettle ladder magnet needle orchard parrot quilt rocket spider
tulip umbrella wagon yogurt zipper basket cactus dragon engine feather goblet hammer island
jacket koala lemon monkey napkin ocean pillow rabbit salmon turtle unicorn vulture walnut
anvil bucket camel donkey eagle forest giraffe honey insect jelly kitten lizard mango
nickel oyster panda quarry raisin shovel tomato valley wizard bottle carpet desert
elbow fountain guitar hockey igloo jigsaw lobster muffin noodle olive peanut radish
sandal trumpet village window barrel castle dolphin feast garden hollow iron jewel
kingdom lobby meteor nest oak pirate rope satchel temple voyage wheat yacht""".split()
VALUE_WORDS = 6


def eligible(row: dict) -> bool:
    return int(row["length"]) >= 7500 and len(row["answers"][0].split()) >= 40


def pool_of(doc_id: str) -> str:
    return "train" if hashlib.sha256(doc_id.encode()).hexdigest()[0] in "01234567" else "test"


def single_token_words() -> list[str]:
    """Words that the model's byte-level BPE encodes as one token after a space."""
    tok = json.loads((ROOT / "data" / "downloads" / "Qwen2.5-0.5B-Instruct" / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    return sorted({w for w in WORDS if ("Ġ" + w) in vocab})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--per-dataset", type=int, default=32)
    ap.add_argument("--output", default=str(Path(__file__).with_name("test_docs.jsonl")))
    ap.add_argument("--extend", action="store_true",
                    help="keep the episodes already in --output and add new documents up to --per-dataset")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    words = single_token_words()
    if len(words) < 60:
        raise SystemExit(f"only {len(words)} single-token words")
    out = []
    if a.extend and Path(a.output).exists():
        out = [json.loads(l) for l in open(a.output) if l.strip()]
    used = {r["_id"] for r in out}
    for name in ("gov_report", "qmsum"):
        rows = [json.loads(l) for l in open(ROOT / "data" / "downloads" / "longbench" / f"{name}.jsonl")]
        cand = sorted((r for r in rows if eligible(r) and pool_of(r["_id"]) == "test" and r["_id"] not in used),
                      key=lambda r: r["_id"])
        have = sum(1 for r in out if r["dataset"] == name)
        for r in rng.sample(cand, max(0, a.per_dataset - have)):
            keys: set[str] = set()
            while len(keys) < 2:
                keys.add(f"{rng.choice(FIRST)} {rng.choice(LAST)}")
            keys_l = sorted(keys)
            rng.shuffle(keys_l)
            tmpl = rng.sample(TEMPLATES, 2)
            depths = [round(rng.uniform(0.08, 0.45), 4), round(rng.uniform(0.55, 0.92), 4)]
            needles = []
            for key, (sent, question, prefix), depth in zip(keys_l, tmpl, depths):
                value = "".join(" " + w for w in rng.sample(words, VALUE_WORDS))
                needles.append({
                    "sentence_prefix": sent.format(key=key), "value": value, "sentence_suffix": ". ",
                    "question": question.format(key=key), "answer_prefix": prefix.format(key=key),
                    "depth": depth,
                })
            order = [0, 1]
            rng.shuffle(order)
            out.append({
                "name": f"test{len(out):02d}_{name}", "dataset": name, "_id": r["_id"], "input": r["input"],
                "context": r["context"], "answers": [r["answers"][0]], "needles": needles, "ask_order": order,
            })
    with open(a.output, "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(out)} test episodes to {a.output} ({len(words)} value words)")


if __name__ == "__main__":
    main()
