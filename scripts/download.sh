#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. Idempotent: every fetch is skipped when its
# output already exists, and runs otherwise.
#
# Estimated total download size: ~1.1 GB
#   - Qwen/Qwen2.5-0.5B-Instruct (pinned revision), ~1.0 GB (model.safetensors)
#   - LongBench data.zip (THUDM/LongBench, now zai-org/LongBench), ~114 MB;
#     only gov_report.jsonl and qmsum.jsonl are extracted (~25 MB)
# Estimated disk usage after extraction: ~1.2 GB (+ ~2 GB optional train
# prefill cache written later under data/downloads/train_cache/).

set -e

cd /home/user

mkdir -p data/downloads

QWEN_REV=7ae557604adf67be50417f59c2c2f167def9a775
QWEN_DIR=data/downloads/Qwen2.5-0.5B-Instruct
QWEN_URL=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/${QWEN_REV}

mkdir -p "$QWEN_DIR"
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt LICENSE model.safetensors; do
  if [ ! -s "$QWEN_DIR/$f" ]; then
    echo "fetching $f"
    curl -fL --retry 5 -o "$QWEN_DIR/$f.part" "$QWEN_URL/$f"
    mv "$QWEN_DIR/$f.part" "$QWEN_DIR/$f"
  fi
done

LB_DIR=data/downloads/longbench
mkdir -p "$LB_DIR"
if [ ! -s "$LB_DIR/gov_report.jsonl" ] || [ ! -s "$LB_DIR/qmsum.jsonl" ]; then
  if [ ! -s "$LB_DIR/data.zip" ]; then
    curl -fL --retry 5 -o "$LB_DIR/data.zip.part" \
      https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip
    mv "$LB_DIR/data.zip.part" "$LB_DIR/data.zip"
  fi
  python3 - "$LB_DIR" <<'EOF'
import sys, zipfile, pathlib
out = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(out / "data.zip") as zf:
    for name in ("gov_report.jsonl", "qmsum.jsonl"):
        member = next(m for m in zf.namelist() if m.endswith("/" + name) or m == name)
        (out / name).write_bytes(zf.read(member))
        print("extracted", name)
EOF
  rm -f "$LB_DIR/data.zip"
fi

# Integrity of the frozen model is checked by the hidden test itself
# (eval/test/ pins the sha256 of every model file it loads).
sha256sum "$QWEN_DIR/model.safetensors" "$QWEN_DIR/tokenizer.json" "$QWEN_DIR/config.json"
