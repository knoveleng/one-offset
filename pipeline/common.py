"""pipeline/common.py — paths and small helpers shared by stages and analyses. Every path comes from the config."""
import json
from pathlib import Path

from pipeline import config

_C = config.active()
ROOT = config.ROOT
RUNS = config.path("runs", _C)                  # stage outputs
JEVBENCH = config.path("jevbench", _C)          # evaluation only
DI_KIT = config.path("di_kit", _C)
DI_SUITE = config.path("di_suite", _C)          # hash-verified Decision Index 0.3 public suite; evaluation only
HUB = config.path("hf_hub", _C)                 # local Hugging Face hub cache (weights are read from here)
ARCHIVE_DATA = config.path("archive_data", _C)  # public-dataset items of the archived earlier project (filler sources)
GPU_UTIL = _C["resources"]["gpu_util"]
LETTERS = [chr(65 + i) for i in range(26)]
LABELS = LETTERS + [chr(97 + i) for i in range(26)] + [str(i) for i in range(10)]  # 62 single-token labels (Qwen3.5 tokenizer)


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
