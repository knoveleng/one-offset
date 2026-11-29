"""Download released decision models built on Qwen3.5-4B for the multi-model audit (2026-11-16). Weights + configs + code only."""
import sys
from huggingface_hub import snapshot_download
REPOS = ["vllm-sr/d3-mini", "torchcast-ai/torchcast-decision-4b", "MachinePulseAI/karpo-decision-4B",
         "zackyalgiffari/nexus-decision-4b", "EpochEcho/decision-4b-preview", "Nullmega/decision-qwen3.5-4B_lora",
         "akiray1/qwen3.5-4b-decision-bbh-1m-cosine-epoch2", "qhoenix/zils-mini-decision-t6p"]
for r in REPOS:
    try:
        p = snapshot_download(r, allow_patterns=["*.safetensors", "*.json", "*.py", "*.md", "*.txt", "*.jinja"])
        print("OK", r, p, flush=True)
    except Exception as e:
        print("FAIL", r, type(e).__name__, str(e)[:150], flush=True)
print("DL_DONE", flush=True)
