"""More released decision models for the multi-model, multi-backbone audit (2026-11-17). Weights + configs + code only."""
from huggingface_hub import snapshot_download
REPOS = [  # Qwen3.5-4B
    "startlux-models/StartLux-Decision-v1.1-4B-Instant", "startlux-models/StartLux-Decision-v1.1-4B-AutoThink",
    "Futurix-AI/FxAI-decision-model", "rycerzes/Qwen3.5-4B-Decision",
    # Qwen3.5-2B
    "Qwen/Qwen3.5-2B", "chaoliangUNSW/Jev-Style-2B-Decision-v3", "chaoliangUNSW/Jev-Style-2B-Decision-v4",
    "chaoliangUNSW/Jev-Style-2B-Decision-v4.2", "startlux-models/StartLux-Decision-v1.1-2B-Instant",
    "MachinePulseAI/karpo-decision-2B",
    # Gemma-4-E4B
    "google/gemma-4-E4B-it", "abacusai/Smaug-Decisions", "Worthify/Decision-1-E4B", "h2oai/h2o-lightning-e4b",
    "johannhartmann/gemma-4-E4B-it-unsloth-bnb-4bit_qlora_typed-decisions-de"]
for r in REPOS:
    try:
        p = snapshot_download(r, allow_patterns=["*.safetensors", "*.json", "*.py", "*.md", "*.txt", "*.jinja"])
        print("OK", r, flush=True)
    except Exception as e:
        print("FAIL", r, type(e).__name__, str(e)[:120].replace("\n", " "), flush=True)
print("DL_DONE", flush=True)
