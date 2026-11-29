"""Non-decision fine-tunes of Qwen3.5-4B as controls for the offset analysis (2026-11-17)."""
from huggingface_hub import snapshot_download
for r in ["ccore/Qwen3.5-4B-3D-Coder", "huihui-ai/Huihui-Qwen3.5-4B-abliterated",
          "xtools-at/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic", "jica98/qwen3.5-4B-super-coder"]:
    try:
        snapshot_download(r, allow_patterns=["*.safetensors", "*.json", "*.md"])
        print("OK", r, flush=True)
    except Exception as e:
        print("FAIL", r, type(e).__name__, str(e)[:120].replace("\n", " "), flush=True)
print("DL_DONE", flush=True)
