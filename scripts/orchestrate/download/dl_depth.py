"""Second-backbone depth (2026-11-18). Inclusion rule, fixed before looking at results: Hub models tagged
`decision-model` with base_model:finetune = the backbone, in download order, standard architecture (no custom model
type), one per group, up to 8 per backbone beyond those already audited."""
from huggingface_hub import snapshot_download
REPOS = ["Remek/basal-omni-1.0-mini", "devops-thiago/classone-gemma4-e4b", "Darkrider/nirnaya-flash-1.0",
         "pragmaticfrontier/jez-large-1.0.0", "Ajeet-001/nischay-1", "PNPM244/linne-sprout-1-0", "avrik-ai/Avrik-Lite-4B",
         "oidlabs/cue-reflex-4B",
         "vllm-sr/d3-nano", "baselabs/joey-1", "PelaAI/KnowLine-2B-Gen1", "jeff-legacy/Jeff-Qwen3.5-2B",
         "alibiserikbay/JevK5-2B", "devops-thiago/classone-qwen3.5-2b", "teximal/fort-1-2b", "uneeverse/unee-2b"]
for r in REPOS:
    try:
        snapshot_download(r, allow_patterns=["*.safetensors", "*.json", "*.md"])
        print("OK", r, flush=True)
    except Exception as e:
        print("FAIL", r, type(e).__name__, str(e)[:120].replace("\n", " "), flush=True)
print("DL_DONE", flush=True)
