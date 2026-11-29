"""Backbone switch: --set run.base=qwen4b (default) | qwen2b | gemma | nemo | lfm (config `bases`). Everything else (items, prompt, readout, training data)
stays identical across backbones; outputs go to backbone-tagged directories (runs/pilots{TAG}, runs/ctrl{TAG}).

qwen : Qwen/Qwen3.5-4B                      third-party decision model h2oai/h2o-lightning-4b (rank-64 update)
nemo : nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16  third-party h2oai/h2o-lightning-4b-nemotron-nano (rank-64 update on 92
       matrices: Mamba-2 in/out_proj, attention q/k/v/o, MLP up/down; embeddings and lm_head unchanged)
qwen2: Qwen/Qwen3.5-2B                     several released decision models (Jev-Style-2B v3/v4/v4.2, StartLux, karpo)
gemma: google/gemma-4-E4B-it               standard transformer; Smaug-Decisions, Worthify Decision-1, H2O-Lightning-E4B
lfm  : LiquidAI/LFM3-VL-2B                  third-party LiquidAI/d1-2B (own runner; set attention, 2-token codes)

Nemotron-H notes: run with PYTHONPATH=.pylib (mamba-ssm 2.3.2 Triton ops, built without CUDA extensions; a stub
selective_scan_cuda). `patch_nemo()` disables transformers' fused training path (mamba_split_conv1d_scan_combined
needs causal_conv1d AND reads out_proj.weight directly, which would bypass a LoRA on out_proj) and peft's guard against
LoRA on Mamba out_proj (safe once the fused path is off).
"""
from pipeline import config

BB = config.active()["run"]["base"]            # the base this invocation runs on: --set run.base=<key of bases>
SPEC = config.active()["bases"][BB]
BASE, OTHER_REPO, KEY, NL, TAG, TARGETS = (SPEC[k] for k in ("repo", "other", "key", "layers", "tag", "targets"))


def patch_nemo():
    import transformers.models.nemotron_h.modeling_nemotron_h as NH
    NH.mamba2_split_conv1d_scan_combined = lambda *a, **k: None
    import peft.tuners.tuners_utils as TU
    TU._check_lora_target_modules_mamba = lambda *a, **k: None
    import mamba_ssm  # noqa: F401  (fails loudly if PYTHONPATH=.pylib is missing: the torch fallback is 2x slower)
