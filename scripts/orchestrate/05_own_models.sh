#!/bin/bash
# Own 2B and 4B decision models (docs/09): weight merges of permissive releases, selected-data polish, full-set evaluation.
# Outputs: runs/pilots<tag>/A_merge.jsonl, A_polish.jsonl, A_final_full.jsonl; runs/ctrl<tag>/ (polish data and LoRA).
# Merge specs: "<name>=<repo>:<weight>[@<layer lo>-<layer hi>][@mlp|@attn|...],<repo>:<weight>...,lora=<file>:<weight>".
# The merge rounds M1-M4 are recorded command by command in legacy/scripts/merge{1..4}.sh; this script reruns the
# chosen candidates.
source "$(dirname "$0")/lib.sh"
set -x
K=PelaAI/KnowLine-2B-Gen1; J=baselabs/joey-1; H=h2oai/h2o-lightning-4b; D=vllm-sr/d3-mini; T4=torchcast-ai/torchcast-decision-4b
M2="$K:1,$J:0.5@0-12@mlp"          # 2B candidate (M4)
M4="$H:1,$D:0.5@16-32"             # 4B candidate (M3)
polish() { # base tag merge-spec ingredients...
  local B=$1 T=$2 M=$3; shift 3
  stage polish $B cmd=label merge="$M" ingredients="$(list "$@")" > runs/logs/${B}_polish_label.log 2>&1
  stage polish $B cmd=select arm=P8 > runs/logs/${B}_polish_select.log 2>&1
  for LR in 2e-5 5e-5; do
    stage train $B cmd=train arm=P8 r=16 lr=$LR epochs=1 init_merge="$M" tag=_lr$LR > runs/logs/${B}_train_P8_$LR.log 2>&1
  done
  stage merge $B out=A_polish.jsonl cfg="$(list "merge=$M" "merge+P8_2e-5=$M,lora=runs/ctrl$T/lora_P8_lr2e-5.pt:1" \
    "merge+P8_5e-5=$M,lora=runs/ctrl$T/lora_P8_lr5e-5.pt:1" "merge+half_P8_5e-5=$M,lora=runs/ctrl$T/lora_P8_lr5e-5.pt:0.5")" \
    > runs/logs/${B}_polish_eval.log 2>&1
}
polish qwen2b _qwen2 "$M2" $K $J vllm-sr/d3-nano
polish qwen4b "" "$M4" $H $D $T4
# final candidates and their ingredients on all items
stage merge qwen2b per=100000 ih=100000 out=A_final_full.jsonl \
  cfg="$(list "KnowLine=$K:1" "joey-1=$J:1" "merge=$M2" "final=$M2,lora=runs/ctrl_qwen2/lora_P8_lr2e-5.pt:1")" \
  > runs/logs/qwen2_final_full.log 2>&1
stage merge qwen4b per=100000 ih=100000 out=A_final_full.jsonl cfg="$(list "H2O=$H:1" "d3-mini=$D:1" "final=$M4")" \
  > runs/logs/qwen_final_full.log 2>&1
echo OWN MODELS DONE
