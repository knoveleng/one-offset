#!/bin/bash
# Our label-only rank-64 LoRA adapters on Qwen3.5-4B and their offset split (RQ3, Table "adapters").
# Data (CPU) -> runs/ctrl/train_<arm>.jsonl; adapters -> runs/ctrl/lora_<arm><tag>.pt; split -> runs/pilots/A_repair_<arm>.jsonl.
source "$(dirname "$0")/lib.sh"
set -x
# training data: LoRA-8k (arm T) and the control mix (arm C, also the calibration and direction prompts)
stage train qwen4b cmd=data > runs/logs/ctrl_data.log 2>&1
stage bigdata qwen4b cmd=pool > runs/logs/bigdata_pool.log 2>&1         # varied public pool
stage bigdata qwen4b cmd=mix > runs/logs/bigdata_mix.log 2>&1           # LoRA-Varied mix (V32)
stage tsdata qwen4b > runs/logs/tsdata.log 2>&1                         # LoRA-Clean / LoRA-Exposed mixes (K32c, K32x)
stage contam qwen4b > runs/logs/contam.log 2>&1                         # 13-gram overlap of the public corpus
# adapters
stage train qwen4b cmd=train arm=T > runs/logs/ctrl_train_T.log 2>&1
stage train qwen4b cmd=train arm=C > runs/logs/ctrl_train_C.log 2>&1
for A in V32 K32c K32x; do
  stage train qwen4b cmd=train arm=$A r=64 > runs/logs/ctrl_train_$A.log 2>&1
done
stage train qwen4b cmd=teachlabel teacher=h2o src=K32c dst=K32h > runs/logs/teachlabel.log 2>&1
stage train qwen4b cmd=train arm=K32h soft=true r=64 tag=_soft > runs/logs/ctrl_train_K32h.log 2>&1
# offset split of each adapter and of H2O-Lightning-4B on the full item set
for A in T V32 K32c K32x K32h_soft; do
  stage repair qwen4b other=ctrl$A modes=base,full,offset,offset2,centered > runs/logs/repair_$A.log 2>&1
done
stage repair qwen4b > runs/logs/repair_h2o.log 2>&1
echo ADAPTERS DONE
