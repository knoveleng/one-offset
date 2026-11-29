#!/bin/bash
# What a label-only adapter does, on Qwen3.5-4B, Nemotron-3-Nano-4B and LFM3-VL-2B (appendix "mechanism"):
# rank 64 and rank 1, the rank-1 adapter's offset and token spans, offsets trained directly, second seeds.
# Outputs: runs/ctrl<tag>/, runs/pilots<tag>/A_lora_*, A_const_*, A_span_*, A_offset_*.
source "$(dirname "$0")/lib.sh"
set -x
declare -A LR=([qwen4b]=1e-3 [nemo]=3e-4 [lfm]=1e-3)          # best rank-1 learning rate per base
declare -A LRTAG=([qwen4b]=lr10 [nemo]=lr3 [lfm]=lr10)
declare -A OLR=([qwen4b]=1e-4 [nemo]=1e-4 [lfm]=1e-5)         # best rate for offsets trained directly
declare -A OTAG=([qwen4b]=lr1 [nemo]=lr1 [lfm]=lr01)
for B in qwen4b nemo lfm; do
  # rank-64 adapters on the LoRA-8k (T) and control (C) data, audited at ranks 1..64 (T on qwen4b: 03_adapters.sh)
  for A in T C; do
    [ "$B" = qwen4b ] || stage train $B cmd=train arm=$A > runs/logs/${B}_train_$A.log 2>&1
    stage lora $B audit=true other=ctrl$A ranks=1,4,16,64 > runs/logs/${B}_audit_$A.log 2>&1
  done
  # rank 1 at the rank-64 rate and at the best rate, and a second seed
  stage train $B cmd=train arm=T r=1 tag=_r1 > runs/logs/${B}_train_T_r1.log 2>&1
  stage lora $B audit=true other=ctrlT_r1 ranks=1 > runs/logs/${B}_audit_T_r1.log 2>&1
  stage train $B cmd=train arm=T r=1 lr=${LR[$B]} tag=_r1_${LRTAG[$B]} > runs/logs/${B}_train_T_r1_best.log 2>&1
  stage lora $B audit=true other=ctrlT_r1_${LRTAG[$B]} ranks=1 > runs/logs/${B}_audit_T_r1_best.log 2>&1
  stage train $B cmd=train arm=T r=1 lr=${LR[$B]} seed=1 tag=_r1_s1 > runs/logs/${B}_train_T_r1_s1.log 2>&1
  stage lora $B audit=true other=ctrlT_r1_s1 ranks=1 > runs/logs/${B}_audit_T_r1_s1.log 2>&1
  # offset / remainder and token spans of the best rank-1 adapter (and of the second seed)
  stage const $B arm=T_r1_${LRTAG[$B]} > runs/logs/${B}_const.log 2>&1
  stage const $B arm=T_r1_${LRTAG[$B]} spans=true > runs/logs/${B}_spans.log 2>&1
  stage const $B arm=T_r1_s1 > runs/logs/${B}_const_s1.log 2>&1
  # offsets trained directly (bias vectors only), at the best rate and with a second seed
  stage train $B cmd=train arm=T offset=true lr=${OLR[$B]} tag=_${OTAG[$B]} > runs/logs/${B}_train_offset.log 2>&1
  stage const $B arm=offset_T_${OTAG[$B]} > runs/logs/${B}_const_offset.log 2>&1
  stage train $B cmd=train arm=T offset=true lr=${OLR[$B]} seed=1 tag=_s1 > runs/logs/${B}_train_offset_s1.log 2>&1
  stage const $B arm=offset_T_s1 > runs/logs/${B}_const_offset_s1.log 2>&1
done
# layers, modules and strength of the rank-1 adapter (Qwen3.5-4B)
stage lora qwen4b audit=true ablate=true other=ctrlT_r1_lr10 > runs/logs/qwen4b_ablate.log 2>&1
echo MECHANISM DONE
