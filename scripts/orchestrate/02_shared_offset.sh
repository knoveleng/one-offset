#!/bin/bash
# Saved offsets, Shared Offset, swaps (leave-one-out), number of releases averaged, scaled exception offsets (RQ2).
# Stage outputs: runs/bias<tag>/<repo>.pt, runs/pilots<tag>/A_uoffset[_kcurve|_scaled].jsonl.
source "$(dirname "$0")/lib.sh"
set -x
Q4="h2oai/h2o-lightning-4b vllm-sr/d3-mini EpochEcho/decision-4b-preview zackyalgiffari/nexus-decision-4b
    torchcast-ai/torchcast-decision-4b startlux-models/StartLux-Decision-v1.1-4B-Instant rycerzes/Qwen3.5-4B-Decision
    MachinePulseAI/karpo-decision-4B"
Q2="startlux-models/StartLux-Decision-v1.1-2B-Instant PelaAI/KnowLine-2B-Gen1 vllm-sr/d3-nano teximal/fort-1-2b
    jeff-legacy/Jeff-Qwen3.5-2B uneeverse/unee-2b"
G4="h2oai/h2o-lightning-e4b abacusai/Smaug-Decisions Ajeet-001/nischay-1 PNPM244/linne-sprout-1-0 oidlabs/cue-reflex-4B
    Remek/basal-omni-1.0-mini"
X2="baselabs/joey-1 MachinePulseAI/karpo-decision-2B"
stage split qwen4b save_bias=true repos="$(list $Q4)" > runs/logs/savebias_qwen4b.log 2>&1
stage split qwen2b save_bias=true repos="$(list $Q2 $X2)" > runs/logs/savebias_qwen2b.log 2>&1
stage split gemma save_bias=true repos="$(list $G4)" > runs/logs/savebias_gemma.log 2>&1
stage uoffset qwen4b models="$(list $Q4)" loo="$(list h2oai/h2o-lightning-4b vllm-sr/d3-mini MachinePulseAI/karpo-decision-4B)" \
  > runs/logs/uoffset_qwen4b.log 2>&1
stage uoffset qwen4b models="$(list $Q4)" kcurve=true out=A_uoffset_kcurve.jsonl > runs/logs/kcurve_qwen4b.log 2>&1
stage uoffset qwen2b models="$(list $Q2)" \
  loo="$(list startlux-models/StartLux-Decision-v1.1-2B-Instant PelaAI/KnowLine-2B-Gen1 vllm-sr/d3-nano)" > runs/logs/uoffset_qwen2b.log 2>&1
stage uoffset qwen2b models="$(list $X2)" out=A_uoffset_scaled.jsonl \
  scaled="$(list baselabs/joey-1@1.0 baselabs/joey-1@0.5 baselabs/joey-1@0.25 MachinePulseAI/karpo-decision-2B@1.0 \
  MachinePulseAI/karpo-decision-2B@0.5 MachinePulseAI/karpo-decision-2B@0.25)" > runs/logs/scaled_qwen2b.log 2>&1
stage uoffset gemma models="$(list $G4)" \
  loo="$(list h2oai/h2o-lightning-e4b Ajeet-001/nischay-1 PNPM244/linne-sprout-1-0)" > runs/logs/uoffset_gemma.log 2>&1
echo SHARED OFFSET DONE
