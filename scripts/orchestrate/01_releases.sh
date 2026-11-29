#!/bin/bash
# Offset split of every release and non-decision control, residual-state shifts, full-set runs, weight survey (RQ1, RQ3).
# Stage outputs: runs/pilots<tag>/A_split[full]_<repo>.jsonl, runs/shift<tag>/<repo>.npz, runs/survey/<repo>.json.
# A split whose output exists is skipped (--set run.force=true recomputes). Long: start detached
# (setsid nohup scripts/orchestrate/01_releases.sh > runs/logs/01.log 2>&1 < /dev/null & disown).
source "$(dirname "$0")/lib.sh"
set -x
Q4="h2oai/h2o-lightning-4b zackyalgiffari/nexus-decision-4b EpochEcho/decision-4b-preview Nullmega/decision-qwen3.5-4B_lora
    vllm-sr/d3-mini internlm/Intern-Decision-4B torchcast-ai/torchcast-decision-4b MachinePulseAI/karpo-decision-4B
    akiray1/qwen3.5-4b-decision-bbh-1m-cosine-epoch2 qhoenix/zils-mini-decision-t6p
    startlux-models/StartLux-Decision-v1.1-4B-Instant startlux-models/StartLux-Decision-v1.1-4B-AutoThink rycerzes/Qwen3.5-4B-Decision"
Q2="startlux-models/StartLux-Decision-v1.1-2B-Instant MachinePulseAI/karpo-decision-2B vllm-sr/d3-nano baselabs/joey-1
    PelaAI/KnowLine-2B-Gen1 jeff-legacy/Jeff-Qwen3.5-2B alibiserikbay/JevK5-2B devops-thiago/classone-qwen3.5-2b
    teximal/fort-1-2b uneeverse/unee-2b chaoliangUNSW/Jev-Style-2B-Decision-v4 chaoliangUNSW/Jev-Style-2B-Decision-v3
    chaoliangUNSW/Jev-Style-2B-Decision-v4.2"
G4="h2oai/h2o-lightning-e4b abacusai/Smaug-Decisions Worthify/Decision-1-E4B
    johannhartmann/gemma-4-E4B-it-unsloth-bnb-4bit_qlora_typed-decisions-de Remek/basal-omni-1.0-mini
    devops-thiago/classone-gemma4-e4b Darkrider/nirnaya-flash-1.0 pragmaticfrontier/jez-large-1.0.0 Ajeet-001/nischay-1
    PNPM244/linne-sprout-1-0 avrik-ai/Avrik-Lite-4B oidlabs/cue-reflex-4B"
C4="ccore/Qwen3.5-4B-3D-Coder huihui-ai/Huihui-Qwen3.5-4B-abliterated xtools-at/DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic
    jica98/qwen3.5-4B-super-coder"
C2="AlioLeuchtmann/qwen-3.5-sql-27B-Distill-2B OpenMed/Qwen3.5-2B-MedVL huihui-ai/Huihui-Qwen3.5-2B-abliterated empero-ai/Qwen3.8-2B-Distill"
CG="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 tencent/ContextPilot-E4B noman-asif/Gemma-4-E4B-Arabic-It huihui-ai/Huihui-gemma-4-E4B-it-abliterated"

# weight survey (CPU)
stage survey qwen4b repos="$(list $Q4)" > runs/logs/survey_qwen4b.log 2>&1
stage survey qwen2b repos="$(list $Q2)" > runs/logs/survey_qwen2b.log 2>&1
stage survey gemma repos="$(list $G4)" > runs/logs/survey_gemma.log 2>&1
# offset split on the 3,557-evaluation sample
stage split qwen4b repos="$(list $Q4 $C4)" > runs/logs/split_qwen4b.log 2>&1
stage split qwen2b repos="$(list $Q2 $C2)" > runs/logs/split_qwen2b.log 2>&1
stage split gemma repos="$(list $G4 $CG)" > runs/logs/split_gemma.log 2>&1
# residual-state shifts for the direction analysis (96 prompts; large .npz files)
stage split qwen4b shift=true repos="$(list h2oai/h2o-lightning-4b vllm-sr/d3-mini EpochEcho/decision-4b-preview \
  zackyalgiffari/nexus-decision-4b Nullmega/decision-qwen3.5-4B_lora internlm/Intern-Decision-4B torchcast-ai/torchcast-decision-4b \
  MachinePulseAI/karpo-decision-4B startlux-models/StartLux-Decision-v1.1-4B-Instant rycerzes/Qwen3.5-4B-Decision $C4)" \
  > runs/logs/shift_qwen4b.log 2>&1
stage split qwen2b shift=true repos="$(list startlux-models/StartLux-Decision-v1.1-2B-Instant PelaAI/KnowLine-2B-Gen1 \
  vllm-sr/d3-nano teximal/fort-1-2b jeff-legacy/Jeff-Qwen3.5-2B uneeverse/unee-2b baselabs/joey-1 MachinePulseAI/karpo-decision-2B $C2)" \
  > runs/logs/shift_qwen2b.log 2>&1
stage split gemma shift=true repos="$(list h2oai/h2o-lightning-e4b abacusai/Smaug-Decisions Ajeet-001/nischay-1 \
  PNPM244/linne-sprout-1-0 oidlabs/cue-reflex-4B Remek/basal-omni-1.0-mini $CG)" > runs/logs/shift_gemma.log 2>&1
# full item set (7,356 evaluations) for seven headline releases
FULL=(per=100000 ih=100000 tag=full modes=base,full,offset,offset2,centered)
stage split qwen4b "${FULL[@]}" repos="$(list vllm-sr/d3-mini startlux-models/StartLux-Decision-v1.1-4B-Instant MachinePulseAI/karpo-decision-4B)" > runs/logs/fullset_qwen4b.log 2>&1
stage split qwen2b "${FULL[@]}" repos="$(list startlux-models/StartLux-Decision-v1.1-2B-Instant PelaAI/KnowLine-2B-Gen1)" > runs/logs/fullset_qwen2b.log 2>&1
stage split gemma "${FULL[@]}" repos="$(list h2oai/h2o-lightning-e4b abacusai/Smaug-Decisions)" > runs/logs/fullset_gemma.log 2>&1
echo RELEASES DONE
