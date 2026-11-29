# Sourced by the orchestration scripts. Run from the repository root on the GPU box.
#   stage <stage> <base> key=value ...   ->  python -m pipeline.cli <stage> --set run.base=<base> --set defaults.<stage>.key=value ...
#   list a b c                           ->  ["a", "b", "c"]   (a YAML list for a --set value)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH=$PWD/.pylib:$PWD HF_HOME=/workspace/.cache/huggingface PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stage() {
  local name=$1 base=$2; shift 2
  local sets=(--set "run.base=$base")
  for kv in "$@"; do sets+=(--set "defaults.$name.$kv"); done
  python -m pipeline.cli "$name" "${sets[@]}"
}
list() { local out="[" sep=""; for x in "$@"; do out+="$sep\"$x\""; sep=", "; done; echo "$out]"; }
