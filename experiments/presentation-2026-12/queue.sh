#!/usr/bin/env bash
# Evidence runs for the 13 Jan 2027 presentation, one block after the other.
# A failing block is logged and the next one starts. On the DGX Spark:
#   nohup setsid bash experiments/presentation-2026-12/queue.sh \
#     > logs/presentation-queue.log 2>&1 &
# Run only some blocks with BLOCKS="mcp prompt".
set -uo pipefail
cd "$(dirname "$0")/../.."
M=experiments/presentation-2026-12
R=results/Enterprise-RAG
PY=.venv/bin/python

export RAG_ADAPTER_MODULES=examples.enterprise_rag_plugin.mcp_adapter
export ENTERPRISE_RAG_BLUEPRINT_PATH=$HOME/source/Enterprise_RAG_Blueprint
export HF_HUB_DISABLE_XET=1
# The DGX Spark is shared: keep the CPU-bound metrics (BERTScore runs on the
# CPU) to a few of its 20 cores and at low priority.
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
renice -n 10 $$ >/dev/null

step() { echo "$(date "+%F %T") $*"; }

record() {
  mkdir -p "$1"
  git rev-parse HEAD > "$1/git-commit.txt"
  git -C ../Enterprise_RAG_Blueprint rev-parse HEAD > "$1/blueprint-commit.txt"
  ollama list > "$1/ollama-list.txt"
}

bench() { # <run dir> <manifest> [worker args]
  local dir=$1 manifest=$2
  shift 2
  record "$dir"
  step "run $dir"
  $PY -m benchmark.worker run "$manifest" --keep-going --run-dir "$dir" "$@" \
    > "logs/$(basename "$dir").log" 2>&1
}

smoke() { # <name> <manifest> <expected configs> [check args]
  local dir copy manifest=$2 expected=$3
  dir="$R/presentation-smoke-$1-$(date +%m%d-%H%M%S)"
  copy="tmp/smoke-$(basename "$manifest")"
  shift 3
  sed -E 's/sample_size: [0-9]+/sample_size: 5/' "$manifest" > "$copy"
  bench "$dir" "$copy" --no-mlflow || return 1
  $PY "$M/check_smoke.py" "$dir" "$expected" "$@"
}

judge() { # <session dir> <name=run dir>...
  local session=$1 pair name pass
  shift
  for pair in "$@"; do
    name=${pair%%=*}
    mkdir -p "$session/$name/configs"
    find "${pair#*=}/configs" -type f ! -name "*_checkpoint.json" ! -name "*_qa.json" \
      -exec cp {} "$session/$name/configs/" \;
    echo "${pair#*=}" > "$session/$name/source.txt"
  done
  # The second pass only judges scores that are still missing.
  for pass in 1 2; do
    for pair in "$@"; do
      name=${pair%%=*}
      step "judge pass $pass $session/$name"
      $PY scripts/rescore_ragas.py "$session/$name" \
        >> "logs/$(basename "$session")-$name.log" 2>&1 || step "judge exit $? for $name"
    done
  done
}

compare() { # <out dir> <baseline report> <candidate report> <split>
  step "compare $1"
  $PY -m benchmark.regression compare \
    --question-set datasets/blueprint_regression/v1 --split "$4" \
    --criteria experiments/blueprint-regression/criteria.yaml \
    --baseline "$2" --best "$2" --candidate "$3" --out "$1" \
    > "logs/compare-$(basename "$1").log" 2>&1 || step "compare exit $?"
}

report() { # <run dir>
  find "$1/configs" -name "*.json" ! -name "*_checkpoint.json" ! -name "*_qa.json" | head -1
}

mcp_block() { # <name> <manifest> <server config>
  export MCP_ENABLED=true MCP_CONFIG_FILE=$3 INDEX_NAME=bench-mcp-host
  export VECTORDB_DIR=$HOME/.cache/blueprint-bench/vectordb-mcp-presentation
  if smoke "$1" "$2" 2 --needs-mcp-calls; then
    bench "$R/$1" "$2" || step "run exit $? for $1"
  else
    step "SMOKE FAILED, block $1 skipped"
  fi
}

server_config() { # <template name>  -> prints the generated config path
  local out="$HOME/.config/blueprint-bench/presentation_$1.json"
  mkdir -p "$(dirname "$out")"
  FRAMEWORK_DIR=$PWD envsubst '${FRAMEWORK_DIR}' \
    < "datasets/blueprint_mcp_host/$1.template.json" > "$out"
  echo "$out"
}

block_mcp() {
  mcp_block presentation-mcp-host-r1 "$M/mcp-host-1000.yaml" \
    "$(server_config blueprint_mcp_servers)"
  mcp_block presentation-mcp-trust-r1 "$M/mcp-trust-210.yaml" \
    "$(server_config blueprint_mcp_trust_servers)"
}

block_blueprint() {
  export MCP_ENABLED=false INDEX_NAME=bench-blueprint-rag
  export VECTORDB_DIR=$HOME/.cache/blueprint-bench/vectordb-rag
  local arm s=$R/presentation-blueprint-judged-r1
  # A fresh baseline so that latency is measured next to the candidates.
  for arm in baseline hybrid refinement-off; do
    bench "$R/presentation-blueprint-$arm-r1" "$M/blueprint-$arm.yaml" \
      || step "run exit $? for $arm"
  done
  judge "$s" \
    baseline="$R/presentation-blueprint-baseline-r1" \
    hybrid="$R/presentation-blueprint-hybrid-r1" \
    refinement-off="$R/presentation-blueprint-refinement-off-r1"
  for arm in hybrid refinement-off; do
    compare "$s/compare-$arm" "$(report "$s/baseline")" "$(report "$s/$arm")" dev
  done
}

block_prompt() {
  export MCP_ENABLED=false
  local dir=$R/presentation-prompt-techqa-r1
  bench "$dir" "$M/prompt-techqa-500.yaml" || step "run exit $?"
  # Both templates are configs of one run dir, so one session judges both.
  judge "$R/presentation-prompt-judged-r1" prompts="$dir"
}

block_holdout() {
  local s=$R/presentation-holdout-judged-r1
  judge "$s" \
    baseline="$R/regression-v1-baseline-holdout-r1" \
    current-best="$R/regression-v1-current-best-holdout-r1"
  compare "$s/compare" "$(report "$s/baseline")" "$(report "$s/current-best")" holdout
}

block_repeat() {
  mcp_block presentation-mcp-host-r2 "$M/mcp-host-1000.yaml" \
    "$(server_config blueprint_mcp_servers)"
}

block_holdout_refinement() {
  export MCP_ENABLED=false INDEX_NAME=bench-blueprint-rag
  export VECTORDB_DIR=$HOME/.cache/blueprint-bench/vectordb-rag
  local arm s=$R/presentation-holdout-refinement-judged-r1
  # Refinement-off passed on dev; a fresh holdout baseline is judged with it.
  for arm in baseline refinement-off; do
    bench "$R/presentation-holdout-$arm-r2" "$M/blueprint-$arm-holdout.yaml" \
      || step "run exit $? for $arm"
  done
  judge "$s" \
    baseline="$R/presentation-holdout-baseline-r2" \
    refinement-off="$R/presentation-holdout-refinement-off-r2"
  compare "$s/compare" "$(report "$s/baseline")" "$(report "$s/refinement-off")" holdout
}

for block in ${BLOCKS:-mcp blueprint prompt holdout repeat}; do
  step "=== block $block"
  ("block_$block") || step "block $block exit $?"
done
# Follow-ups decided while the queue runs, e.g. a reranker repeat.
if [ -z "${BLOCKS:-}" ] && [ -f tmp/queue-extra.sh ]; then
  step "=== extra"
  bash tmp/queue-extra.sh
fi
step "done"
