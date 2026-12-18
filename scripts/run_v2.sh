#!/usr/bin/env bash
# Run the v2 benchmark for one local model on the held-out hard test split.
# Usage: scripts/run_v2.sh llama3.1        (needs Ollama running with that model and nomic-embed-text)
#        scripts/run_v2.sh llama3.1 hybrid-extract   (re-run only the modes named, from scratch)
set -euo pipefail
# Safe to rerun after a crash: --resume skips histories already saved for this model.
model="${1:?give an Ollama model name, e.g. llama3.1}"
shift
modes="${*:-none keyword embedding hybrid hybrid-no-supersede hybrid-extract}"
resume=$([ $# -eq 0 ] && echo --resume || true)
export LLM_MODEL="$model" EXTRACTOR_MODEL="$model"
data=bench_out/test_hard.json
out=bench_out/test_results.json

[ -f "$data" ] || uv run jobhunt-bench generate --n 20 --seed 1 --split test --difficulty hard --out "$data"
for mode in $modes; do
  echo "== $model: $mode" >&2
  uv run jobhunt-bench run --data "$data" --out "$out" --model openai --embedder ollama --extractor ollama --mode "$mode" $resume
done
uv run jobhunt-bench report --results "$out" --out bench_out/test_report.md > /dev/null
echo "Done: bench_out/test_report.md" >&2
