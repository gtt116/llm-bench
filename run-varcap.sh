#!/bin/bash
# Variable-capacity benchmark driver: closed-loop AIPerf replay of an
# append-only prefix trace, exporting per-request results for per-turn analysis.
#
# Required env:
#   TOKENIZER  local model/tokenizer path
#   TRACE      trace jsonl produced by gen-varcap-trace.py
# Optional env (defaults shown):
#   AIPERF=aiperf  MODEL=qwen3-4b  URL=http://127.0.0.1:18000
#   CONCURRENCY=20  REQUEST_COUNT=<trace line count>  SEED=20261202  PREFIX=varcap
#
# Run once per server config (L1-only vs +L2 vs +L3) with the same trace and
# seed, then compare with varcap-analysis.py.
set -euo pipefail

AIPERF=${AIPERF:-aiperf}
MODEL=${MODEL:-qwen3-4b}
TOKENIZER=${TOKENIZER:?set TOKENIZER to the local model path}
URL=${URL:-http://127.0.0.1:18000}
TRACE=${TRACE:?set TRACE to the trace jsonl}
CONCURRENCY=${CONCURRENCY:-20}
REQUEST_COUNT=${REQUEST_COUNT:-$(wc -l < "$TRACE")}
SEED=${SEED:-20261202}
PREFIX=${PREFIX:-varcap}

# --no-fixed-schedule keeps closed-loop dispatch: trace timestamps would
# auto-promote to timestamp replay and void --concurrency.
# --ignore-trace-delays strips timestamps in the loader (back-to-back load).
"$AIPERF" profile \
  --model "$MODEL" \
  --tokenizer "$TOKENIZER" \
  --url "$URL" \
  --endpoint-type chat --streaming \
  --custom-dataset-type bailian_trace \
  --input-file "$TRACE" \
  --ignore-trace-delays \
  --no-fixed-schedule \
  --concurrency "$CONCURRENCY" \
  --request-count "$REQUEST_COUNT" \
  --random-seed "$SEED" \
  --profile-export-prefix "$PREFIX"
