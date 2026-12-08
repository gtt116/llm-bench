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
#   FLUSH_CACHE=0  POST $URL/reset_prefix_cache?reset_external=true before the
#                  run (vLLM dev-mode endpoint; clears L1 + external/connector
#                  cache so consecutive configs start cold and comparable)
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
FLUSH_CACHE=${FLUSH_CACHE:-0}

if [ "$FLUSH_CACHE" = "1" ]; then
    # vLLM dev-mode endpoint; retries while requests/offload transfers hold
    # blocks (returns success=false).
    flush_url="$URL/reset_prefix_cache?reset_external=true"
    for attempt in 1 2 3 4 5; do
        if curl -fsS -X POST "$flush_url" | grep -q '"success":true'; then
            echo "prefix cache flushed: $flush_url"
            break
        fi
        [ "$attempt" = 5 ] && { echo "cache flush failed after 5 attempts" >&2; exit 1; }
        sleep 2
    done
fi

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
