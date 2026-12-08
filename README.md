# llm-bench: variable-capacity KV cache benchmark

## Requirements

Python 3.9+ stdlib for the trace generator and analyzer; AIPerf
(`pip install aiperf`) for the replay driver.

Sweeps the **working-set / pool-capacity axis** instead of concurrency: each
turn grows the working set by `sessions x inc` tokens, so hit rate, TTFT, and
prefill throughput become a function of KV capacity. This is the methodology
behind the Mooncake Store tiering benchmarks (HBM -> host DRAM -> store ->
NVMe), reproduced with AIPerf against vLLM.

## Method

1. Generate an append-only multi-turn trace (100% prefix reuse within each
   session, disjoint hash ranges between sessions, `output_length=1` so the
   measured win is pure prefill savings).

   ```bash
   python3 gen-varcap-trace.py varcap.jsonl 63 --sessions 4 --inc 2048
   ```

   Size for the pool under test: the working set grows `sessions x inc`
   tokens per turn, so the crossing lands mid-run when
   `sessions x inc x (rounds / 2) ~= pool_tokens`.

2. Replay it with closed-loop AIPerf, once per server config, same trace and
   seed (for example L1-only vs L1+L2 vs L1+L2+L3):

   ```bash
   TOKENIZER=/path/to/local/model \
   TRACE=varcap.jsonl PREFIX=varcap-l1 FLUSH_CACHE=1 ./run-varcap.sh
   ```

   To also diagnose the server from its `/metrics` endpoint during the run:

   ```bash
   METRICS_URL=http://127.0.0.1:18000/metrics \
     TOKENIZER=/path/to/local/model \
     TRACE=varcap.jsonl PREFIX=varcap-l1 FLUSH_CACHE=1 ./run-varcap.sh
   ```

   `run-varcap.sh` captures one snapshot before the replay and one after, then
   writes `<PREFIX>-metrics.json`. Pass `METRICS_MODEL=<model_name>` when the
   endpoint exposes multiple models.

   `FLUSH_CACHE=1` POSTs `<URL>/reset_prefix_cache?reset_external=true`
   before the run (vLLM dev-mode endpoint, requires the server to set
   `VLLM_SERVER_DEV_MODE=1`). Without it, consecutive configs share the
   surviving L1 prefix cache and the second run starts with a hit rate that
   is impossible for a cold turn -- the A/B comparison is contaminated. The
   reset returns `success=false` while requests or offload transfers still
   hold blocks; `run-varcap.sh` retries up to 5 times.

   AIPerf writes results under `./artifacts/<model>-<endpoint>-concurrency<N>/`
   (relative to the CWD of the run), not next to the trace.

3. Aggregate per turn and compare configs:

   ```bash
   python3 varcap-analysis.py varcap-l1.jsonl varcap-l2.jsonl
   ```

## Metrics diagnosis

`metrics-analysis.py` adds an `llm-lens`-style diagnosis to a benchmark run. It
parses vLLM Prometheus exposition from a URL or saved file, computes queue,
KV-cache, TTFT/TPOT, preemption, error, and prefix-cache signals, then reports
one likely bottleneck with evidence and suggested fixes:

```bash
python3 metrics-analysis.py http://127.0.0.1:18000/metrics
python3 metrics-analysis.py after.txt --baseline before.txt --json
```

Without `--baseline`, counters and histograms are lifetime values. With a
baseline snapshot, the analyzer differences counters and histogram buckets to
approximate the benchmark window. Rule thresholds and the attribution priority
follow `llm-lens` 0.3.0.

## Reading the curve

- Turns below pool capacity: configs must overlap (self-check; divergence
  there means implementation overhead, not tier benefit).
- Crossing turn: working set exceeds the KV pool; L1-only hit rate collapses
  and TTFT grows linearly with prefix length.
- A working tier keeps hit rate flat and TTFT creeping instead of collapsing
  after the crossing.

## Notes

- `run-varcap.sh` needs `--no-fixed-schedule`: trace timestamps otherwise
  auto-promote to timestamp replay and void `--concurrency`.
- The KV size estimate in the generator assumes `kv_bytes_per_token=144`
  (Qwen3-4B, TP2); override by passing a different value to `gen()`.
- `WS_tok` in the analysis output is the unique KV footprint of the turn
  (sum of turn prompt tokens; chat-template overhead is negligible).
- Turn labels follow AIPerf's `turn_index` (0-based on AIPerf 0.14.0).
- AIPerf omits usage fields whose value is 0 (e.g. `cached_tokens` on a cold
  turn); the analyzer treats them as 0.
