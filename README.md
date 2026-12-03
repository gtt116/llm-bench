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
   python3 gen-varcap-trace.py varcap.jsonl 63      # rounds [max_model_len]
   ```

2. Replay it with closed-loop AIPerf, once per server config, same trace and
   seed (for example L1-only vs L1+L2 vs L1+L2+L3):

   ```bash
   TOKENIZER=/root/models/Qwen3-4B-Instruct-2507 \
   TRACE=varcap.jsonl PREFIX=varcap-l1 ./run-varcap.sh
   ```

3. Aggregate per turn and compare configs:

   ```bash
   python3 varcap-analysis.py varcap-l1.jsonl varcap-l2.jsonl
   ```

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
