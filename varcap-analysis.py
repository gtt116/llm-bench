#!/usr/bin/env python3
"""Per-turn aggregation of AIPerf variable-capacity results.

Groups per-request records by metadata.turn_index and prints, per config:
working-set tokens, TTFT avg/p99, and prompt cache-read ratio. With 2+ configs,
prints a turn-by-turn TTFT speedup table (config1 / config2).

Reading the curve: turns below pool capacity must overlap across configs
(self-check); the divergence turn is where WS crosses the KV pool; a tier that
works keeps hit rate flat instead of collapsing after the crossing.
"""
import json
import statistics
import sys


def val(metrics, key):
    # AIPerf omits usage fields whose value is 0 (e.g. cached_tokens on a
    # cold turn), so treat missing as 0 instead of crashing.
    v = metrics.get(key)
    return v["value"] if v else 0.0


def load(path):
    # Error/skipped records carry no TTFT; skip them instead of crashing.
    by = {}
    skipped = 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m = r["metrics"]
            if "time_to_first_token" not in m:
                skipped += 1
                continue
            t = r["metadata"]["turn_index"]
            by.setdefault(t, []).append((
                m["time_to_first_token"]["value"],
                val(m, "usage_prompt_tokens"),
                val(m, "usage_prompt_cache_read_tokens"),
            ))
    if skipped:
        print(f"{path}: skipped {skipped} record(s) without TTFT")
    return by


def analyze(name, by):
    out = {}
    print("%-24s %-4s %-9s %-10s %-10s %-8s" %
          ("config", "turn", "WS_tok", "ttft_avg", "ttft_p99", "cache_rd"))
    for t in sorted(by):
        v = by[t]
        tt = sorted(x[0] for x in v)
        pr = sum(x[1] for x in v)
        ca = sum(x[2] for x in v)
        # Append-only disjoint sessions: unique KV footprint of the turn
        # (template overhead of a few tokens per request is negligible).
        ws = pr
        avg = statistics.mean(tt)
        p99 = tt[max(0, int(len(tt) * 0.99) - 1)]
        rd = 100.0 * ca / pr if pr else 0.0
        out[t] = (avg, p99, rd)
        print("%-24s %-4d %-9d %-10.2f %-10.2f %-8.1f" %
              (name, t, ws, avg, p99, rd))
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: varcap-analysis.py RESULT.jsonl [RESULT2.jsonl ...]")
    results = {}
    for path in sys.argv[1:]:
        name = path.rsplit("/", 1)[-1].removesuffix(".jsonl")
        results[name] = analyze(name, load(path))
    if len(results) >= 2:
        names = list(results)
        base, other = names[0], names[1]
        print("\nspeedup = %s / %s (ttft_avg)" % (base, other))
        for t in sorted(results[base]):
            if t in results[other]:
                a, b = results[base][t][0], results[other][t][0]
                print("%-4d %-10.2f %-10.2f %-10.2fx" %
                      (t, a, b, a / b if b else 0.0))


if __name__ == "__main__":
    main()
