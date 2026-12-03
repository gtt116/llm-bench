#!/usr/bin/env python3
"""Generate a variable-capacity workload trace (bailian_trace format).

Each session is an append-only chain: turn r repeats turn r-1 hashes and adds
`inc` tokens, so every turn is a 100% prefix hit until the KV pool overflows.
OSL=1 isolates the prefill-savings variable (no decode ITL signal by design).

Default 63 rounds = maximum for max-model-len 131072 (2048*63 + 1 < 131072).
"""
import json
import sys


def gen(path, sessions=20, rounds=63, inc=2048, osl=1, block=16,
        max_model_len=131072, kv_bytes_per_token=144):
    assert inc % block == 0
    blocks_per_turn = inc // block
    # Keep 40 tokens of headroom for the chat template.
    assert inc * rounds + osl + 40 < max_model_len
    rows = []
    for s in range(sessions):
        base = s * 100000  # disjoint hash ranges between sessions
        for r in range(1, rounds + 1):
            rows.append({
                "chat_id": base + r,
                "parent_chat_id": (base + r - 1) if r > 1 else -1,
                "timestamp": round((r - 1) * 60 + s * 0.01, 3),
                "input_length": inc * r,
                "output_length": osl,
                "type": "text",
                "turn": r,
                "hash_ids": [base + b for b in range(blocks_per_turn * r)],
            })
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    ws = sessions * inc * rounds
    print(f"{path}: {len(rows)} requests | {sessions} sessions x {rounds} rounds "
          f"| max input {inc*rounds}+{osl} tok | final WS {ws} tok "
          f"(~{ws * kv_bytes_per_token / 2**30:.1f} GiB KV)")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "varcap.jsonl"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 63
    max_len = int(sys.argv[3]) if len(sys.argv) > 3 else 131072
    gen(out, rounds=rounds, max_model_len=max_len)
