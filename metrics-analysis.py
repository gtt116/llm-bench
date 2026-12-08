#!/usr/bin/env python3
"""Diagnose a vLLM server from Prometheus /metrics exposition.

Reads a metrics URL or saved exposition file, extracts the signals llm-bench
cares about (queue, KV cache, TTFT/TPOT, preemption, errors, prefix cache),
and prints a likely bottleneck with evidence. Rule semantics and thresholds
follow llm-lens 0.3.0.

Examples:
  metrics-analysis.py http://host:8000/metrics
  metrics-analysis.py after.txt --baseline before.txt --json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


METRIC_RE = re.compile(
    r'^\s*(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)'
    r'(?:\{(?P<labels>[^}]*)\})?'
    r'\s+(?P<value>[^\s]+)'
    r'(?:\s+(?P<timestamp>[^\s]+))?\s*$'
)
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*"((?:\\.|[^"\\])*)"')


@dataclass
class Sample:
    name: str
    labels: dict[str, str]
    value: float


@dataclass
class Snapshot:
    mode: str = "scrape"
    window: str = "lifetime"
    running: Optional[float] = None
    waiting: Optional[float] = None
    kv_cache: Optional[float] = None
    prompt_tps: Optional[float] = None
    gen_tps: Optional[float] = None
    preemptions: Optional[float] = None
    success_total: Optional[float] = None
    error_total: Optional[float] = None
    abort_total: Optional[float] = None
    prefix_hits: Optional[float] = None
    prefix_queries: Optional[float] = None
    ttft_p95: Optional[float] = None
    tpot_p95: Optional[float] = None
    queue_p95: Optional[float] = None


@dataclass
class Finding:
    rule: str
    title: str
    severity: str
    confidence: str
    evidence: list[str] = field(default_factory=list)


@dataclass
class Diagnosis:
    target: str
    mode: str
    window: str
    health: str
    likely_bottleneck: str
    confidence: str
    interpretation: str
    actions: list[str]
    checks: list[Finding]
    snapshot: Snapshot


def _unescape(value: str) -> str:
    return (
        value.replace(r'\"', '"')
        .replace(r'\\', '\\')
        .replace(r'\n', '\n')
        .replace(r'\t', '\t')
    )


def parse_exposition(text: str) -> list[Sample]:
    samples: list[Sample] = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        match = METRIC_RE.match(line)
        if not match:
            continue
        labels = {
            key: _unescape(val)
            for key, val in LABEL_RE.findall(match.group('labels') or '')
        }
        try:
            value = float(match.group('value'))
        except ValueError:
            continue
        if math.isnan(value):
            continue
        samples.append(Sample(match.group('name'), labels, value))
    return samples


def load_text(source: str, timeout: float) -> str:
    if source.startswith(('http://', 'https://')):
        request = urllib.request.Request(
            source, headers={'Accept': 'text/plain'}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset() or 'utf-8'
            return response.read().decode(charset, errors='replace')
    return Path(source).read_text(encoding='utf-8')


def _filtered(samples: list[Sample], model: Optional[str]) -> list[Sample]:
    if not model:
        return samples
    return [s for s in samples if s.labels.get('model_name') == model]


def _sum(samples: list[Sample]) -> Optional[float]:
    if not samples:
        return None
    return sum(s.value for s in samples)


def _max(samples: list[Sample]) -> Optional[float]:
    if not samples:
        return None
    return max(s.value for s in samples)


def _counter_delta(current: Optional[float], baseline: Optional[float]) -> Optional[float]:
    if current is None:
        return None
    if baseline is None or current < baseline:
        return current
    return current - baseline


def _bucket_delta(
    current: dict[str, list[tuple[float, float]]],
    baseline: Optional[dict[str, list[tuple[float, float]]]],
) -> dict[str, list[tuple[float, float]]]:
    if baseline is None:
        return current
    out: dict[str, list[tuple[float, float]]] = {}
    base_by_name = {
        name: {le: count for le, count in buckets}
        for name, buckets in baseline.items()
    }
    for name, buckets in current.items():
        base = base_by_name.get(name, {})
        adjusted = []
        for le, count in buckets:
            prev = base.get(le, 0.0)
            adjusted.append((le, count - prev if count >= prev else count))
        out[name] = adjusted
    return out


def _histograms(samples: list[Sample]) -> dict[str, list[tuple[float, float]]]:
    grouped: dict[str, dict[float, float]] = defaultdict(lambda: defaultdict(float))
    for sample in samples:
        if not sample.name.endswith('_bucket'):
            continue
        le = sample.labels.get('le')
        if le is None:
            continue
        try:
            bound = math.inf if le in ('+Inf', 'Inf', 'inf') else float(le)
        except ValueError:
            continue
        base = sample.name[:-len('_bucket')]
        grouped[base][bound] += sample.value
    return {
        name: sorted(buckets.items()) for name, buckets in grouped.items()
    }


def _quantile(
    buckets: list[tuple[float, float]], q: float
) -> Optional[float]:
    if not buckets:
        return None
    ordered = sorted(buckets, key=lambda pair: pair[0])
    total = ordered[-1][1]
    if total <= 0:
        return None
    rank = q * total
    prev_bound, prev_count = 0.0, 0.0
    for bound, count in ordered:
        if math.isinf(bound):
            return prev_bound if prev_bound > 0 else None
        if count >= rank:
            if count == prev_count:
                return bound
            return prev_bound + (bound - prev_bound) * (
                (rank - prev_count) / (count - prev_count)
            )
        prev_bound, prev_count = bound, count
    return None


def build_snapshot(
    samples: list[Sample], baseline_samples: Optional[list[Sample]] = None
) -> Snapshot:
    def by_name(name: str) -> list[Sample]:
        return [s for s in samples if s.name == name]

    def baseline_by_name(name: str) -> Optional[float]:
        if baseline_samples is None:
            return None
        vals = [s.value for s in baseline_samples if s.name == name]
        return sum(vals) if vals else None

    def labeled(name: str, label: str, value: str) -> list[Sample]:
        return [s for s in by_name(name) if s.labels.get(label) == value]

    def baseline_labeled(
        name: str, label: str, value: str
    ) -> Optional[float]:
        if baseline_samples is None:
            return None
        vals = [
            s.value
            for s in baseline_samples
            if s.name == name and s.labels.get(label) == value
        ]
        return sum(vals) if vals else None

    hist_current = _histograms(samples)
    hist_baseline = _histograms(baseline_samples) if baseline_samples else None
    hist = _bucket_delta(hist_current, hist_baseline)

    ttft = hist.get('vllm:time_to_first_token_seconds', [])
    tpot = hist.get('vllm:request_time_per_output_token_seconds', [])
    queue = hist.get('vllm:request_queue_time_seconds', [])

    return Snapshot(
        mode='scrape',
        window='delta' if baseline_samples is not None else 'lifetime',
        running=_sum(by_name('vllm:num_requests_running')),
        waiting=_sum(by_name('vllm:num_requests_waiting')),
        kv_cache=_max(by_name('vllm:kv_cache_usage_perc')),
        prompt_tps=_sum(by_name('vllm:prompt_tokens_per_second')),
        gen_tps=_sum(by_name('vllm:generation_tokens_per_second')),
        preemptions=_counter_delta(
            _sum(by_name('vllm:num_preemptions_total')),
            baseline_by_name('vllm:num_preemptions_total'),
        ),
        success_total=_counter_delta(
            _sum(labeled('vllm:request_success_total', 'finished_reason', 'stop')),
            baseline_labeled(
                'vllm:request_success_total', 'finished_reason', 'stop'
            ),
        ),
        error_total=_counter_delta(
            _sum(labeled('vllm:request_success_total', 'finished_reason', 'error')),
            baseline_labeled(
                'vllm:request_success_total', 'finished_reason', 'error'
            ),
        ),
        abort_total=_counter_delta(
            _sum(labeled('vllm:request_success_total', 'finished_reason', 'abort')),
            baseline_labeled(
                'vllm:request_success_total', 'finished_reason', 'abort'
            ),
        ),
        prefix_hits=_counter_delta(
            _sum(by_name('vllm:prefix_cache_hits_total')),
            baseline_by_name('vllm:prefix_cache_hits_total'),
        ),
        prefix_queries=_counter_delta(
            _sum(by_name('vllm:prefix_cache_queries_total')),
            baseline_by_name('vllm:prefix_cache_queries_total'),
        ),
        ttft_p95=_quantile(ttft, 0.95),
        tpot_p95=_quantile(tpot, 0.95),
        queue_p95=_quantile(queue, 0.95),
    )


def _ladder(signals: int) -> str:
    if signals >= 3:
        return 'high'
    if signals == 2:
        return 'medium'
    return 'low'


def run_rules(s: Snapshot) -> list[Finding]:
    findings: list[Finding] = []

    if s.kv_cache is not None and s.kv_cache >= 0.90:
        conf = 'high' if (s.waiting or 0) > 0 else 'medium'
        evidence = [f'kv_cache_usage_perc: {s.kv_cache:.1%} ≥ 90%']
        if (s.waiting or 0) > 0:
            evidence.append(f'num_requests_waiting: {s.waiting:g}')
        findings.append(
            Finding('kv_cache_pressure', 'KV cache pressure', 'critical', conf, evidence)
        )

    if s.preemptions is not None and s.preemptions > 0:
        conf = 'high' if (s.kv_cache or 0) >= 0.80 else 'medium'
        evidence = [f'num_preemptions_total: {s.preemptions:g} > 0']
        if s.kv_cache is not None:
            evidence.append(f'kv_cache_usage_perc: {s.kv_cache:.1%}')
        findings.append(
            Finding('preemption_pressure', 'Preemption pressure', 'warning', conf, evidence)
        )

    if s.waiting is not None and s.waiting > 5:
        conf = 'high' if (s.running or 0) > 50 else 'low'
        evidence = [f'num_requests_waiting: {s.waiting:g} > 5']
        if s.running is not None:
            evidence.append(f'num_requests_running: {s.running:g}')
        findings.append(
            Finding('queue_pressure', 'Queue pressure', 'warning', conf, evidence)
        )

    if s.queue_p95 is not None and s.queue_p95 >= 1.0:
        conf = 'high' if (s.waiting or 0) > 0 else 'low'
        findings.append(
            Finding(
                'queue_latency',
                'High queue latency',
                'warning',
                conf,
                [f'request_queue_time p95: {s.queue_p95:.2f}s ≥ 1.00s'],
            )
        )

    if s.ttft_p95 is not None and s.ttft_p95 >= 2.0:
        tpot_ok = s.tpot_p95 is not None and s.tpot_p95 < 0.2
        waiting = (s.waiting or 0) > 0
        conf = _ladder(1 + int(tpot_ok) + int(waiting))
        evidence = [f'time_to_first_token p95: {s.ttft_p95:.2f}s ≥ 2.00s']
        if tpot_ok:
            evidence.append(f'tpot p95: {s.tpot_p95:.3f}s (normal)')
        if waiting:
            evidence.append(f'num_requests_waiting: {s.waiting:g}')
        findings.append(
            Finding('ttft_bottleneck', 'High TTFT', 'warning', conf, evidence)
        )

    if s.tpot_p95 is not None and s.tpot_p95 >= 0.2:
        gen_low = s.gen_tps is not None and s.gen_tps < 50
        ttft_ok = s.ttft_p95 is not None and s.ttft_p95 < 2.0
        conf = _ladder(1 + int(gen_low) + int(ttft_ok))
        evidence = [f'tpot p95: {s.tpot_p95:.3f}s ≥ 0.20s']
        if gen_low:
            evidence.append(
                f'generation_tokens_per_second: {s.gen_tps:.1f} < 50'
            )
        if ttft_ok:
            evidence.append(f'ttft p95: {s.ttft_p95:.2f}s (normal)')
        findings.append(
            Finding('tpot_bottleneck', 'High TPOT', 'warning', conf, evidence)
        )

    if (s.prompt_tps is not None or s.gen_tps is not None) and (s.waiting or 0) == 0:
        prompt_low = s.prompt_tps is not None and s.prompt_tps < 10
        gen_low = s.gen_tps is not None and s.gen_tps < 50
        if prompt_low or gen_low:
            running = s.running or 0
            if running > 0:
                conf = (
                    'medium'
                    if (prompt_low and gen_low) or running < 2
                    else 'low'
                )
                evidence = []
                if prompt_low:
                    evidence.append(
                        f'prompt_tokens_per_second: {s.prompt_tps:.1f} < 10'
                    )
                if gen_low:
                    evidence.append(
                        f'generation_tokens_per_second: {s.gen_tps:.1f} < 50'
                    )
                findings.append(
                    Finding(
                        'low_throughput', 'Low throughput', 'warning', conf, evidence
                    )
                )

    if (
        s.success_total is not None
        or s.error_total is not None
        or s.abort_total is not None
    ):
        successes = s.success_total or 0
        errors = s.error_total or 0
        aborts = s.abort_total or 0
        total = successes + errors + aborts
        if total > 0:
            error_rate = errors / total
            abort_rate = aborts / total
            if error_rate >= 0.05:
                conf = 'high' if abort_rate >= 0.10 else 'low'
                findings.append(
                    Finding(
                        'error_rate',
                        'High error rate',
                        'critical',
                        conf,
                        [f'error rate: {error_rate:.1%} ≥ 5%'],
                    )
                )
            elif abort_rate >= 0.10:
                findings.append(
                    Finding(
                        'abort_rate',
                        'High abort rate',
                        'warning',
                        'low',
                        [f'abort rate: {abort_rate:.1%} ≥ 10%'],
                    )
                )

    if s.prefix_queries is not None and s.prefix_queries > 0:
        hit_rate = (s.prefix_hits or 0) / s.prefix_queries
        if hit_rate < 0.50:
            conf = 'high' if hit_rate < 0.20 else 'medium'
            findings.append(
                Finding(
                    'prefix_cache_efficiency',
                    'Low prefix cache hit rate',
                    'warning',
                    conf,
                    [f'prefix cache hit rate: {hit_rate:.1%} < 50%'],
                )
            )

    return findings


def health_of(findings: list[Finding]) -> str:
    if any(f.severity == 'critical' for f in findings):
        return 'critical'
    if findings:
        return 'warning'
    return 'ok'


def assess(
    findings: list[Finding], snapshot: Snapshot
) -> tuple[str, str, str, list[str]]:
    fired = {finding.rule for finding in findings}
    running = snapshot.running or 0
    waiting = snapshot.waiting or 0

    if 'error_rate' in fired:
        return (
            'error_issue',
            'high',
            'The server is returning errors; inspect logs before trusting benchmark numbers.',
            ['Check vLLM server logs for crash, OOM, or request validation errors'],
        )
    if 'kv_cache_pressure' in fired:
        return (
            'kv_cache_saturation',
            'high',
            'KV cache headroom is exhausted; requests are likely waiting or being preempted.',
            [
                'Reduce max_num_seqs or max_num_batched_tokens',
                'Route long-context traffic separately',
                'Add KV capacity or reduce concurrency',
            ],
        )
    if 'queue_pressure' in fired or 'queue_latency' in fired:
        return (
            'queue_saturation',
            'high',
            'Requests are arriving faster than the server can process them.',
            [
                'Add replicas or raise concurrency limits',
                'Reduce or shape the arrival rate',
                'Review autoscaling thresholds',
            ],
        )
    if 'ttft_bottleneck' in fired and 'tpot_bottleneck' not in fired:
        if waiting > 0:
            return (
                'queue_saturation',
                'medium',
                'High TTFT with active queueing points to queue saturation rather than prefill cost.',
                ['Add capacity or reduce concurrency', 'Inspect queue latency'],
            )
        return (
            'long_prefill',
            'medium',
            'High TTFT with normal decode and no queue suggests long prompts dominate prefill.',
            [
                'Enable or tune chunked prefill',
                'Reduce maximum prompt length',
                'Separate long-context traffic',
            ],
        )
    if 'tpot_bottleneck' in fired:
        return (
            'decode_bottleneck',
            'high',
            'Decode is slow, pointing at GPU saturation or memory-bandwidth pressure.',
            [
                'Check GPU utilization and memory bandwidth',
                'Reduce batch size or parallelism overhead',
                'Consider faster GPUs or more replicas',
            ],
        )
    if not findings and running == 0 and waiting == 0:
        return (
            'idle',
            'high',
            'The server appears idle; throughput and latency findings are suppressed.',
            ['Generate representative load and re-run diagnosis'],
        )
    return (
        'no_clear',
        'low',
        'No single bottleneck clearly dominates this snapshot.',
        [],
    )


def diagnose(
    target: str,
    samples: list[Sample],
    baseline_samples: Optional[list[Sample]] = None,
) -> Diagnosis:
    snapshot = build_snapshot(samples, baseline_samples)
    findings = run_rules(snapshot)
    health = health_of(findings)
    bottleneck, confidence, interpretation, actions = assess(findings, snapshot)
    return Diagnosis(
        target=target,
        mode=snapshot.mode,
        window=snapshot.window,
        health=health,
        likely_bottleneck=bottleneck,
        confidence=confidence,
        interpretation=interpretation,
        actions=actions,
        checks=findings,
        snapshot=snapshot,
    )


def to_dict(diag: Diagnosis) -> dict:
    snap = diag.snapshot
    return {
        'target': diag.target,
        'mode': diag.mode,
        'window': diag.window,
        'health': diag.health,
        'likely_bottleneck': {
            'kind': diag.likely_bottleneck,
            'confidence': diag.confidence,
            'interpretation': diag.interpretation,
            'actions': diag.actions,
        },
        'checks': [
            {
                'rule': finding.rule,
                'severity': finding.severity,
                'confidence': finding.confidence,
                'title': finding.title,
                'evidence': finding.evidence,
            }
            for finding in diag.checks
        ],
        'metrics': {
            'running': snap.running,
            'waiting': snap.waiting,
            'kv_cache_usage': snap.kv_cache,
            'prompt_tps': snap.prompt_tps,
            'gen_tps': snap.gen_tps,
            'ttft_p95': snap.ttft_p95,
            'tpot_p95': snap.tpot_p95,
            'queue_p95': snap.queue_p95,
            'preemptions': snap.preemptions,
            'success_total': snap.success_total,
            'error_total': snap.error_total,
            'abort_total': snap.abort_total,
            'prefix_hits': snap.prefix_hits,
            'prefix_queries': snap.prefix_queries,
        },
    }


def _fmt(value: Optional[float], spec: str) -> str:
    return 'n/a' if value is None else format(value, spec)


def to_text(diag: Diagnosis) -> str:
    snap = diag.snapshot
    lines = [
        f"llm-bench metrics · Health: {diag.health.upper()} · "
        f"mode={diag.mode} · window={diag.window}",
        '─' * 72,
        '',
        f"Likely bottleneck: {diag.likely_bottleneck.replace('_', ' ')} "
        f"({diag.confidence} confidence)",
    ]
    if diag.interpretation:
        lines.append(f"  {diag.interpretation}")
    lines.append('')
    for finding in diag.checks:
        mark = '✗' if finding.severity == 'critical' else '!'
        first = finding.evidence[0] if finding.evidence else ''
        lines.append(f"{mark} {finding.title}  {first}")
        for extra in finding.evidence[1:]:
            lines.append(f"    · {extra}")
    if diag.checks:
        lines.append('')
        for action in diag.actions[:3]:
            lines.append(f"→ {action}")
        lines.append('')
    lines.append(
        'metrics: '
        f"running={_fmt(snap.running, '.0f')} "
        f"waiting={_fmt(snap.waiting, '.0f')} "
        f"kv={_fmt(snap.kv_cache, '.0%')} "
        f"ttft_p95={_fmt(snap.ttft_p95, '.2f')}s "
        f"tpot_p95={_fmt(snap.tpot_p95, '.3f')}s "
        f"queue_p95={_fmt(snap.queue_p95, '.2f')}s"
    )
    prefix_hit = None
    if snap.prefix_queries and snap.prefix_hits is not None:
        prefix_hit = snap.prefix_hits / snap.prefix_queries
    lines.append(
        f"{len(diag.checks)} firing · "
        f"prefix_hit={_fmt(prefix_hit, '.1%')}"
    )
    if diag.window == 'lifetime':
        lines.append(
            'note: no baseline; counters and histograms are lifetime values'
        )
    return '\n'.join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Analyze vLLM /metrics and report a likely bottleneck.'
    )
    parser.add_argument(
        'source', help='metrics URL or saved Prometheus exposition file'
    )
    parser.add_argument(
        '--baseline',
        help='saved exposition file from before the benchmark window',
    )
    parser.add_argument('--model', help='filter by model_name label')
    parser.add_argument(
        '--timeout', type=float, default=10.0, help='HTTP timeout in seconds'
    )
    parser.add_argument(
        '--json', action='store_true', help='emit machine-readable JSON'
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        text = load_text(args.source, args.timeout)
        baseline_text = (
            load_text(args.baseline, args.timeout) if args.baseline else None
        )
        samples = _filtered(parse_exposition(text), args.model)
        if not samples:
            raise RuntimeError(
                'no matching metrics samples (check the URL or --model)'
            )
        baseline_samples = (
            _filtered(parse_exposition(baseline_text), args.model)
            if baseline_text is not None
            else None
        )
        diag = diagnose(args.source, samples, baseline_samples)
    except Exception as exc:  # noqa: BLE001
        print(f'metrics-analysis: {exc}', file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(to_dict(diag), indent=2, ensure_ascii=False))
    else:
        print(to_text(diag))
    return 0


if __name__ == '__main__':
    sys.exit(main())
