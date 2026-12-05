"""Cost-weight sensitivity: summary of logs/paper/weights/<set>/raw.jsonl (+ the base weights
from logs/paper/benchmark_events). In every set DARO's planner and the evaluation use the same
weights (logs/paper/weights/run.sh); the rule-based baselines have no weights.

Per set: mean cost -R per method, the rank of DARO, the paired cost difference DARO - baseline
(95 % bootstrap CI; < 0 = DARO better) and DARO's mission time, energy and reserve violations.

    python -m evaluation.weight_sensitivity     -> logs/paper/weights/report.md, summary.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / 'logs' / 'paper' / 'weights'
BASE = ROOT / 'logs' / 'paper' / 'benchmark_events' / 'raw.jsonl'
DA = 'DA-Lag-RLS (w=16000)'
BASELINES = ['AS-MF', 'QoS-EPD', 'BA-EPD', 'BA-EPD+SOH']
SETS = [('base', 'base weights'), ('wT_x0.5', r'w_T x0.5'), ('wT_x2', r'w_T x2'),
        ('wE_x0.5', r'w_E x0.5'), ('wE_x2', r'w_E x2'), ('wQ_x0.5', r'w_Q x0.5'),
        ('wQ_x2', r'w_Q x2'), ('wR_x0.5', r'w_R x0.5'), ('wR_x2', r'w_R x2')]


def _load(p):
    by = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if r['family'] == 'nominal':
            continue
        by.setdefault(r['policy'], {})[(r['scenario'], r['family'], r['seed_i'])] = r
    return by


def _ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    out, lines = {}, []
    P = lines.append
    P('# Cost-weight sensitivity (DARO planner and evaluation use the same weights)\n')
    P('Cost = -R (lower is better). Paired difference DARO - baseline, 95% CI; < 0 = DARO better.\n')
    hdr = '| weights | ' + ' | '.join(BASELINES + ['DARO']) + ' | DARO rank | ' + \
          ' | '.join(f'DARO - {b}' for b in BASELINES) + ' | DARO time [min] | energy [kJ] | reserve viol [%] |'
    P(hdr)
    P('|---' * (hdr.count('|') - 1) + '|')
    for key, label in SETS:
        p = BASE if key == 'base' else W / key / 'raw.jsonl'
        if not p.exists():
            continue
        by = _load(p)
        ks = list(by[DA])
        cost = {m: float(np.mean([-by[m][k]['return'] for k in ks])) for m in BASELINES + [DA]}
        rank = 1 + sum(cost[b] < cost[DA] for b in BASELINES)
        diffs = {}
        for b in BASELINES:
            d = [by[b][k]['return'] - by[DA][k]['return'] for k in ks]    # cost_DA - cost_b
            diffs[b] = (float(np.mean(d)),) + _ci(d)
        g = lambda m: float(np.mean([by[DA][k][m] for k in ks]))           # noqa: E731
        out[key] = dict(cost=cost, rank=rank, diff=diffs, time_min=g('mission_time_s') / 60,
                        energy_kj=g('energy_kj'), reserve_pct=100 * g('reserve_viol'), n=len(ks))
        P(f'| {label} | ' + ' | '.join(f'{cost[m]:.3f}' for m in BASELINES + [DA]) + f' | {rank} | '
          + ' | '.join(f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]' for v in diffs.values())
          + f" | {out[key]['time_min']:.2f} | {out[key]['energy_kj']:.2f} | {out[key]['reserve_pct']:.1f} |")
    (W / 'report.md').write_text('\n'.join(lines) + '\n')
    (W / 'summary.json').write_text(json.dumps(out, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
