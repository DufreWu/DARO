"""Does the comparison survive a battery plant that is not the controllers' model?

Runs the benchmark under four battery configurations (controllers' nominal model / plant):

  A  legacy    / nominal      default of all earlier results: plant = controllers' model
  B  corrected / nominal      corrected model (rested OCV, cells 1-2), plant = same model
  C  corrected / independent  controllers: cells 1-2; plant: cells 3-4 (no shared cell)
  D  legacy    / independent  the default controllers on the independent plant

and reports per configuration the mission metrics, the capacity loss under the Xu model
(the degradation model of DA-Lag-RLS, model-consistent) and under the independent
charge-throughput evaluator (cells 3-5), and the paired differences of DA-Lag-RLS against
each other method (scenario-cluster bootstrap CI).

    python -m evaluation.battery_independence --episodes 3 --workers 12
    python -m evaluation.battery_independence --report-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs' / 'battery_independence'
CONFIGS = {'A': ('legacy', 'nominal'), 'B': ('corrected', 'nominal'),
           'C': ('corrected', 'independent'), 'D': ('legacy', 'independent')}
FAMILIES = ('tight', 'degradation', 'mismatch', 'switch')
POLICIES = ('AS-MF', 'QoS-EPD', 'BA-EPD', 'BA-EPD+SOH', 'Lag-RLS', 'DA-Lag-RLS (w=16000)')
DA = 'DA-Lag-RLS (w=16000)'
METRICS = [('completed', 'done %', 100.0, '{:.1f}'), ('reserve_viol', 'reserve viol. %', 100.0, '{:.1f}'),
           ('qos_viol_pct', 'QoS viol. %', 1.0, '{:.2f}'), ('mission_time_s', 'time [s]', 1.0, '{:.0f}'),
           ('energy_kj', 'energy [kJ]', 1.0, '{:.1f}'), ('return', 'return', 1.0, '{:.4f}'),
           ('delta_soh_ppm', 'dSOH Xu [ppm]', 1.0, '{:.2f}'),
           ('delta_soh_ah_ppm', 'dSOH Ah [ppm]', 1.0, '{:.2f}')]


def run(episodes, workers):
    for name, (nominal, plant) in CONFIGS.items():
        env = dict(os.environ, DARO_BATTERY_NOMINAL=nominal, DARO_BATTERY_PLANT=plant)
        cmd = [sys.executable, '-m', 'evaluation.benchmark', '--episodes', str(episodes),
               '--workers', str(workers), '--families', *FAMILIES, '--policies', *POLICIES,
               '--out', str(OUT / name)]
        print(f'[{name}] nominal={nominal} plant={plant}', flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)


def load(name):
    rows = [json.loads(x) for x in (OUT / name / 'raw.jsonl').read_text().splitlines()]
    nominal, plant = CONFIGS[name]
    assert all(r['battery'] == f'{nominal}/{plant}' for r in rows), name
    return rows


def cluster_ci(diffs: dict, n=2000, seed=0):
    """mean and 95 % CI of per-scenario mean differences (scenarios resampled)."""
    by = defaultdict(list)
    for (scen, _), d in diffs.items():
        by[scen].append(d)
    x = np.array([np.mean(v) for v in by.values()])
    rng = np.random.default_rng(seed)
    bs = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def report():
    lines = ['# Battery plant independence check', '',
             f'Families {", ".join(FAMILIES)}; policies {", ".join(POLICIES)}.',
             'Configurations (controllers\' nominal model / plant battery):', '']
    lines += [f'* **{k}**: {n} / {p}' for k, (n, p) in CONFIGS.items()]
    data = {k: load(k) for k in CONFIGS if (OUT / k / 'raw.jsonl').exists()}
    lines += ['', '## Mean metrics', '']
    hdr = '| config | policy | ' + ' | '.join(m[1] for m in METRICS) + ' |'
    lines += [hdr, '|' + '---|' * (len(METRICS) + 2)]
    for k, rows in data.items():
        for pol in POLICIES:
            rs = [r for r in rows if r['policy'] == pol]
            vals = [fmt.format(s * np.mean([r[m] for r in rs])) for m, _, s, fmt in METRICS]
            lines.append(f'| {k} | {pol} | ' + ' | '.join(vals) + ' |')
    lines += ['', f'## Paired differences, {DA} minus other method (mean [95 % CI], '
              'scenario-cluster bootstrap)', '',
              'Return: higher is better. dSOH: negative = less capacity loss for DA-Lag-RLS.', '']
    for m, label in (('return', 'return'), ('mission_time_s', 'time [s]'),
                     ('delta_soh_ppm', 'dSOH Xu [ppm]'), ('delta_soh_ah_ppm', 'dSOH Ah [ppm]')):
        lines += [f'### {label}', '', '| other | ' + ' | '.join(data) + ' |', '|' + '---|' * (len(data) + 1)]
        for pol in POLICIES:
            if pol == DA:
                continue
            cells = []
            for k, rows in data.items():
                a = {(r['scenario'], r['seed_i']): r[m] for r in rows if r['policy'] == DA}
                b = {(r['scenario'], r['seed_i']): r[m] for r in rows if r['policy'] == pol}
                mu, lo, hi = cluster_ci({x: a[x] - b[x] for x in a.keys() & b.keys()})
                cells.append(f'{mu:+.4g} [{lo:+.3g}, {hi:+.3g}]')
            lines.append(f'| {pol} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    # ranking by return per configuration
    lines += ['## Ranking by mean return', '']
    for k, rows in data.items():
        means = {p: np.mean([r['return'] for r in rows if r['policy'] == p]) for p in POLICIES}
        lines.append(f'* {k}: ' + ' > '.join(p for p, _ in sorted(means.items(), key=lambda x: -x[1])))
    text = '\n'.join(lines) + '\n'
    (OUT / 'report.md').write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--episodes', type=int, default=3)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--report-only', action='store_true')
    a = ap.parse_args()
    if not a.report_only:
        run(a.episodes, a.workers)
    report()


if __name__ == '__main__':
    main()
