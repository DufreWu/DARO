"""Numbers for the T-ASE manuscript that are not in tase_report: scenario-cluster CIs for the
weight-sensitivity table and the planner-period sweep (re-analysis of the existing logs, no
re-run), and the degradation-family numbers of the corrected ablation run.

    python -m evaluation.tase_paper_numbers   -> logs/$DARO_RUN/paper_numbers.md (default tase_p0_fixed)
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from .tase_report import _cluster_boot

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / 'logs'
RUN = os.environ.get('DARO_RUN', 'tase_p0_fixed')   # run directory under logs/
FAMS = ('tight', 'switch', 'mismatch', 'combined', 'degradation')
DA = 'DA-Lag-RLS (w=16000)'
BASELINES = ['AS-MF', 'QoS-EPD', 'BA-EPD', 'BA-EPD+SOH']
SETS = ['base', 'wT_x0.5', 'wT_x2', 'wE_x0.5', 'wE_x2', 'wQ_x0.5', 'wQ_x2', 'wR_x0.5', 'wR_x2']


def load(*paths):
    by = defaultdict(dict)
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            r['family'] = {'tight_mismatch': 'combined'}.get(r['family'], r['family'])
            if r['family'] not in FAMS:     # nominal / appload are reported separately
                continue
            by[r['policy']][(r['family'], r['scenario'], r['seed_i'])] = r
    return by


def paired(by, a, b, fw=False):
    """mean and cluster CI of cost(a) - cost(b) (cost = -return)."""
    ks = sorted(set(by[a]) & set(by[b]))
    d = {k: by[b][k]['return'] - by[a][k]['return'] for k in ks}
    if fw:
        fam = defaultdict(list)
        for k, v in d.items():
            fam[k[0]].append(v)
        m = float(np.mean([np.mean(v) for v in fam.values()]))
    else:
        m = float(np.mean(list(d.values())))
    return (m,) + _cluster_boot(ks, d, family_weighted=fw)


def main():
    out = ['# Paper numbers with scenario-cluster CIs\n']
    P = out.append

    P('## Weight sensitivity (DARO - best baseline; < 0 = DARO better)\n')
    P('| weights | DARO | best baseline | diff [cluster CI] | diff fw [cluster CI] |')
    P('|---|---|---|---|---|')
    for s in SETS:
        if RUN == 'tase_p0_fixed':
            p = L / 'paper' / ('benchmark_events' if s == 'base' else f'weights/{s}') / 'raw.jsonl'
        else:
            p = L / RUN / ('main' if s == 'base' else f'weights/{s}') / 'raw.jsonl'
        by = load(p)
        cost = {m: -np.mean([r['return'] for r in by[m].values()]) for m in BASELINES + [DA]}
        best = min(BASELINES, key=cost.get)
        d, dfw = paired(by, DA, best), paired(by, DA, best, fw=True)
        P(f'| {s} | {cost[DA]:.3f} | {cost[best]:.3f} ({best}) | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] '
          f'| {dfw[0]:+.3f} [{dfw[1]:+.3f}, {dfw[2]:+.3f}] |')

    P('\n## Planner period (cost(T_p) - cost(T_p = 10 s), x1e-3)\n')
    by = load(L / 'paper' / 'benchmark_tp' / 'raw.jsonl' if RUN == 'tase_p0_fixed' else L / RUN / 'tp' / 'raw.jsonl')
    P('| T_p | diff [cluster CI] | reserve viol % | time [min] |')
    P('|---|---|---|---|')
    for n in sorted(by):
        if n == DA:
            continue
        d = paired(by, n, DA)
        rs = list(by[n].values())
        P(f'| {n} | {1e3 * d[0]:+.2f} [{1e3 * d[1]:+.2f}, {1e3 * d[2]:+.2f}] | '
          f"{100 * np.mean([r['reserve_viol'] for r in rs]):.1f} | {np.mean([r['mission_time_s'] for r in rs]) / 60:.2f} |")

    P('\n## Degradation family, corrected ablation run: cost / reserve violation % per SOH\n')
    by = load(L / RUN / 'ablation' / 'raw.jsonl', L / RUN / 'main' / 'raw.jsonl')
    names = [DA, 'Lag-RLS', 'DARO w/o lambda', 'DARO fixed lambda=0', 'DARO tier select', 'DARO w/o CD',
             'DARO w/o QoS cost', 'DARO w/o RLS', 'DARO w/o SOH est', 'DARO GT-SOH', 'QoS-EPD',
             'BA-EPD', 'BA-EPD+SOH']
    sohs = sorted({r['tags']['soh'] for r in by[DA].values() if r['family'] == 'degradation'}, reverse=True)
    P('| method | ' + ' | '.join(f'{s:.3f}' for s in sohs) + ' | time@1.0 / @0.8 [min] |')
    P('|---' * (len(sohs) + 2) + '|')
    for n in names:
        cells = []
        for s in sohs:
            rs = [r for r in by[n].values() if r['family'] == 'degradation' and abs(r['tags']['soh'] - s) < 1e-6]
            cells.append(f"{-np.mean([r['return'] for r in rs]):.3f} / {100 * np.mean([r['reserve_viol'] for r in rs]):.0f}")
        t = [np.mean([r['mission_time_s'] for r in by[n].values() if r['family'] == 'degradation'
                      and abs(r['tags']['soh'] - s) < 1e-6]) / 60 for s in (sohs[0], sohs[-1])]
        P(f'| {n} | ' + ' | '.join(cells) + f' | {t[0]:.1f} / {t[1]:.1f} |')

    P('\n## Ablation per family (corrected run; cost(variant) - cost(DARO))\n')
    fams = ['tight', 'switch', 'mismatch', 'combined', 'degradation']
    P('| variant | ' + ' | '.join(fams) + ' |')
    P('|---' * (len(fams) + 1) + '|')
    for n in sorted(by):
        if n == DA or n not in names + ['DARO w/o probe', 'DARO w/o eta', 'DARO w/o deg prices',
                                        'DARO w/o deg planner', 'DARO (full info)']:
            continue
        cells = []
        for f in fams:
            ks = [k for k in by[DA] if k[0] == f and k in by[n]]
            cells.append(f"{np.mean([by[DA][k]['return'] - by[n][k]['return'] for k in ks]):+.3f}")
        P(f'| {n} | ' + ' | '.join(cells) + ' |')

    path = L / RUN / 'paper_numbers.md'
    path.write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
