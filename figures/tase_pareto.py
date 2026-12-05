"""T-ASE RQ5: per-metric trade-off (Pareto) view of the corrected benchmark.

Each panel: mean mission time over completed missions (x) vs. one separated metric (y),
family-weighted means (each of the 5 families counts 1/5), one marker per method. Lower-left
is better in every panel. Data: logs/tase_p0_fixed/{main,oracle}/raw.jsonl.

    python figures/tase_pareto.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / 'logs' / 'tase_p0_fixed'
OUT = ROOT / 'figures' / 'pdf'

# fixed categorical order (colour follows the method, never its rank) + marker as secondary encoding
METHODS = [('QoS-EPD', 'QoS-EPD', '#257de0', 'o'),
           ('BA-EPD', 'BA-EPD', '#f47230', 's'),
           ('BA-EPD+SOH', 'BA-EPD+SOH', '#00b894', 'D'),
           ('SOH-Grid', 'SOH-Grid', '#f2a600', 'v'),
           ('Lag-RLS', 'Lag-RLS', '#ee7fac', '^'),
           ('DA-Lag-RLS (w=16000)', 'DARO', '#008a17', '*'),
           ('Oracle', 'Oracle (privileged)', '#6a4ce2', 'P')]
PANELS = [('reserve_viol', 100.0, 'Reserve violations [% missions]'),
          ('energy_kj', 1.0, 'Energy [kJ]'),
          ('qos_viol_pct', 1.0, 'QoS violation [% of time]'),
          ('delta_soh_ppm', 1.0, r'Model-predicted $\Delta$SOH [ppm]')]


def load():
    rows = defaultdict(list)
    for f in ('main', 'oracle'):
        for line in open(L / f / 'raw.jsonl'):
            r = json.loads(line)
            rows[r['policy']].append(r)
    return rows


def fam_mean(rs, key, scale=1.0, cond=None):
    by = defaultdict(list)
    for r in rs:
        if cond is None or cond(r):
            by[r['family']].append(scale * float(r[key]))
    return sum(sum(v) / len(v) for v in by.values()) / len(by)


def main():
    rows = load()
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.1), constrained_layout=True)
    summary = {}
    for ax, (key, sc, lab) in zip(axs, PANELS):
        for pol, name, col, mk in METHODS:
            if pol not in rows:
                print('missing', pol, file=sys.stderr)
                continue
            x = fam_mean(rows[pol], 'mission_time_s', 1 / 60, cond=lambda r: r['completed'] > 0.5)
            y = fam_mean(rows[pol], key, sc)
            summary.setdefault(name, {'time_completed_min': x})[key] = y
            hollow = pol == 'Oracle'          # privileged reference: hollow, drawn underneath
            ax.scatter(x, y, s=90 if mk == '*' else 34, marker=mk,
                       facecolor='none' if hollow else col, edgecolor=col if hollow else 'white',
                       linewidth=1.2 if hollow else 0.8, zorder=2 if hollow else (5 if mk == '*' else 3),
                       label=name)
        ax.set_xlabel('Mission time, completed [min]')
        ax.set_ylabel(lab)
        ax.grid(True, color='#e5e5e5', linewidth=0.5, zorder=0)
    h, lb = axs[0].get_legend_handles_labels()
    fig.legend(h, lb, loc='outside upper center', ncol=len(lb), frameon=False, fontsize=7)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'tase_pareto.pdf')
    fig.savefig(OUT / 'tase_pareto.png', dpi=200)
    (L / 'pareto_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
