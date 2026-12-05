"""Planner-period sensitivity of DARO (w_D = 16000): T_p = 1 ... 60 s and inf (lam chosen once).

(a) paired change in cost vs. T_p = 10 s (95 % bootstrap CI), (b) mean decision time per
step (single process).

Inputs: logs/paper/benchmark_tp/raw.jsonl (python -m evaluation.benchmark ... --out
logs/paper/benchmark_tp) and logs/paper/benchmark_tp/timing.json
(python -m evaluation.planner_timing).

    python figures/exp_tp.py     -> figures/pdf/exp_tp.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'logs' / 'paper' / 'benchmark_tp'
OUT = ROOT / 'figures' / 'pdf' / 'exp_tp.pdf'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 16, 'axes.titlesize': 16, 'axes.labelsize': 16,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 15,
    'axes.grid': True, 'grid.linestyle': '--', 'grid.linewidth': 0.4, 'grid.color': '#c8c8c8',
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
GREEN, GRAY = '#1a8a4a', '#555555'
REF = 'DA-Lag-RLS (w=16000)'
TPS = [1, 2, 5, 10, 20, 30, 60, 'inf']
NAME = {tp: REF if tp == 10 else f'DARO Tp={tp}' for tp in TPS}
X_INF = np.log10(60) + 0.42                       # position of T_p = inf behind the axis break
X = {tp: (X_INF if tp == 'inf' else np.log10(tp)) for tp in TPS}


def load():
    rows = [json.loads(x) for x in (SRC / 'raw.jsonl').read_text().splitlines()]
    for r in rows:
        r['family'] = {'tight_mismatch': 'combined'}.get(r['family'], r['family'])
    key = lambda r: (r['scenario'], r['family'], r['seed_i'])   # noqa: E731
    by = {}
    for r in rows:
        by.setdefault(r['policy'], {})[key(r)] = r
    return by, json.loads((SRC / 'timing.json').read_text())


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def series(ax, y, color=GREEN, marker='o', ls='-', label=None, yerr=None):
    """Finite T_p joined by a line; T_p = inf a separate point (dotted link across the break)."""
    xf = [X[t] for t in TPS[:-1]]
    yf = [y[t] for t in TPS[:-1]]
    kw = dict(color=color, marker=marker, ms=8, lw=2, mec='white', mew=1.2)
    if yerr is not None:
        ax.errorbar(xf + [X_INF], yf + [y['inf']], yerr=np.array([yerr[t] for t in TPS]).T,
                    fmt='none', ecolor=color, elinewidth=1.4, capsize=3, zorder=2)
    ax.plot(xf, yf, ls=ls, label=label, zorder=3, **kw)
    ax.plot([xf[-1], X_INF], [yf[-1], y['inf']], ls=':', color=color, lw=1.4, zorder=2)
    ax.plot([X_INF], [y['inf']], ls='none', zorder=3, **kw)


def style_x(ax, show_labels, shade=False):
    if shade:
        ax.axvspan(np.log10(5), np.log10(60), color='#e8e8e8', zorder=0, lw=0)
    ax.axvline(1.0, color=GRAY, lw=1.0, ls='--', zorder=1)                 # chosen T_p = 10 s
    ax.set_xticks([X[t] for t in TPS])
    ax.set_xticklabels([r'$\infty$' if t == 'inf' else str(t) for t in TPS] if show_labels else [],
                       fontsize=14)
    ax.set_xlim(-0.12, X_INF + 0.12)
    ax.grid(axis='x', visible=False)
    xb = np.log10(60) + 0.21                                               # axis-break marks
    for dx in (-0.025, 0.025):
        ax.plot([xb + dx - 0.02, xb + dx + 0.02], [-0.03, 0.03], transform=ax.get_xaxis_transform(),
                color='k', lw=1.0, clip_on=False, zorder=5)


def main():
    by, tim = load()
    ref = by[REF]
    ks = list(ref)
    dc, err = {}, {}
    for t in TPS:
        p = by[NAME[t]]
        d = 1e3 * np.array([ref[k]['return'] - p[k]['return'] for k in ks])   # cost = -return
        dc[t] = d.mean()
        lo, hi = boot_ci(d) if t != 10 else (0.0, 0.0)
        err[t] = (dc[t] - lo, hi - dc[t])
    dt = {t: tim[NAME[t]]['step_mean_ms'] for t in TPS}

    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.5))

    series(a, dc, yerr=err)
    a.axhline(0, color=GRAY, lw=1.0, zorder=1)
    a.set_ylabel(r'$\Delta(-R)$ ($\times10^{-3}$)')
    a.set_title('(a) Relative evaluation cost')

    series(b, dt)
    b.set_ylabel('Decision time (ms)')
    b.set_ylim(0, 3.5)
    b.set_title('(b) Mean decision time')

    for ax in (a, b):
        style_x(ax, True, shade=ax is a)
        ax.set_xlabel(r'Planner period $T_p$ (s)')
    fig.tight_layout(w_pad=1.5)
    handles = [Line2D([], [], color=GRAY, lw=1.0, ls='--', label=r'Default $T_p$ = 10 s'),
               Patch(facecolor='#e8e8e8', label='Comparable performance (5–60 s)')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.94), ncol=3,
               frameon=True, edgecolor='#444444', handlelength=2.0, columnspacing=1.0, fontsize=15)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(OUT.relative_to(ROOT))


if __name__ == '__main__':
    main()
