"""Figures of the T-ASE manuscript that changed with the P0 revision (same style as
figures/exp_results.ipynb, which is left unchanged):

  exp_overall_tase.pdf       cost per family, scenario-cluster bootstrap CIs (corrected run)
  exp_ablation_tase.pdf      single-component ablations + architecture replacements, cluster CIs
  exp_ablation_soh_tase.pdf  ablation under aging with the corrected labels
  exp_tp_tase.pdf            planner period, cluster CIs (logs/paper/benchmark_tp)
  exp_aging_tase.pdf         degradation family, cost and reserve violations vs SOH (corrected run)

Data: logs/tase_p0_fixed/{main,ablation}/raw.jsonl, logs/paper/benchmark_tp/.

    python figures/tase_figures.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.tase_report import _cluster_boot  # noqa: E402

L = ROOT / 'logs'
OUT = ROOT / 'figures' / 'pdf'
FS = 15
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 16, 'axes.titlesize': 16, 'axes.labelsize': 16,
    'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 16,
    'axes.grid': True, 'grid.linestyle': '--', 'grid.linewidth': 0.4, 'grid.color': '#c8c8c8',
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
DA = 'DA-Lag-RLS (w=16000)'
FAMILIES = [('tight', 'Tight'), ('switch', 'Switch'), ('mismatch', 'Mismatch'),
            ('combined', 'Combined'), ('degradation', 'Degradation'), ('all', 'All')]
STYLE = {   # colours of figures/exp_results.ipynb
    'AS-MF':      dict(color='#9a9a9a', ls=':', marker='X', label='AS-MF'),
    'QoS-EPD':    dict(color='#8c6bb1', ls='-.', marker='v', label='QoS-EPD'),
    'BA-EPD':     dict(color='#e08a2c', ls='--', marker='s', label='BA-EPD'),
    'BA-EPD+SOH': dict(color='#c8413b', ls='--', marker='D', label='BA-EPD+SOH'),
    'Lag-RLS':    dict(color='#2a5ea8', ls='-', marker='o', label='w/o degradation cost'),
    DA:           dict(color='#1a8a4a', ls='-', marker='^', label='DARO'),
    'DARO w/o RLS':      dict(color='#d4a017', ls='--', marker='s', label='w/o RLS & probing'),
    'DARO w/o CD':       dict(color='#8c564b', ls='-.', marker='D', label='w/o change detection'),
    'DARO w/o lambda':   dict(color='#e377c2', ls=':', marker='v', label='mode switch (arch.)'),
    'DARO fixed lambda=0': dict(color='#17becf', ls=(0, (3, 1, 1, 1)), marker='P', label=r'fixed $\lambda=0$'),
    'DARO w/o QoS cost': dict(color='#6b6b9a', ls=(0, (5, 2)), marker='X', label='w/o expected QoS cost'),
}
MAIN = ['AS-MF', 'QoS-EPD', 'BA-EPD', 'BA-EPD+SOH', DA]


def load(*paths):
    by = defaultdict(dict)
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            r['family'] = {'tight_mismatch': 'combined'}.get(r['family'], r['family'])
            by[r['policy']][(r['family'], r['scenario'], r['seed_i'])] = r
    return by


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f'figures/pdf/{name}.pdf')


def fig_overall(by):
    y_max = 1.7
    fig, ax = plt.subplots(figsize=(8, 3.5))
    nf, nm = len(FAMILIES), len(MAIN)
    w = 0.7 / nm
    for j, n in enumerate(MAIN):
        st = STYLE[n]
        ys, lo, hi = [], [], []
        for fam, _ in FAMILIES:
            ks = [k for k in by[n] if fam == 'all' or k[0] == fam]
            d = {k: -by[n][k]['return'] for k in ks}
            m = float(np.mean(list(d.values())))
            a, b = _cluster_boot(ks, d)
            ys.append(m), lo.append(m - a), hi.append(b - m)
        xs = np.arange(nf) + (j - (nm - 1) / 2) * w
        ax.bar(xs, ys, w * 0.92, color=st['color'], ec=st['color'], lw=1.2, label=st['label'], zorder=2)
        ys = np.array(ys)
        clip = ys > y_max
        ax.errorbar(xs[~clip], ys[~clip], yerr=[np.array(lo)[~clip], np.array(hi)[~clip]],
                    fmt='none', ecolor='#333333', lw=1, capsize=2, zorder=3)
        for x0, y0 in zip(xs[clip], ys[clip]):
            ax.text(x0, y_max * 0.98, f'{y0:.2f}', rotation=90, ha='center', va='top',
                    fontsize=FS - 3, color='white', zorder=4)
    ax.axvline(nf - 1.5, color='#888888', lw=0.8, ls=':')
    ax.set_xticks(np.arange(nf))
    ax.set_xticklabels([lab for _, lab in FAMILIES], fontsize=FS - 1)
    ax.set_ylabel(r'Cost $-R$')
    ax.set_ylim(0, y_max)
    ax.legend(ncol=nm, loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=True, handlelength=1.5,
              columnspacing=1.0, fontsize=FS - 2, handletextpad=0.5, borderpad=0.5)
    save(fig, 'exp_overall_tase')


ABL = [  # (policy, label, group)  group: c = single component, a = architecture replacement
    ('DARO w/o CD', 'w/o change detection', 'c'),
    ('DARO w/o RLS', 'w/o RLS & probing', 'c'),
    ('DARO w/o QoS cost', 'w/o expected QoS cost', 'c'),
    ('DARO w/o probe', 'w/o speed probing', 'c'),
    ('DARO fixed lambda=0', r'fixed $\lambda = 0$ (w/o price)', 'c'),
    ('DARO tier select', r'tier selection of $\lambda$', 'c'),
    ('Lag-RLS', r'w/o degradation cost ($w_D=0$)', 'c'),
    ('DARO w/o SOH est', 'w/o SOH estimation', 'c'),
    ('DARO w/o deg prices', r'w/o degradation prices $\mu$', 'c'),
    ('DARO w/o deg planner', 'w/o planner degradation term', 'c'),
    ('DARO w/o eta', r'w/o loss factor $\hat\eta$', 'c'),
    ('DARO w/o lambda', 'mode switch (architecture repl.)', 'a'),
    ('DARO GT-SOH', 'true SOH (privileged)', 'p'),
]


def fig_ablation(by):
    rows = []
    for n, lab, g in ABL:
        ks = sorted(set(by[n]) & set(by[DA]))
        d = {k: by[DA][k]['return'] - by[n][k]['return'] for k in ks}   # increase in cost
        m = float(np.mean(list(d.values())))
        rows.append((lab, g, m) + _cluster_boot(ks, d))
    single = sorted([r for r in rows if r[1] == 'c'], key=lambda r: -r[2])
    rows = single + [r for r in rows if r[1] != 'c']
    fig, ax = plt.subplots(figsize=(8, 0.40 * len(rows) + 0.9))
    y = -np.arange(len(rows), dtype=float)
    y[len(single):] -= 0.6                                # gap before the non-single rows
    col = {'c': STYLE[DA]['color'], 'a': '#e377c2', 'p': '#9a9a9a'}
    m = np.array([r[2] for r in rows])
    ax.barh(y, m, 0.6, color=[col[r[1]] for r in rows], zorder=2)
    ax.errorbar(m, y, xerr=[m - [r[3] for r in rows], [r[4] for r in rows] - m], fmt='none',
                ecolor='#333333', lw=1, capsize=3, zorder=3)
    ax.axvline(0, color='#333333', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=FS - 1)
    ax.set_xlabel(r'Cost increase $\Delta(-R)$ vs. DARO')
    ax.grid(axis='x', alpha=0.3, zorder=0)
    handles = [Patch(color=col['c'], label='single component removed'),
               Patch(color=col['a'], label='architecture replacement'),
               Patch(color=col['p'], label='privileged information')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.42, 1.0), ncol=3, fontsize=FS - 4,
              frameon=True, handlelength=1.2, columnspacing=0.8)
    save(fig, 'exp_ablation_tase')


ABL_AGING = [DA, 'Lag-RLS', 'DARO w/o RLS', 'DARO w/o CD', 'DARO w/o lambda', 'DARO fixed lambda=0',
             'DARO w/o QoS cost']


def fig_aging(by, names, name, ncol=3):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 4))
    for n in names:
        d = [r for r in by[n].values() if r['family'] == 'degradation']
        sohs = sorted({r['tags']['soh'] for r in d}, reverse=True)
        at = lambda s: [r for r in d if abs(r['tags']['soh'] - s) < 1e-6]  # noqa: E731
        cost = [-np.mean([r['return'] for r in at(s)]) for s in sohs]
        res = [100 * np.mean([r['reserve_viol'] for r in at(s)]) for s in sohs]
        st = STYLE[n]
        kw = dict(color=st['color'], ls=st['ls'], marker=st['marker'], lw=1.8, ms=7, label=st['label'])
        a.plot(100 * np.array(sohs), cost, **kw)
        b.plot(100 * np.array(sohs), res, **kw)
    a.set_ylabel(r'Cost $-R$')
    a.set_title('(a) Cost with SOH')
    b.set_ylabel('BRVR (%)')
    b.set_title('(b) BRVR with SOH')
    for ax in (a, b):
        ax.set_xlabel('SOH (%)')
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, ncol=ncol, loc='lower center', bbox_to_anchor=(0.54, 0.95), frameon=True,
               handlelength=2.2, columnspacing=1.0, fontsize=FS - 1)
    fig.tight_layout()
    save(fig, name)


def fig_tp():
    import importlib.util
    spec = importlib.util.spec_from_file_location('exp_tp', ROOT / 'figures' / 'exp_tp.py')
    tp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tp)
    by, tim = tp.load()                                   # keys (scenario, family, seed)
    ref = by[tp.REF]
    ks = [(k[1], k[0], k[2]) for k in ref]                # (family, scenario, seed) for the bootstrap
    dc, err = {}, {}
    for t in tp.TPS:
        p = by[tp.NAME[t]]
        d = {(k[1], k[0], k[2]): 1e3 * (ref[k]['return'] - p[k]['return']) for k in ref}
        dc[t] = float(np.mean(list(d.values())))
        lo, hi = _cluster_boot(ks, d) if t != 10 else (0.0, 0.0)
        err[t] = (dc[t] - lo, hi - dc[t])
    dt = {t: tim[tp.NAME[t]]['step_mean_ms'] for t in tp.TPS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.5))
    tp.series(a, dc, yerr=err)
    a.axhline(0, color=tp.GRAY, lw=1.0, zorder=1)
    a.set_ylabel(r'$\Delta(-R)$ ($\times10^{-3}$)')
    a.set_title('(a) Relative evaluation cost')
    tp.series(b, dt)
    b.set_ylabel('Decision time (ms)')
    b.set_ylim(0, 3.5)
    b.set_title('(b) Mean decision time')
    for ax in (a, b):
        tp.style_x(ax, True, shade=ax is a)
        ax.set_xlabel(r'Planner period $T_p$ (s)')
    fig.tight_layout(w_pad=1.5)
    handles = [Line2D([], [], color=tp.GRAY, lw=1.0, ls='--', label=r'Default $T_p$ = 10 s'),
               Patch(facecolor='#e8e8e8', label='Comparable performance (5–60 s)')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=True,
               edgecolor='#444444', handlelength=2.0, columnspacing=1.0, fontsize=15)
    save(fig, 'exp_tp_tase')


def main():
    by = load(L / 'tase_p0_fixed' / 'main' / 'raw.jsonl', L / 'tase_p0_fixed' / 'ablation' / 'raw.jsonl')
    fig_overall(by)
    fig_ablation(by)
    fig_aging(by, ABL_AGING, 'exp_ablation_soh_tase')
    fig_aging(by, ['QoS-EPD', 'BA-EPD', 'BA-EPD+SOH', DA], 'exp_aging_tase', ncol=4)
    fig_tp()


if __name__ == '__main__':
    main()
