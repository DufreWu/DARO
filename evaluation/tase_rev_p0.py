"""T-ASE revision P0-2/P0-3: DARO vs. stronger baselines on mission time, SR, BRVR and QoSVR.

Pairs the new runs (logs/tase_rev_p0/main: SOH-Greedy with four safety margins, DARO with five
fixed energy prices) with the manuscript run (logs/tase_g5fix/main, ablation: same code path,
same scenarios and seeds; bit-exact reproduction checked) on the 159 scenarios x 10 seeds of the
five main families. Reports

  * per-method means on all missions and on subsets (aged batteries, tight budgets);
  * paired differences DARO - other with scenario-cluster bootstrap CIs (stratified by family);
  * mission time on missions that BOTH methods complete successfully (rules out "DARO is
    faster/slower only because it fails/succeeds on different missions");
  * Pareto check: a method dominates DARO if it is no worse in SR, BRVR, QoSVR and time and
    strictly better in one; for the two parametric families (greedy margin, fixed price) the
    time each family needs to reach DARO's SR / BRVR (linear interpolation along the family).

    python -m evaluation.tase_rev_p0          # -> logs/tase_rev_p0/report.md, pareto.json,
                                              #    paper/images/exp_pareto.pdf (if paper/ exists)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .tase_report import _cluster_boot

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / 'logs'
OUT = L / 'tase_rev_p0'
FAMS = ('tight', 'switch', 'mismatch', 'combined', 'degradation')
DA = 'DA-Lag-RLS (w=16000)'
NAMES = {DA: 'DARO', 'Lag-RLS': 'DARO w/o deg. cost', 'DARO fixed lambda=0': 'DARO, fixed lambda=0'}
BASE = ['QoS-EPD', 'BA-EPD', 'BA-EPD+SOH', 'Lag-RLS']
GREEDY = ['SOH-Greedy', 'SOH-Greedy eps=0.1', 'SOH-Greedy eps=0.2', 'SOH-Greedy eps=0.3']
FIXED = ['DARO fixed lambda=0', 'DARO fixed lambda=0.1', 'DARO fixed lambda=0.35',
         'DARO fixed lambda=1', 'DARO fixed lambda=3', 'DARO fixed lambda=10']
POLS = [DA] + BASE + GREEDY + FIXED

SUBSETS = {
    'all': lambda r: True,
    'aged (SOH <= 0.85)': lambda r: r['tags'].get('soh', 1.0) <= 0.85 + 1e-9,
    'fresh (SOH = 1)': lambda r: r['tags'].get('soh', 1.0) >= 1.0 - 1e-9,
    'tight budget (k <= 1.0 or degradation)': lambda r: r['tags'].get('k', 9) <= 1.0 + 1e-9
                                                   or r['family'] == 'degradation',
    'aged and tight': lambda r: r['tags'].get('soh', 1.0) <= 0.85 + 1e-9 and (
        r['tags'].get('k', 9) <= 1.0 + 1e-9 or r['family'] == 'degradation'),
}


def load():
    by = defaultdict(dict)
    for p, keep in ((L / 'tase_g5fix/main/raw.jsonl', {DA} | set(BASE)),
                    (L / 'tase_g5fix/ablation/raw.jsonl', {'DARO fixed lambda=0'}),
                    (OUT / 'main/raw.jsonl', set(GREEDY) | set(FIXED))):
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r['family'] not in FAMS or r['policy'] not in keep:
                continue
            by[r['policy']].setdefault((r['family'], r['scenario'], r['seed_i']), r)
    return by


def stats(v):
    rs = list(v.values())
    g = lambda m: np.array([float(r[m]) for r in rs])   # noqa: E731
    comp = g('completed') > 0.5
    return dict(n=len(rs), sr=100 * g('ok_all').mean(), cr=100 * comp.mean(),
                time=g('mission_time_s').mean() / 60, energy=g('energy_kj').mean(),
                qosvr=g('qos_viol_pct').mean(), brvr=100 * (g('reserve_viol') > 0.5).mean(),
                dsoh=g('delta_soh_ppm').mean())


def paired(a, b, f):
    """mean and cluster CI of f(b) - f(a) over common keys."""
    ks = sorted(set(a) & set(b))
    d = {k: f(b[k]) - f(a[k]) for k in ks}
    return float(np.mean(list(d.values()))), _cluster_boot(ks, d)


def paired_time_common(a, b):
    ks = [k for k in sorted(set(a) & set(b)) if a[k]['ok_all'] > 0.5 and b[k]['ok_all'] > 0.5]
    d = {k: (b[k]['mission_time_s'] - a[k]['mission_time_s']) / 60 for k in ks}
    return len(ks), float(np.mean(list(d.values()))), _cluster_boot(ks, d)


def dominates(x, y):
    """x Pareto-dominates y on (SR up, BRVR down, QoSVR down, time down)."""
    ge = x['sr'] >= y['sr'] and x['brvr'] <= y['brvr'] and x['qosvr'] <= y['qosvr'] + 1e-9 \
        and x['time'] <= y['time']
    gt = x['sr'] > y['sr'] or x['brvr'] < y['brvr'] or x['qosvr'] < y['qosvr'] - 1e-9 \
        or x['time'] < y['time']
    return ge and gt


def time_at(curve, key, target):
    """Time a parametric family needs to reach `target` of `key` (SR: >=, BRVR: <=),
    linear interpolation between neighbouring settings; None if never reached."""
    pts = sorted(curve, key=lambda s: s['time'])
    ok = (lambda s: s[key] >= target) if key == 'sr' else (lambda s: s[key] <= target)
    for i, s in enumerate(pts):
        if ok(s):
            if i == 0:
                return s['time']
            p = pts[i - 1]
            t = (target - p[key]) / (s[key] - p[key]) if s[key] != p[key] else 1.0
            return p['time'] + t * (s['time'] - p['time'])
    return None


def figure(S, path):
    """SR vs. mean mission time, three subsets. BRVR is close to 100 - SR for every method
    except BA-EPD (incomplete missions), so it is not drawn separately. QoS-EPD (SR ~ 30 %)
    lies below the axes and is omitted."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 6.5, 'font.family': 'serif'})
    panels = [('all', '(a) All'), ('fresh (SOH = 1)', '(b) Fresh'),
              ('aged and tight', '(c) Aged, tight budget')]
    fig, axs = plt.subplots(1, 3, figsize=(3.5, 2.3), sharey=True)
    sty = {'BA-EPD': ('#f47230', 's'), 'BA-EPD+SOH': ('#00b894', 'D'), 'Lag-RLS': ('#ee7fac', '^')}
    for ax, (n, title) in zip(axs, panels):
        for fam, col, mk, lab_f in ((GREEDY, '#6a4ce2', 'v', r'SOH-Greedy ($\epsilon_R$ 0.05$\to$0.3)'),
                                    (FIXED, '#7f7f7f', 'x', r'DARO, fixed $\lambda$ (0$\to$10)')):
            pts = [S[p][n] for p in fam]
            ax.plot([s['time'] for s in pts], [s['sr'] for s in pts], '-', color=col, marker=mk,
                    ms=2.5, lw=.8, label=lab_f)
        for p, (col, mk) in sty.items():
            s = S[p][n]
            ax.plot(s['time'], s['sr'], mk, color=col, ms=3.5, ls='', label=NAMES.get(p, p))
        s = S[DA][n]
        ax.plot(s['time'], s['sr'], '*', color='#008a17', ms=7, ls='', label='DARO')
        ax.set_title(title, fontsize=6.5)
        ax.set_ylim(30, 100)
        ax.grid(alpha=.3, lw=.5)
    axs[0].set_ylabel('Success rate SR [%]')
    h, lab = axs[0].get_legend_handles_labels()
    axs[1].set_xlabel('Mean mission time [min]', fontsize=6.5)
    fig.legend(h, lab, loc='lower center', ncol=3, fontsize=5.8, frameon=False,
               bbox_to_anchor=(0.5, -0.01), handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.4)
    fig.savefig(path, bbox_inches='tight')


CRITERIA = {
    # DARO's own objective (cost = -return: time, energy, QoS and reserve terms), i.e. what the
    # adaptive planner minimises; the fixed price with the lowest mean tuning cost is selected
    'cost': lambda rs: float(np.mean([-r['return'] for r in rs])),
    # reliability first: highest SR, ties broken by the shorter mean mission time
    'SR, then time': lambda rs: (-float(np.mean([r['ok_all'] for r in rs])),
                                 float(np.mean([r['mission_time_s'] for r in rs]))),
}
SPLITS = [(f'hold out {f}', (lambda r, f=f: r['family'] != f), (lambda r, f=f: r['family'] == f))
          for f in FAMS] + [
    ('tune fresh (SOH = 1), test aged (SOH < 1)',
     lambda r: r['tags'].get('soh', 1.0) >= 1.0 - 1e-9, lambda r: r['tags'].get('soh', 1.0) < 1.0 - 1e-9),
    ('tune aged (SOH < 1), test fresh (SOH = 1)',
     lambda r: r['tags'].get('soh', 1.0) < 1.0 - 1e-9, lambda r: r['tags'].get('soh', 1.0) >= 1.0 - 1e-9)]


def heldout(by):
    """Held-out validation of the best fixed energy price.

    For each split, the fixed price lambda* in {0, 0.1, 0.35, 1, 3, 10} is selected on the tuning
    missions by a criterion and evaluated on the disjoint test missions, paired with adaptive DARO
    (which is not tuned on any split). Leave-one-family-out (LOFO): every mission is a test mission
    exactly once, so the five held-out folds are also pooled into one cross-validated comparison."""
    out = ['\n## Held-out validation of the best fixed energy price\n',
           'lambda* is selected on the tuning missions and evaluated on held-out missions; '
           'differences are fixed(lambda*) - DARO on the test missions [cluster CI]. Cost = '
           '-return (DARO objective).\n']
    res = {}
    for crit, score in CRITERIA.items():
        out.append(f'\n### Criterion: {crit}\n')
        out.append('| split | lambda* | test n | DARO SR / time / cost | fixed SR / time / cost | '
                   'dSR pp | d time min | d cost |')
        out.append('|---|---|---|---|---|---|---|---|')
        pooled = {}                                   # LOFO: test key -> chosen policy
        for name, tune, test in SPLITS:
            best = min(FIXED, key=lambda p: score([r for r in by[p].values() if tune(r)]))
            a = {k: r for k, r in by[DA].items() if test(r)}
            b = {k: r for k, r in by[best].items() if test(r)}
            if name.startswith('hold out'):
                pooled.update({k: best for k in a})
            m = lambda v, key: float(np.mean([r[key] for r in v.values()]))   # noqa: E731
            dsr = paired(a, b, lambda r: 100 * r['ok_all'])
            dt = paired(a, b, lambda r: r['mission_time_s'] / 60)
            dc = paired(a, b, lambda r: -r['return'])
            lam = best.split('=')[-1]
            res[f'{crit}|{name}'] = dict(lam=lam, n=len(a), d_sr=dsr, d_time=dt, d_cost=dc)
            out.append(f"| {name} | {lam} | {len(a)} | {100 * m(a, 'ok_all'):.1f} / "
                       f"{m(a, 'mission_time_s') / 60:.2f} / {-m(a, 'return'):.3f} | "
                       f"{100 * m(b, 'ok_all'):.1f} / {m(b, 'mission_time_s') / 60:.2f} / "
                       f"{-m(b, 'return'):.3f} | {dsr[0]:+.1f} [{dsr[1][0]:+.1f}, {dsr[1][1]:+.1f}] | "
                       f"{dt[0]:+.2f} [{dt[1][0]:+.2f}, {dt[1][1]:+.2f}] | "
                       f"{dc[0]:+.3f} [{dc[1][0]:+.3f}, {dc[1][1]:+.3f}] |")
        a = by[DA]
        b = {k: by[p][k] for k, p in pooled.items()}
        dsr = paired(a, b, lambda r: 100 * r['ok_all'])
        dt = paired(a, b, lambda r: r['mission_time_s'] / 60)
        dc = paired(a, b, lambda r: -r['return'])
        dbr = paired(a, b, lambda r: 100 * float(r['reserve_viol'] > 0.5))
        sr_b = 100 * np.mean([r['ok_all'] for r in b.values()])
        t_b = np.mean([r['mission_time_s'] for r in b.values()]) / 60
        res[f'{crit}|LOFO pooled'] = dict(n=len(b), sr=sr_b, time=t_b, d_sr=dsr, d_time=dt,
                                          d_cost=dc, d_brvr=dbr)
        out.append(f"| **LOFO pooled (5 folds)** | per fold | {len(b)} | "
                   f"{100 * np.mean([r['ok_all'] for r in a.values()]):.1f} / "
                   f"{np.mean([r['mission_time_s'] for r in a.values()]) / 60:.2f} / "
                   f"{np.mean([-r['return'] for r in a.values()]):.3f} | {sr_b:.1f} / {t_b:.2f} / "
                   f"{np.mean([-r['return'] for r in b.values()]):.3f} | "
                   f"{dsr[0]:+.1f} [{dsr[1][0]:+.1f}, {dsr[1][1]:+.1f}] | "
                   f"{dt[0]:+.2f} [{dt[1][0]:+.2f}, {dt[1][1]:+.2f}] | "
                   f"{dc[0]:+.3f} [{dc[1][0]:+.3f}, {dc[1][1]:+.3f}] |")
    # in-sample oracle: the best fixed price chosen on all missions (upper bound for tuning)
    out.append('\n### Per-family best fixed price (in-sample, for reference)\n')
    out.append('| family | ' + ' | '.join(CRITERIA) + ' |')
    out.append('|---|' + '---|' * len(CRITERIA))
    for f in FAMS + ('all',):
        sel = [min(FIXED, key=lambda p: score([r for r in by[p].values()
                                               if f == 'all' or r['family'] == f])).split('=')[-1]
               for score in CRITERIA.values()]
        out.append(f'| {f} | ' + ' | '.join(sel) + ' |')
    return out, res


def main():
    by = load()
    miss = [p for p in POLS if len(by.get(p, {})) != 1590]
    assert not miss, f'incomplete policies: {[(p, len(by.get(p, {}))) for p in miss]}'
    S = {p: {n: stats({k: r for k, r in by[p].items() if f(r)}) for n, f in SUBSETS.items()}
         for p in POLS}
    out = ['# T-ASE revision P0-2/P0-3: stronger baselines and Pareto comparison\n',
           'Data: logs/tase_g5fix/{main,ablation} (DARO, baselines, fixed lambda=0) + '
           'logs/tase_rev_p0/main (SOH-Greedy, fixed lambda>0); 5 main families, 159 scenarios '
           'x 10 seeds = 1590 missions per method; seeds identical. Time and energy: mean over all '
           'missions (incomplete ones up to termination), as in the manuscript. CIs: 95 % scenario-cluster bootstrap stratified by family.\n']
    P = out.append
    for n in SUBSETS:
        P(f'\n## Means: {n} (n = {S[DA][n]["n"]} missions per method)\n')
        P('| method | SR % | CR % | time min | energy kJ | QoSVR % | BRVR % | dSOH ppm | dominance |')
        P('|---|---|---|---|---|---|---|---|---|')
        for p in POLS:
            s = S[p][n]
            dom = '' if p == DA else 'dominates DARO' if dominates(s, S[DA][n]) else \
                'dominated by DARO' if dominates(S[DA][n], s) else ''
            P(f"| {NAMES.get(p, p)} | {s['sr']:.1f} | {s['cr']:.1f} | {s['time']:.2f} | "
              f"{s['energy']:.2f} | {s['qosvr']:.2f} | {s['brvr']:.1f} | {s['dsoh']:.2f} | {dom} |")
    P('\n## Paired differences, other - DARO, all 1590 missions [cluster CI]\n')
    P('| method | dSR pp | dBRVR pp | dQoSVR pp | d energy kJ | d time, both successful [min] (n) |')
    P('|---|---|---|---|---|---|')
    pj = {}
    for p in POLS[1:]:
        sr = paired(by[DA], by[p], lambda r: 100 * r['ok_all'])
        bv = paired(by[DA], by[p], lambda r: 100 * float(r['reserve_viol'] > 0.5))
        qv = paired(by[DA], by[p], lambda r: r['qos_viol_pct'])
        en = paired(by[DA], by[p], lambda r: r['energy_kj'])
        n, tm, tci = paired_time_common(by[DA], by[p])
        pj[p] = dict(d_sr=sr, d_brvr=bv, d_qosvr=qv, d_energy=en, d_time_common=(n, tm, tci))
        f = lambda m, ci, d=1: f"{m:+.{d}f} [{ci[0]:+.{d}f}, {ci[1]:+.{d}f}]"   # noqa: E731
        P(f"| {NAMES.get(p, p)} | {f(*sr)} | {f(*bv)} | {f(*qv, d=2)} | {f(*en, d=2)} | {f(tm, tci, 2)} ({n}) |")
    P('\n## Paired time on commonly successful missions, by subset [min, other - DARO]\n')
    P('| method | ' + ' | '.join(SUBSETS) + ' |')
    P('|---|' + '---|' * len(SUBSETS))
    for p in POLS[1:]:
        cells = []
        for n, f in SUBSETS.items():
            a = {k: r for k, r in by[DA].items() if f(r)}
            b = {k: r for k, r in by[p].items() if f(r)}
            m, tm, tci = paired_time_common(a, b)
            cells.append(f'{tm:+.2f} [{tci[0]:+.2f}, {tci[1]:+.2f}] ({m})' if m > 1 else '-')
        P(f"| {NAMES.get(p, p)} | " + ' | '.join(cells) + ' |')
    P('\n## Parametric families at DARO\'s operating point (all missions)\n')
    P('Time [min] the family needs to reach DARO\'s SR / BRVR (linear '
      'interpolation between neighbouring settings; "not reached" = no setting attains it).\n')
    P('| subset | DARO SR / BRVR / time | greedy: time at DARO SR | greedy: time at DARO BRVR | '
      'fixed price: time at DARO SR | fixed price: time at DARO BRVR |')
    P('|---|---|---|---|---|---|')
    fam_at = {}
    for n in SUBSETS:
        d = S[DA][n]
        row = []
        for fam in (GREEDY, FIXED):
            c = [S[p][n] for p in fam]
            for key in ('sr', 'brvr'):
                t = time_at(c, key, d[key])
                fam_at[(n, fam[0], key)] = t
                row.append('not reached' if t is None else f'{t:.2f}')
        P(f"| {n} | {d['sr']:.1f} / {d['brvr']:.1f} / {d['time']:.2f} | " + ' | '.join(row) + ' |')
    P('\n## Paired differences by subset, other - DARO [cluster CI]: dSR pp; d time [min], all '
      'missions of the subset\n')
    P('| method | ' + ' | '.join(SUBSETS) + ' |')
    P('|---|' + '---|' * len(SUBSETS))
    psub = {}
    for p in POLS[1:]:
        cells = []
        for n, f in SUBSETS.items():
            a = {k: r for k, r in by[DA].items() if f(r)}
            b = {k: r for k, r in by[p].items() if f(r)}
            sr = paired(a, b, lambda r: 100 * r['ok_all'])
            tm = paired(a, b, lambda r: r['mission_time_s'] / 60)
            psub[f'{p}|{n}'] = dict(d_sr=sr, d_time=tm)
            cells.append(f'SR {sr[0]:+.1f} [{sr[1][0]:+.1f}, {sr[1][1]:+.1f}]; '
                         f't {tm[0]:+.2f} [{tm[1][0]:+.2f}, {tm[1][1]:+.2f}]')
        P(f"| {NAMES.get(p, p)} | " + ' | '.join(cells) + ' |')
    ho_lines, ho = heldout(by)
    out.extend(ho_lines)
    (OUT / 'report.md').write_text('\n'.join(out) + '\n')
    (OUT / 'pareto.json').write_text(json.dumps(dict(stats=S, paired=pj, paired_subsets=psub,
        heldout=ho, family_at={f'{k[0]}|{k[1]}|{k[2]}': v for k, v in fam_at.items()}), indent=1))
    img = ROOT / 'paper' / 'images'
    if img.is_dir():
        figure(S, img / 'exp_pareto.pdf')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
