"""T-ASE P0-F: statistically corrected report over benchmark raw.jsonl files.

Differences to the legacy report (evaluation/benchmark.report, kept unchanged):
  * scenario-weighted ("all missions") AND family-weighted (mean of the five family means)
    averages; the suite has 90 combined / 27 degradation / 24 tight / 15 mismatch / 3 switch
    scenarios, so the scenario-weighted mean is 57 % 'combined';
  * paired differences with two CIs: mission-iid bootstrap (legacy) and scenario-cluster
    bootstrap (stratified by family), which respects the correlation of the 10 seeds of a
    scenario; the cluster CI is the primary one;
  * mission time conditional on completion, and paired on commonly completed missions
    (early termination of a failed mission is never counted as "faster");
  * success = completed AND reserve kept AND QoS violated in <= rho = 5 % of the steps;
  * per-mission QoS-violation distribution (median / p95 / max, share of missions > rho),
    reserve-shortfall magnitude, failure reasons, budget-mode (QoS-relaxing) usage;
  * separated costs: legacy -R, mission execution cost J_exec, full cost J_DA
    (evaluation/metrics.separated_metrics);
  * integrity: duplicates, missing (scenario, seed) pairs, record counts.

    python -m evaluation.tase_report --inputs logs/tase_p0_fixed/main/raw.jsonl ... --ref 'DA-Lag-RLS (w=16000)' --out logs/tase_p0_fixed/report_main.md
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

FAMS = ('tight', 'switch', 'mismatch', 'combined', 'degradation')
RHO_PCT = 5.0


def load(paths, policies=None):
    rows, dup = {}, collections.Counter()
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            r['family'] = {'tight_mismatch': 'combined'}.get(r['family'], r['family'])
            if r['family'] not in FAMS or (policies and r['policy'] not in policies):
                continue
            k = (r['family'], r['scenario'], r['seed_i'])
            pol = rows.setdefault(r['policy'], {})
            if k in pol:
                dup[r['policy']] += 1
                continue                     # first occurrence wins (same code + seed => identical)
            pol[k] = r
    return rows, dup


def integrity(rows, dup):
    keys = set().union(*[set(v) for v in rows.values()])
    out = {}
    for n, v in rows.items():
        fams = collections.Counter(k[0] for k in v)
        out[n] = dict(n=len(v), duplicates=dup.get(n, 0), missing=len(keys - set(v)),
                      scenarios=len({k[:2] for k in v}), families=dict(fams))
    return out


def _cluster_boot(keys, d, n=2000, seed=0, family_weighted=False):
    """95 % CI of the mean of d (dict key -> value) resampling scenarios within families."""
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in keys:
        by[k[0]][k[1]].append(d[k])
    fam_sc = {f: [np.array(v) for v in s.values()] for f, s in by.items()}
    stats = []
    for _ in range(n):
        tot, cnt, fm = 0.0, 0, []
        for f, scs in fam_sc.items():
            idx = rng.integers(0, len(scs), len(scs))
            s = np.concatenate([scs[i] for i in idx])
            tot += s.sum()
            cnt += len(s)
            fm.append(s.mean())
        stats.append(np.mean(fm) if family_weighted else tot / cnt)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def _iid_boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fam_weighted(v, f):
    """Mean of the family means of f(row)."""
    return float(np.mean([np.mean([f(r) for k, r in v.items() if k[0] == fam])
                          for fam in FAMS if any(k[0] == fam for k in v)]))


def summary(v):
    rs = list(v.values())
    g = lambda m: np.array([float(r.get(m, np.nan)) for r in rs])   # noqa: E731
    comp = g('completed') > 0.5
    q = g('qos_viol_pct')
    rv = g('reserve_viol') > 0.5
    short = g('reserve_short') if 'reserve_short' in rs[0] else np.full(len(rs), np.nan)
    reasons = collections.Counter(r.get('fail_reason', 'n/a') for r in rs)
    budget = [r['diag'].get('budget_plans', 0) > 0 for r in rs if 'diag' in r]
    return dict(
        n=len(rs),
        cost_R=float(-g('return').mean()), cost_R_fw=fam_weighted(v, lambda r: -r['return']),
        j_exec=float(np.nanmean(g('j_exec'))), j_da=float(np.nanmean(g('j_da'))),
        completion_pct=100 * comp.mean(),
        success_pct=100 * float(np.nanmean(g('ok_all'))) if 'ok_all' in rs[0] else float('nan'),
        time_min_all=float(g('mission_time_s').mean() / 60),
        time_min_completed=float(g('mission_time_s')[comp].mean() / 60) if comp.any() else float('nan'),
        energy_kj=float(g('energy_kj').mean()),
        energy_kj_completed=float(g('energy_kj')[comp].mean()) if comp.any() else float('nan'),
        qos_pct_mean=float(q.mean()), qos_pct_median=float(np.median(q)),
        qos_pct_p95=float(np.percentile(q, 95)), qos_pct_max=float(q.max()),
        qos_missions_over_rho_pct=float(100 * (q > RHO_PCT + 1e-9).mean()),
        reserve_viol_pct=100 * rv.mean(),
        reserve_short_mean_violators_pct=float(100 * np.nanmean(short[rv])) if rv.any() else 0.0,
        reserve_short_max_pct=float(100 * np.nanmax(short)) if np.isfinite(short).any() else float('nan'),
        dsoh_ppm=float(g('delta_soh_ppm').mean()),
        fail_reasons=dict(reasons),
        budget_mode_missions_pct=100 * float(np.mean(budget)) if budget else float('nan'),
    )


def paired(ref, oth, metric, sign=1.0):
    """Mean of sign * (oth - ref) over common keys, iid and cluster CIs, family-weighted."""
    ks = sorted(set(ref) & set(oth))
    d = {k: sign * (float(oth[k][metric]) - float(ref[k][metric])) for k in ks}
    x = np.array([d[k] for k in ks])
    fw = float(np.mean([np.mean([d[k] for k in ks if k[0] == f]) for f in FAMS if any(k[0] == f for k in ks)]))
    return dict(mean=float(x.mean()), ci_iid=_iid_boot(x), ci_cluster=_cluster_boot(ks, d),
                fw=fw, ci_cluster_fw=_cluster_boot(ks, d, family_weighted=True), n=len(ks))


def paired_time(ref, oth, cond):
    """Paired mission-time difference [min] (oth - ref) on missions where cond holds for both."""
    ks = [k for k in sorted(set(ref) & set(oth)) if cond(ref[k]) and cond(oth[k])]
    if len(ks) < 2:
        return dict(n=len(ks))
    d = {k: (oth[k]['mission_time_s'] - ref[k]['mission_time_s']) / 60 for k in ks}
    return dict(n=len(ks), mean=float(np.mean(list(d.values()))), ci_cluster=_cluster_boot(ks, d))


def fmt_ci(p, key='ci_cluster', dig=3):
    lo, hi = p[key]
    return f"{p['mean']:+.{dig}f} [{lo:+.{dig}f}, {hi:+.{dig}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--ref', default='DA-Lag-RLS (w=16000)')
    ap.add_argument('--policies', nargs='+', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--families', nargs='+', default=None, help='override the family list (e.g. aged_full)')
    a = ap.parse_args()
    global FAMS
    if a.families:
        FAMS = tuple(a.families)
    rows, dup = load(a.inputs, a.policies)
    names = a.policies or list(rows)
    names = [n for n in names if n in rows]
    ref = rows[a.ref]
    L = []
    P = L.append
    P(f'# T-ASE corrected report\n\nInputs: {", ".join(a.inputs)}  \nReference: {a.ref}\n')
    P('## Integrity\n\n| policy | records | scenarios | duplicates | missing |\n|---|---|---|---|---|')
    integ = integrity(rows, dup)
    for n in names:
        i = integ[n]
        P(f"| {n} | {i['n']} | {i['scenarios']} | {i['duplicates']} | {i['missing']} |")
    S = {n: summary(rows[n]) for n in names}
    P('\n## Outcomes (all missions; time also conditional on completion)\n')
    P('| policy | -R (scen.-w.) | -R (fam.-w.) | J_exec | J_DA | compl. % | success % | time all [min] | time compl. [min] | energy [kJ] | res. viol. % | shortfall of violators [SOC %] | QoS % mean / p95 / max | missions QoS>5 % | dSOH [ppm] | budget-mode missions % | failures |')
    P('|---' * 17 + '|')
    for n in names:
        s = S[n]
        fails = {k: v for k, v in s['fail_reasons'].items() if k != 'none'}
        P(f"| {n} | {s['cost_R']:.3f} | {s['cost_R_fw']:.3f} | {s['j_exec']:.3f} | {s['j_da']:.3f} | "
          f"{s['completion_pct']:.1f} | {s['success_pct']:.1f} | {s['time_min_all']:.2f} | {s['time_min_completed']:.2f} | "
          f"{s['energy_kj']:.2f} | {s['reserve_viol_pct']:.1f} | {s['reserve_short_mean_violators_pct']:.2f} | "
          f"{s['qos_pct_mean']:.2f} / {s['qos_pct_p95']:.2f} / {s['qos_pct_max']:.1f} | {s['qos_missions_over_rho_pct']:.1f} | "
          f"{s['dsoh_ppm']:.2f} | {s['budget_mode_missions_pct']:.1f} | {fails or '-'} |")
    P(f'\n## Paired differences vs {a.ref} (other - ref; positive cost = ref better)\n')
    P('Primary CI: scenario-cluster bootstrap (stratified by family). fw = family-weighted.\n')
    P('| policy | d(-R) [cluster CI] | d(-R) iid CI | d(-R) fw [cluster CI] | d J_exec | d J_DA | d time, both completed [min] | d time, both successful [min] |')
    P('|---' * 8 + '|')
    PD = {}
    for n in names:
        if n == a.ref:
            continue
        o = rows[n]
        pr = paired(ref, o, 'return', -1.0)
        pe = paired(ref, o, 'j_exec') if 'j_exec' in next(iter(o.values())) else None
        pda = paired(ref, o, 'j_da') if 'j_da' in next(iter(o.values())) else None
        tc = paired_time(ref, o, lambda r: r['completed'] > 0.5)
        ts = paired_time(ref, o, lambda r: r.get('ok_all', 0) > 0.5)
        PD[n] = dict(R=pr, j_exec=pe, j_da=pda, time_completed=tc, time_success=ts)
        tcs = f"{tc['mean']:+.2f} [{tc['ci_cluster'][0]:+.2f}, {tc['ci_cluster'][1]:+.2f}] (n={tc['n']})" if 'mean' in tc else '-'
        tss = f"{ts['mean']:+.2f} [{ts['ci_cluster'][0]:+.2f}, {ts['ci_cluster'][1]:+.2f}] (n={ts['n']})" if 'mean' in ts else '-'
        P(f"| {n} | {fmt_ci(pr)} | [{pr['ci_iid'][0]:+.3f}, {pr['ci_iid'][1]:+.3f}] | "
          f"{pr['fw']:+.3f} [{pr['ci_cluster_fw'][0]:+.3f}, {pr['ci_cluster_fw'][1]:+.3f}] | "
          f"{fmt_ci(pe) if pe else '-'} | {fmt_ci(pda) if pda else '-'} | {tcs} | {tss} |")
    P('\n## Cost -R per family (mean over missions)\n')
    P('| policy | ' + ' | '.join(FAMS) + ' |\n' + '|---' * (len(FAMS) + 1) + '|')
    for n in names:
        v = rows[n]
        P(f'| {n} | ' + ' | '.join(f"{-np.mean([r['return'] for k, r in v.items() if k[0] == f]):.3f}" for f in FAMS) + ' |')
    P('\n## Reserve violations / success per family [%]\n')
    P('| policy | ' + ' | '.join(f'{f} rv / succ' for f in FAMS) + ' |\n' + '|---' * (len(FAMS) + 1) + '|')
    for n in names:
        v = rows[n]
        cells = []
        for f in FAMS:
            rr = [r for k, r in v.items() if k[0] == f]
            cells.append(f"{100 * np.mean([r['reserve_viol'] for r in rr]):.1f} / "
                         f"{100 * np.mean([r.get('ok_all', np.nan) for r in rr]):.1f}")
        P(f'| {n} | ' + ' | '.join(cells) + ' |')
    Path(a.out).write_text('\n'.join(L) + '\n')
    Path(a.out).with_suffix('.json').write_text(json.dumps(dict(integrity=integ, summary=S, paired=PD), indent=1))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
