#!/usr/bin/env python3
"""EVIS calibration / validation analysis of the speed-plateau runs.

    python3 cosim/analysis/evis_calibration.py logs/cosim/evis_calibration

Per run directory (<complexity>_s<seed>): batches.csv, control.csv, meta.json.
Steady-state batches: t >= plateau start + SETTLE_S, before the plateau end, and the
actual speed (at batch close) within +-SPEED_TOL of the plateau target (target 0:
speed < 0.02 m/s). Statistics per complexity x target speed x contrast threshold,
pooled over scene seeds; the per-seed means give the run-to-run spread.

Reference: envs.robot_env.EVENT_N (Table II, events per batch measured with a real
event camera in a different scene). Only magnitude and trend can be compared; the
single global threshold minimising the log-RMSE to the table is reported as a
reference-matched choice, not a physical calibration.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
from envs.robot_env import EVENT_N, EVENT_V, EVENT_C  # noqa: E402

SETTLE_S = 8.0
SPEED_TOL = 0.05
C_LEVEL = {'low': 1.0, 'medium': 2.0, 'high': 3.0}


def md(df: pd.DataFrame, index: bool = False) -> str:
    """Markdown table without the optional tabulate dependency."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for row in df.itertuples(index=False):
        out.append('| ' + ' | '.join(str(x) for x in row) + ' |')
    return '\n'.join(out)


def plateaus(schedule, t_end):
    out = []
    for i, (t0, v, _f) in enumerate(schedule):
        t1 = schedule[i + 1][0] if i + 1 < len(schedule) else t_end
        out.append((float(t0), float(t1), float(v)))
    return out


def load_run(d: Path):
    meta = json.loads((d / 'meta.json').read_text())
    if not meta.get('episodes'):
        return None
    b = pd.read_csv(d / 'batches.csv')
    c = pd.read_csv(d / 'control.csv')
    t0 = float(c['t_sim_abs'].iloc[0] - c['t_s'].iloc[0])
    b['t_rel'] = b['t_start'] - t0
    sched = meta['config']['controller']['schedule']
    tend = float(meta['config']['mission']['max_time_s'])
    b['target'] = np.nan
    b['steady'] = False
    for p0, p1, v in plateaus(sched, tend):
        m = (b['t_rel'] >= p0) & (b['t_rel'] + 0.04 <= p1 + 1e-9)
        b.loc[m, 'target'] = v
        ok = b['speed_mps'] < 0.02 if v == 0 else (b['speed_mps'] - v).abs() <= SPEED_TOL
        b.loc[m & (b['t_rel'] >= p0 + SETTLE_S) & ok, 'steady'] = True
    ep = meta['episodes'][0]
    info = dict(rtf=ep['rtf'], wall_s=ep['wall_s'], sim_s=ep['sim_s'], batches_ok=ep['all_batches_complete'],
                termination=ep['termination'], complexity=meta['config']['environment']['complexity'],
                seed=meta['config']['environment']['scene_seed'],
                frame_dt_err_max=meta.get('frame_dt_err_max'))
    return b, c, info


def main(root):
    root = Path(root)
    runs = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / 'meta.json').exists()):
        r = load_run(d)
        if r is not None:
            runs[d.name] = r
    if not runs:
        raise SystemExit('no finished runs')
    b0 = next(iter(runs.values()))[0]
    thr_cols = ['n_events'] + sorted([k for k in b0.columns if k.startswith('n_C')],
                                     key=lambda k: float(k[3:]))
    thr_vals = {'n_events': 0.2}
    thr_vals.update({k: float(k[3:]) for k in thr_cols if k != 'n_events'})

    rows, per_seed = [], []
    for name, (b, c, info) in runs.items():
        st = b[b['steady']]
        for v, g in st.groupby('target'):
            r = dict(run=name, complexity=info['complexity'], seed=info['seed'], target=v,
                     n_batches=len(g), speed_mean=g['speed_mps'].mean(), speed_std=g['speed_mps'].std(),
                     proc_ms_mean=g['proc_ms'].mean(), on_frac=(g['n_on'].sum() / max(g['n_events'].sum(), 1)))
            for k in thr_cols:
                r[f'mean_{thr_vals[k]:g}'] = g[k].mean()
            per_seed.append(r)
        for k in thr_cols:
            for v, g in st.groupby('target'):
                x = g[k].to_numpy(float)
                rows.append(dict(complexity=info['complexity'], seed=info['seed'], target=v,
                                 C=thr_vals[k], values=x))
    ps = pd.DataFrame(per_seed)

    stats = []
    df = pd.DataFrame(rows)
    for (cx, v, C), g in df.groupby(['complexity', 'target', 'C']):
        x = np.concatenate(g['values'].to_list())
        seed_means = [float(np.mean(a)) for a in g['values']]
        stats.append(dict(complexity=cx, target=v, C=C, n=len(x), mean=x.mean(), median=np.median(x),
                          std=x.std(ddof=1) if len(x) > 1 else np.nan, p95=np.percentile(x, 95),
                          p99=np.percentile(x, 99), seed_mean_min=min(seed_means), seed_mean_max=max(seed_means),
                          n_seeds=len(seed_means)))
    st = pd.DataFrame(stats)

    # ON/OFF and timing (primary threshold) per complexity x speed
    agg = ps.groupby(['complexity', 'target']).agg(speed_mean=('speed_mean', 'mean'),
                                                   speed_std=('speed_std', 'mean'),
                                                   on_frac=('on_frac', 'mean'),
                                                   proc_ms_per_batch=('proc_ms_mean', 'mean'),
                                                   n_batches=('n_batches', 'sum')).reset_index()

    # reference comparison
    def ref(cx, v):
        return float(np.interp(v, EVENT_V, EVENT_N[list(EVENT_C).index(C_LEVEL[cx])])) if v >= 0.5 else np.nan
    st['ref'] = [ref(cx, v) for cx, v in zip(st['complexity'], st['target'])]
    fit = []
    for C, g in st[st['target'] >= 1].groupby('C'):
        lr = np.log(g['mean'] / g['ref'])
        fit.append(dict(C=C, log_rmse=float(np.sqrt(np.mean(lr ** 2))), mean_ratio=float(np.exp(lr.mean())),
                        max_abs_log=float(lr.abs().max())))
    fit = pd.DataFrame(fit).sort_values('C')
    best = fit.loc[fit['log_rmse'].idxmin()]

    # calibration / validation split over scene layouts (seeds): choose C on CAL_SEEDS,
    # report the error on the held-out seeds. (Against the same digitised reference.)
    df['ref'] = [ref(cx, v) for cx, v in zip(df['complexity'], df['target'])]
    df['mean'] = [float(np.mean(x)) for x in df['values']]
    seeds = sorted(df['seed'].unique())
    split = None
    if len(seeds) >= 2:
        cal_s, val_s = seeds[:-1], seeds[-1:]
        def err(sub):
            g = sub[sub['target'] >= 1].groupby(['complexity', 'target', 'C'])[['mean', 'ref']].mean().reset_index()
            return {C: float(np.sqrt(np.mean(np.log(h['mean'] / h['ref']) ** 2))) for C, h in g.groupby('C')}
        e_cal, e_val = err(df[df['seed'].isin(cal_s)]), err(df[df['seed'].isin(val_s)])
        c_sel = min(e_cal, key=e_cal.get)
        split = dict(cal_seeds=[int(x) for x in cal_s], val_seeds=[int(x) for x in val_s], C_selected=c_sel,
                     log_rmse_cal=e_cal[c_sel], log_rmse_val=e_val[c_sel],
                     val_by_C={f'{k:g}': v for k, v in e_val.items()})

    # monotonicity / ordering checks (pooled means)
    checks = {}
    for C, g in st.groupby('C'):
        piv = g.pivot(index='target', columns='complexity', values='mean')
        mono = {cx: bool(np.all(np.diff(piv[cx].dropna().to_numpy()) > 0)) for cx in piv.columns}
        order = {f'{v:g}': bool(piv.loc[v, 'low'] < piv.loc[v, 'medium'] < piv.loc[v, 'high'])
                 for v in piv.index if {'low', 'medium', 'high'} <= set(piv.columns)}
        checks[f'{C:g}'] = dict(monotone_in_speed=mono, low_lt_medium_lt_high=order)

    run_info = pd.DataFrame([dict(run=n, **{k: v for k, v in r[2].items()}) for n, r in runs.items()])
    out = dict(settle_s=SETTLE_S, speed_tol=SPEED_TOL, runs=run_info.to_dict('records'),
               stats=st.drop(columns=[]).to_dict('records'), onoff_timing=agg.to_dict('records'),
               reference_fit=fit.to_dict('records'), best_C=float(best['C']), checks=checks, cal_val_split=split)
    (root / 'summary.json').write_text(json.dumps(out, indent=1, default=float))

    lines = ['# EVIS calibration summary (auto-generated)', '',
             f'Steady batches: t >= plateau start + {SETTLE_S:g} s, |v - target| <= {SPEED_TOL} m/s.', '',
             '## Runs', '', md(run_info.round(3)), '',
             '## Mean events/batch (pooled seeds) vs reference Table II', '']
    for C in sorted(st['C'].unique()):
        g = st[st['C'] == C]
        piv = g.pivot(index='target', columns='complexity', values='mean').round(0)
        refp = g.pivot(index='target', columns='complexity', values='ref').round(0)
        tab = piv.copy().astype(object)
        for i in piv.index:
            for j in piv.columns:
                r = refp.loc[i, j]
                tab.loc[i, j] = f'{piv.loc[i, j]:.0f}' + ('' if not np.isfinite(r) else f' / {r:.0f}')
        lines += [f'### C = {C:g} (EVIS / reference)', '', md(tab, index=True), '']
    lines += ['## Full statistics', '', md(st.round({k: 1 for k in ('mean', 'median', 'std', 'p95', 'p99', 'seed_mean_min', 'seed_mean_max', 'ref')})), '',
              '## Speed, ON fraction, processing time (primary C = 0.2)', '', md(agg.round(3)), '',
              '## Global threshold vs reference (1-5 m/s, 3 complexities)', '', md(fit.round(3)), '',
              f'Reference-matched single threshold (all runs): C = {best["C"]:g}', '',
              f'Calibration/validation split over scene seeds: {json.dumps(split)}', '',
              '## Trend checks', '', '```', json.dumps(checks, indent=1), '```']
    (root / 'summary.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / 'logs' / 'cosim' / 'evis_calibration')
