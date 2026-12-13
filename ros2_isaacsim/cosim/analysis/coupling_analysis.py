#!/usr/bin/env python3
"""Motion-computing coupling of APP-OP on the Orin NX, from the existing profiling data.

Per (scene complexity, speed plateau, CPU frequency), over all CPU-mapping recordings
(seeds 7/8/9; plant/controller/validation sets pooled: this is a data analysis, not a fit):
  * capacity throughput per repeat (min / median), margin to QoS = 25 batch/s;
  * paced (25 Hz) board power VDD_IN, mean latency and the latency drift over the window
    (queue growth: a positive slope means the 25 Hz input is not sustained);
  * minimum QoS-feasible frequency (seed 7 only: the full 12-level grid), two criteria:
      'median'   median over repeats >= 25 (what an average-throughput model says),
      'reliable' every repeat >= 25 in capacity mode AND no queue growth in paced mode
                 (latency slope <= 1 ms per batch, all 60 batches served in every repeat);
  * energy per metre at that frequency: (P_motor(v) + P_compute) / v, P_motor from the
    nominal motor model of envs.robot_env, P_compute = measured paced VDD_IN.
GPU-mapping data (seed 7 only) are summarised the same way.

    python cosim/analysis/coupling_analysis.py  -> logs/orin_profiling/coupling/{points.csv, summary.md, summary.json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DARO = ROOT.parent
sys.path.insert(0, str(DARO))
RAW = DARO / 'logs' / 'orin_profiling' / 'raw'
OUT = DARO / 'logs' / 'orin_profiling' / 'coupling'
Q_REF = 25.0
SLOPE_TOL = 1e-3          # s per batch


def latency_slope(batch_csv: Path) -> float:
    """Slope of per-batch latency over the paced window [s per batch]."""
    try:
        b = pd.read_csv(batch_csv)
    except Exception:
        return float('nan')
    end = b['end_of'] if 'end_of' in b else b['end']
    ok = end > 0
    if ok.sum() < 5:
        return float('nan')
    lat = (end - b['t_release'])[ok].to_numpy()
    return float(np.polyfit(np.arange(lat.size), lat, 1)[0])


def load(mapping: str) -> pd.DataFrame:
    rows = []
    for f in sorted(RAW.glob(f'{mapping}_*_sub_*.csv')):
        d = pd.read_csv(f)
        rec = d['recording'].iloc[0].replace('.bin', '')
        d['complexity'] = rec.split('_')[0]
        d['seed'] = rec.split('_')[1]
        d['speed'] = (d['first'] // 60).astype(int)          # plateau index = speed [m/s]
        bdir = RAW / 'batches' / f.stem
        if (d['mode'] == 'paced').all():
            d['lat_slope'] = [latency_slope(bdir / str(c)) for c in d['batch_csv']]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def motor_w(v: float) -> float:
    from envs.robot_env import RobotParams
    p = RobotParams()
    return p.motor_base_w + p.motor_linear_w_per_mps * v + p.motor_cubic_w_per_mps3 * v ** 3 if v > 0 else 0.0


def points(df: pd.DataFrame) -> pd.DataFrame:
    keys = ['complexity', 'seed', 'speed', 'set_khz']
    cap = df[df['mode'] == 'capacity'].groupby(keys).agg(
        n=('ev_mean', 'median'), q_min=('throughput_bps', 'min'), q_med=('throughput_bps', 'median'),
        q_reps=('throughput_bps', 'size'))
    pac = df[df['mode'] == 'paced'].groupby(keys).agg(
        p_in=('p_in_w', 'median'), lat=('latency_mean_s', 'median'), lat_max=('latency_max_s', 'max'),
        served_min=('done', 'min'), slope_max=('lat_slope', 'max'))
    pt = cap.join(pac, how='inner').reset_index()
    pt['margin_min'] = pt['q_min'] / Q_REF - 1.0
    pt['feasible_median'] = pt['q_med'] >= Q_REF
    pt['feasible_reliable'] = ((pt['q_min'] >= Q_REF) & (pt['slope_max'] <= SLOPE_TOL)
                               & (pt['served_min'] >= 60))
    pt['e_per_m'] = [(motor_w(v) + p) / v if v > 0 else np.nan for v, p in zip(pt['speed'], pt['p_in'])]
    return pt


def min_feasible(pt: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (c, s, v), g in pt.groupby(['complexity', 'seed', 'speed']):
        g = g.sort_values('set_khz')
        row = dict(complexity=c, seed=s, speed=v, n=float(g['n'].median()))
        for crit in ('median', 'reliable'):
            ok = g[g['feasible_' + crit]]
            if ok.empty:
                row.update({f'f_{crit}_khz': np.nan, f'p_{crit}_w': np.nan, f'e_{crit}_jpm': np.nan,
                            f'margin_{crit}': np.nan})
            else:
                r = ok.iloc[0]
                row.update({f'f_{crit}_khz': int(r['set_khz']), f'p_{crit}_w': float(r['p_in']),
                            f'e_{crit}_jpm': float(r['e_per_m']), f'margin_{crit}': float(r['margin_min'])})
        out.append(row)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ['# Motion-computing coupling of APP-OP (Orin NX, auto-generated)', '']
    summ = {}
    for mapping in ('cpu', 'gpu'):
        df = load(mapping)
        pt = points(df)
        pt.to_csv(OUT / f'points_{mapping}.csv', index=False)
        # minimum feasible frequency on the full 12-level grid only (seed 7; seeds 8/9 were
        # measured on 6-level grids, which would turn grid gaps into apparent differences)
        mf = min_feasible(pt[pt['seed'] == 's7'])
        mf.to_csv(OUT / f'min_feasible_{mapping}.csv', index=False)
        lines += [f'## {mapping.upper()} mapping', '',
                  f'points (complexity x seed x speed x frequency): {len(pt)}; recordings: '
                  f'{sorted(set(pt.complexity + "_" + pt.seed))}', '']
        # throughput sensitivity to N and to f
        lines += ['### Capacity throughput (median over repeats), by frequency', '',
                  '| kHz | q min over points | q max over points | spread (max-min)/median | '
                  'corr(q, N) | P_in paced range W |', '|---|---|---|---|---|---|']
        for k, g in pt.groupby('set_khz'):
            corr = float(np.corrcoef(g['n'], g['q_med'])[0, 1]) if g['n'].std() > 0 else np.nan
            lines.append('| %d | %.1f | %.1f | %.1f %% | %+.2f | %.2f-%.2f |' % (
                k, g.q_med.min(), g.q_med.max(), 100 * (g.q_med.max() - g.q_med.min()) / g.q_med.median(),
                corr, g.p_in.min(), g.p_in.max()))
        # feasibility near the QoS boundary
        lines += ['', '### Near the QoS boundary (all points at the frequency)', '',
                  '| kHz | points | median >= 25 | every repeat >= 25 | no queue growth (paced) | '
                  'reliable | margin (per-repeat min) range |', '|---|---|---|---|---|---|---|']
        for k, g in pt.groupby('set_khz'):
            if not (800000 <= k <= 1300000) and mapping == 'cpu':
                continue
            lines.append('| %d | %d | %d | %d | %d | %d | %+.1f%% .. %+.1f%% |' % (
                k, len(g), g.feasible_median.sum(), (g.q_min >= Q_REF).sum(), (g.slope_max <= SLOPE_TOL).sum(),
                g.feasible_reliable.sum(), 100 * g.margin_min.min(), 100 * g.margin_min.max()))
        # minimum feasible frequency per speed / complexity
        lines += ['', '### Minimum QoS-feasible frequency per scene and speed (seed 7, full frequency grid)', '',
                  '| scene | speed m/s | N (median) | f_min median-criterion kHz | f_min reliable kHz | '
                  'P_compute at reliable f W | energy per metre J/m | margin at reliable f |',
                  '|---|---|---|---|---|---|---|---|']
        for (c, v), g in mf.groupby(['complexity', 'speed']):
            def rng(col, fmt):
                a = g[col].dropna()
                if a.empty:
                    return 'none'
                return (fmt % a.min()) if a.min() == a.max() else (fmt % a.min()) + '-' + (fmt % a.max())
            lines.append('| %s | %d | %.0f | %s | %s | %s | %s | %s |' % (
                c, v, g.n.median(), rng('f_median_khz', '%d'), rng('f_reliable_khz', '%d'),
                rng('p_reliable_w', '%.2f'), rng('e_reliable_jpm', '%.1f'), rng('margin_reliable', '%+.2f')))
        fr = mf['f_reliable_khz'].dropna()
        summ[mapping] = dict(points=len(pt), f_reliable_values=sorted(set(int(x) for x in fr)),
                             f_median_values=sorted(set(int(x) for x in mf['f_median_khz'].dropna())),
                             p_range_w=[float(pt.p_in.min()), float(pt.p_in.max())])
        lines += ['', 'distinct reliable minimum frequencies: %s; median-criterion: %s' % (
            summ[mapping]['f_reliable_values'], summ[mapping]['f_median_values']), '']
    (OUT / 'summary.md').write_text('\n'.join(lines) + '\n')
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=1))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
