#!/usr/bin/env python3
"""Exploratory FA-Harris profiling on the Orin NX (logs/orin_profiling/raw/fa/).

FA-Harris alone (capacity + paced 25 Hz) on the six speed plateaus of the low/medium/high
seed-7 recordings at 0.4992 / 0.96 / 1.4208 / 1.984 GHz, 3 repeats; and FA-Harris (paced)
concurrently with APP-OP (paced; CPU or GPU optical flow) on medium/high.

    python cosim/analysis/fa_harris_analysis.py -> logs/orin_profiling/fa_harris/{points.csv, summary.md}
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DARO = ROOT.parent
RAW = DARO / 'logs' / 'orin_profiling' / 'raw'
OUT = DARO / 'logs' / 'orin_profiling' / 'fa_harris'
Q_REF = 25.0


def _load(pattern):
    fr = []
    for f in sorted((RAW / 'fa').glob(pattern)):
        d = pd.read_csv(f)
        d['file'] = f.stem
        d['complexity'] = f.stem.split('_')[1]
        # a crashed progress line left one row that was re-measured: keep the last
        d = d.drop_duplicates(['first', 'set_khz', 'repeat', 'mode'], keep='last')
        fr.append(d)
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    al = _load('fa_*_s7_capacity.csv')
    pa = _load('fa_*_s7_paced.csv')
    co = _load('fa_*_s7_co_*.csv')
    for d in (al, pa, co):
        if not d.empty:
            d['speed'] = (d['first'] // 60).astype(int)
    keys = ['complexity', 'speed', 'set_khz']
    cap = al.groupby(keys).agg(n=('ev_mean', 'median'), q_min=('throughput_bps', 'min'),
                              q_med=('throughput_bps', 'median'), us_ev=('us_per_event', 'median'),
                              corners=('corners', 'median'), reps=('throughput_bps', 'size'))
    pac = pa.groupby(keys).agg(p_in=('p_in_w', 'median'), lat=('latency_mean_s', 'median'),
                               served=('on_time', 'min'), t_max=('t_cpu_max_c', 'max'),
                               cool=('cool_state_max', 'max'))
    pt = cap.join(pac, how='left').reset_index()
    pt['feasible'] = pt['q_min'] >= Q_REF
    pt.to_csv(OUT / 'points.csv', index=False)
    L = ['# FA-Harris exploratory profiling (Orin NX, auto-generated)', '',
         'Per-event cost and throughput (capacity, median of 3 repeats; min over repeats for feasibility).', '',
         '| scene | speed m/s | N/batch | kHz | q median | q min | us/event | corners/batch | P_in paced W | '
         'paced latency s | QoS-feasible (every repeat >= 25) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in pt.itertuples():
        L.append('| %s | %d | %.0f | %d | %.1f | %.1f | %.2f | %.0f | %.2f | %.3f | %s |' % (
            r.complexity, r.speed, r.n, r.set_khz, r.q_med, r.q_min, r.us_ev, r.corners, r.p_in, r.lat,
            'yes' if r.feasible else 'no'))
    # minimum feasible frequency and maximum feasible speed
    L += ['', '## Minimum QoS-feasible frequency per scene and speed (measured grid: 0.50 / 0.96 / 1.42 / 1.98 GHz)', '',
          '| scene | speed 0 | 1 | 2 | 3 | 4 | 5 m/s |', '|---|---|---|---|---|---|---|']
    for c, g in pt.groupby('complexity'):
        cells = []
        for v in range(6):
            ok = g[(g.speed == v) & g.feasible].sort_values('set_khz')
            cells.append('%.2f GHz' % (ok.set_khz.iloc[0] / 1e6) if len(ok) else 'none')
        L.append('| %s | %s |' % (c, ' | '.join(cells)))
    # throughput model check: q ~ 1 / (a + b N) per frequency
    L += ['', '## Throughput vs events: fit 1/q = a + b N per frequency (moving plateaus, all scenes)', '',
          '| kHz | a ms | b us/event | R^2 | N at q = 25 |', '|---|---|---|---|---|']
    for k, g in pt[pt.speed > 0].groupby('set_khz'):
        y = 1.0 / g.q_med.values
        A = np.c_[np.ones(len(g)), g.n.values]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - np.sum((A @ coef - y) ** 2) / np.sum((y - y.mean()) ** 2)
        n25 = (1 / Q_REF - coef[0]) / coef[1] if coef[1] > 0 else np.nan
        L.append('| %d | %.2f | %.3f | %.3f | %.0f |' % (k, 1e3 * coef[0], 1e6 * coef[1], r2, n25))
    L += ['', 'Power range over all paced points: %.2f-%.2f W; CPU temperature max %.1f C; cooling state max %d.' % (
        pt.p_in.min(), pt.p_in.max(), pt.t_max.max(), pt.cool.max())]
    # concurrency
    if not co.empty:
        co['mapping'] = co['file'].str.split('_').str[-1]
        a_fa = pa.groupby(keys).agg(fa_alone_served=('on_time', 'median'), fa_alone_lat=('latency_mean_s', 'median'),
                                    p_alone=('p_in_w', 'median'))
        opc = []
        for f in sorted(RAW.glob('cpu_*_s7_sub_paced.csv')) + sorted(RAW.glob('gpu_*_s7_sub_paced.csv')):
            d = pd.read_csv(f)
            d['complexity'] = f.stem.split('_')[1]
            d['mapping'] = f.stem.split('_')[0]
            d['speed'] = (d['first'] // 60).astype(int)
            opc.append(d)
        op = pd.concat(opc).groupby(['mapping'] + keys).agg(op_alone_served=('on_time', 'median'),
                                                           op_alone_lat=('latency_mean_s', 'median'))
        cg = co.groupby(['mapping'] + keys).agg(
            fa_co_served=('on_time', 'median'), fa_co_lat=('latency_mean_s', 'median'),
            op_co_served=('co_on_time', 'median'), op_co_lat=('co_latency_mean_s', 'median'),
            p_co=('p_in_w', 'median'), n=('ev_mean', 'median')).reset_index()
        cg = cg.join(a_fa, on=keys).join(op, on=['mapping'] + keys)
        cg.to_csv(OUT / 'concurrency.csv', index=False)
        L += ['', '## Concurrency: FA-Harris (paced) + APP-OP (paced), batches served on time out of 60 (median of 3)', '',
              '| APP-OP mapping | scene | speed | kHz | N | FA alone | FA with APP-OP | APP-OP alone | APP-OP with FA | '
              'APP-OP latency alone / with FA ms | P alone (FA) / both W |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for r in cg.itertuples():
            L.append('| %s | %s | %d | %d | %.0f | %.0f | %.0f | %s | %.0f | %s / %.0f | %.2f / %.2f |' % (
                r.mapping, r.complexity, r.speed, r.set_khz, r.n, r.fa_alone_served, r.fa_co_served,
                '%.0f' % r.op_alone_served if r.op_alone_served == r.op_alone_served else '-', r.op_co_served,
                '%.0f' % (1e3 * r.op_alone_lat) if r.op_alone_lat == r.op_alone_lat else '-', 1e3 * r.op_co_lat,
                r.p_alone, r.p_co))
    (OUT / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
