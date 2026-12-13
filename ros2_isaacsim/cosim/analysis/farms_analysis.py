#!/usr/bin/env python3
"""Exploratory screening of FARMS event-based optical flow on the Orin NX (CPU only).

Data: logs/orin_profiling/raw/farms/ (orin/run_farms_campaign.sh): FARMS alone, capacity + paced
25 Hz, medium seed-7 recording, speed plateaus 0..4 m/s (20 batches each), 0.4992 / 1.1136 /
1.984 GHz, 3 repeats; FARMS paced together with FA-Harris paced (APP-CD) at 1.1136 / 1.984 GHz.

The QoS level of the new application is not fixed yet (separate constraint from FA-Harris); the
feasible region is therefore tabulated for several reference rates. 25 Hz is the rate of the
original APP-OP; the others are shown only to locate where a feasible region would appear.

    python cosim/analysis/farms_analysis.py -> logs/orin_profiling/farms/{points.csv, summary.md}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DARO = ROOT.parent
RAW = DARO / 'logs' / 'orin_profiling' / 'raw'
OUT = DARO / 'logs' / 'orin_profiling' / 'farms'
Q_REFS = (25.0, 10.0, 5.0)
SEG = 60   # plateau length in the recording (batches); first // SEG = speed plateau


def _load(pattern):
    fr = []
    for f in sorted((RAW / 'farms').glob(pattern)):
        d = pd.read_csv(f)
        d['file'] = f.stem
        d = d.drop_duplicates(['first', 'set_khz', 'repeat', 'mode'], keep='last')
        d['speed'] = (d['first'] // SEG).astype(int)
        fr.append(d)
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cap, pa, co = (_load('farms_medium_s7_%s.csv' % m) for m in ('capacity', 'paced', 'co_fa'))
    keys = ['speed', 'set_khz']
    c = cap.groupby(keys).agg(n=('ev_mean', 'median'), q_min=('throughput_bps', 'min'),
                              q_med=('throughput_bps', 'median'), q_max=('throughput_bps', 'max'),
                              us_ev=('us_per_event', 'median'), local=('flow_local', 'median'),
                              events=('events', 'median'), mean_len=('mean_len', 'median'),
                              util=('cpu_util_sys', 'median'), p_cap=('p_in_w', 'median'))
    p = pa.groupby(keys).agg(p_in=('p_in_w', 'median'), lat=('latency_mean_s', 'median'),
                             served=('on_time', 'min'), util_p=('cpu_util_sys', 'median'),
                             t_max=('t_cpu_max_c', 'max'), cool=('cool_state_max', 'max'))
    pt = c.join(p, how='left').reset_index()
    pt['valid_frac'] = pt['local'] / pt['events']
    pt['rep_spread'] = (pt['q_max'] - pt['q_min']) / pt['q_med']
    pt.to_csv(OUT / 'points.csv', index=False)
    L = ['# FARMS event-based optical flow: exploratory screening (Orin NX CPU, auto-generated)', '',
         'medium seed-7 recording; capacity: median / min of 3 repeats; paced: 25 Hz release.', '',
         '| speed m/s | N/batch | kHz | q median | q min | rep. spread | us/event | valid flow frac | '
         'mean |v| px/s | P_in cap. W | P_in paced W | CPU util (sys) | paced latency s |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in pt.itertuples():
        L.append('| %d | %.0f | %d | %.2f | %.2f | %.1f%% | %.2f | %.3f | %.0f | %.2f | %.2f | %.3f | %.2f |' % (
            r.speed, r.n, r.set_khz, r.q_med, r.q_min, 100 * r.rep_spread, r.us_ev, r.valid_frac,
            r.mean_len, r.p_cap, r.p_in, r.util, r.lat))
    L += ['', '## Minimum feasible frequency (every repeat >= q_ref) per speed plateau', '',
          '| q_ref Hz | ' + ' | '.join('%d m/s' % v for v in sorted(pt.speed.unique())) + ' |',
          '|---|' + '---|' * pt.speed.nunique()]
    for q in Q_REFS:
        cells = []
        for v in sorted(pt.speed.unique()):
            ok = pt[(pt.speed == v) & (pt.q_min >= q)].sort_values('set_khz')
            cells.append('%.2f GHz' % (ok.set_khz.iloc[0] / 1e6) if len(ok) else 'none')
        L.append('| %g | %s |' % (q, ' | '.join(cells)))
    L += ['', '## Fit 1/q = a + b N per frequency (moving plateaus)', '',
          '| kHz | a ms | b us/event | R^2 | ' + ' | '.join('N at q=%g' % q for q in Q_REFS) + ' |',
          '|---|---|---|---|' + '---|' * len(Q_REFS)]
    for k, g in pt[pt.speed > 0].groupby('set_khz'):
        y = 1.0 / g.q_med.values
        A = np.c_[np.ones(len(g)), g.n.values]
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - np.sum((A @ coef - y) ** 2) / np.sum((y - y.mean()) ** 2)
        ns = ['%.0f' % ((1 / q - coef[0]) / coef[1]) for q in Q_REFS]
        L.append('| %d | %.2f | %.3f | %.3f | %s |' % (k, 1e3 * coef[0], 1e6 * coef[1], r2, ' | '.join(ns)))
    L += ['', 'Power over paced points %.2f-%.2f W; CPU temperature max %.1f C; cooling state max %d.' % (
        pt.p_in.min(), pt.p_in.max(), pt.t_max.max(), pt.cool.max())]
    if not co.empty:
        fa = _load_fa()
        cg = co.groupby(keys).agg(n=('ev_mean', 'median'), fl_co_served=('on_time', 'median'),
                                  fl_co_lat=('latency_mean_s', 'median'), fl_co_us=('us_per_event', 'median'),
                                  fa_co_served=('co_on_time', 'median'), fa_co_lat=('co_latency_mean_s', 'median'),
                                  fa_co_us=('co_us_per_event', 'median'), p_co=('p_in_w', 'median'),
                                  util_co=('cpu_util_sys', 'median')).reset_index()
        cg = cg.join(pt.set_index(keys)[['served', 'lat', 'us_ev', 'p_in']], on=keys)
        if fa is not None:
            cg = cg.join(fa, on=keys)
        cg.to_csv(OUT / 'concurrency.csv', index=False)
        L += ['', '## Concurrency: FARMS (paced) + FA-Harris (paced) on the same batches, batches on time out of 20', '',
              '| speed | kHz | N | FARMS alone / with FA | FARMS us/ev alone / with FA | FA alone / with FARMS '
              '(alone: first 20 of 60) | FA us/ev alone / with FARMS | P FARMS alone / both W | util both |',
              '|---|---|---|---|---|---|---|---|---|']
        for r in cg.itertuples():
            fa_a = getattr(r, 'fa_served20', np.nan)
            fa_u = getattr(r, 'fa_us', np.nan)
            L.append('| %d | %d | %.0f | %.0f / %.0f | %.2f / %.2f | %s / %.0f | %s / %.2f | %.2f / %.2f | %.3f |' % (
                r.speed, r.set_khz, r.n, r.served, r.fl_co_served, r.us_ev, r.fl_co_us,
                '%.0f' % fa_a if fa_a == fa_a else '-', r.fa_co_served,
                '%.2f' % fa_u if fa_u == fa_u else '-', r.fa_co_us, r.p_in, r.p_co, r.util_co))
    (OUT / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


def _load_fa():
    """FA-Harris alone (paced, medium s7) from the FA campaign, for the concurrency comparison.
    That campaign ran 60 batches per plateau; on-time counts are rescaled to 20 only when FA kept
    up (served == 60); otherwise the per-event cost is the comparable quantity."""
    f = RAW / 'fa' / 'fa_medium_s7_paced.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f).drop_duplicates(['first', 'set_khz', 'repeat', 'mode'], keep='last')
    d['speed'] = (d['first'] // SEG).astype(int)
    g = d.groupby(['speed', 'set_khz']).agg(fa_served60=('on_time', 'median'), fa_us=('us_per_event', 'median'))
    g['fa_served20'] = np.where(g.fa_served60 >= 60, 20, np.nan)
    return g[['fa_served20', 'fa_us']]


if __name__ == '__main__':
    main()
