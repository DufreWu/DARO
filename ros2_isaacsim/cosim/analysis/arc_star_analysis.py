#!/usr/bin/env python3
"""Arc* event-corner detector on the Orin NX (CPU only): screening analysis.

Data (logs/orin_profiling/raw/arc/, orin/run_arc_campaign.sh and the two direct runs below):
  arc_medium_s7_capacity.csv       0.4992 / 1.1136 / 1.984 GHz, capacity, 3 repeats
  arc_medium_s7_capacity_lowf.csv  0.1152 / 0.2688 / 0.4224 GHz, capacity, 3 repeats (supplement:
                                   below the controller's lowest DVFS level 0.4992 GHz)
  arc_medium_s7_paced.csv          all six frequencies, paced 25 Hz release, 3 repeats
medium seed-7 recording, six speed plateaus 0..5 m/s, 60 batches (40 ms of events) each.

Quantities kept apart (QoS: every 40 ms batch fully processed, 25 batches/s, no backlog):
  event arrival rate     = N * 25 events/s (recording)
  processing capacity    = 1 / (us per event) events/s (capacity mode)
  batch completion rate  = batches/s (capacity: back-to-back; paced: release-limited)
  output update rate     = corner events/s delivered (paced)
  backlog / latency      = release-to-completion latency, its growth over the 60 batches
Feasible (reliable) = capacity q >= 25 in every repeat AND paced: all 60 batches on time in every
repeat AND paced latency slope <= 1 ms/batch (no growing queue).

    python cosim/analysis/arc_star_analysis.py -> logs/orin_profiling/arc_star/{points.csv, summary.md}
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DARO = ROOT.parent
RAW = DARO / 'logs' / 'orin_profiling' / 'raw'
OUT = DARO / 'logs' / 'orin_profiling' / 'arc_star'
Q_REF = 25.0
SEG = 60
CONTROLLER_MIN_KHZ = 499200      # lowest DVFS level of the controllers (envs/robot_env.py CPU_CLOCK_KHZ)


def _read(name):
    d = pd.read_csv(RAW / 'arc' / name).drop_duplicates(['first', 'set_khz', 'repeat', 'mode'], keep='last')
    d['speed'] = (d['first'] // SEG).astype(int)
    return d


def _slope_ms(batch_csv_dir, fname):
    """Latency growth (ms per batch) over a paced run, from its per-batch CSV."""
    f = batch_csv_dir / fname
    if not f.exists():
        return np.nan
    b = pd.read_csv(f)
    lat = b['end'] - b['t_release']
    return 1e3 * np.polyfit(np.arange(len(lat)), lat.values, 1)[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cap = pd.concat([_read('arc_medium_s7_capacity.csv'), _read('arc_medium_s7_capacity_lowf.csv')])
    pa = _read('arc_medium_s7_paced.csv')
    bdir = RAW / 'arc' / 'batches' / 'arc_medium_s7_paced'
    pa['lat_slope_ms'] = [_slope_ms(bdir, f) for f in pa['batch_csv']]
    keys = ['speed', 'set_khz']
    c = cap.groupby(keys).agg(n=('ev_mean', 'median'), q_min=('throughput_bps', 'min'),
                              q_med=('throughput_bps', 'median'), us_ev=('us_per_event', 'median'),
                              corners=('corners', 'median'), events=('events', 'median'),
                              f_lo=('f_min_khz', 'min'), f_hi=('f_max_khz', 'max'),
                              util_cap=('cpu_util_sys', 'median'), p_cap=('p_in_w', 'median'))
    p = pa.groupby(keys).agg(served_min=('on_time', 'min'), q_paced=('throughput_bps', 'median'),
                             lat_mean=('latency_mean_s', 'median'), lat_max=('latency_max_s', 'max'),
                             slope=('lat_slope_ms', 'max'), p_paced=('p_in_w', 'median'),
                             p_paced_std=('p_in_w', 'std'), util_paced=('cpu_util_sys', 'median'),
                             proc_util=('cpu_util_proc', 'median'), pf_lo=('f_min_khz', 'min'),
                             pf_hi=('f_max_khz', 'max'), t_max=('t_cpu_max_c', 'max'),
                             cool=('cool_state_max', 'max'), pc=('corners', 'median'), pn=('n', 'median'))
    pt = c.join(p, how='left').reset_index()
    pt['arrival_ev_s'] = pt['n'] * Q_REF
    pt['capacity_ev_s'] = 1e6 / pt['us_ev']
    pt['corner_frac'] = pt['corners'] / pt['events']
    pt['out_rate_corners_s'] = pt['corners'] / (pt['events'] / pt['n']) * Q_REF   # corners per batch * 25
    pt['feasible'] = (pt.q_min >= Q_REF) & (pt.served_min >= 60) & (pt.slope <= 1.0)
    pt['in_controller_grid'] = pt.set_khz >= CONTROLLER_MIN_KHZ
    pt.to_csv(OUT / 'points.csv', index=False)

    L = ['# Arc* on the Orin NX (CPU only): screening (auto-generated)', '',
         'medium seed-7, 60 batches of 40 ms per speed plateau, 3 repeats. Frequencies below 0.4992 GHz are '
         'NOT controller DVFS levels (supplementary measurement).', '',
         '| v m/s | N/batch | f GHz (set / measured) | arrival kev/s | capacity kev/s | us/event | q cap. min | '
         'paced on-time min /60 | paced latency mean / max ms | latency slope ms/batch | P paced W | '
         'CPU util sys / proc | corners/batch | corner frac | feasible |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in pt.sort_values(['speed', 'set_khz']).itertuples():
        L.append('| %d | %.0f | %.3f / %.3f-%.3f | %.0f | %.0f | %.3f | %.1f | %.0f | %.1f / %.1f | %.2f | %.2f | '
                 '%.3f / %.3f | %.0f | %.3f | %s |' % (
                     r.speed, r.n, r.set_khz / 1e6, r.pf_lo / 1e6, r.pf_hi / 1e6, r.arrival_ev_s / 1e3,
                     r.capacity_ev_s / 1e3, r.us_ev, r.q_min, r.served_min, 1e3 * r.lat_mean, 1e3 * r.lat_max,
                     r.slope, r.p_paced, r.util_paced, r.proc_util, r.corners / (r.events / r.n), r.corner_frac,
                     'yes' if r.feasible else 'no'))
    L += ['', '## Minimum reliable frequency per speed', '',
          '| v m/s | N/batch | f_min, all measured levels | f_min, controller levels (>= 0.4992 GHz) | '
          'P paced at f_min (all) W | P paced at 0.4992 GHz W | margin at f_min |', '|---|---|---|---|---|---|---|']
    for v, g in pt.groupby('speed'):
        ok = g[g.feasible].sort_values('set_khz')
        okc = ok[ok.in_controller_grid]
        f0 = ok.iloc[0] if len(ok) else None
        p05 = g[g.set_khz == CONTROLLER_MIN_KHZ]
        L.append('| %d | %.0f | %s | %s | %s | %s | %s |' % (
            v, g.n.iloc[0], '%.3f GHz' % (f0.set_khz / 1e6) if f0 is not None else 'none',
            '%.3f GHz' % (okc.set_khz.iloc[0] / 1e6) if len(okc) else 'none',
            '%.2f' % f0.p_paced if f0 is not None else '-',
            '%.2f' % p05.p_paced.iloc[0] if len(p05) else '-',
            '%+.0f%%' % (100 * (f0.q_min / Q_REF - 1)) if f0 is not None else '-'))
    L += ['', 'Paced power vs frequency (median over speeds 1-5 m/s, feasible points only):', '']
    m = pt[(pt.speed > 0) & pt.feasible].groupby('set_khz').p_paced.median()
    L += ['| f GHz | ' + ' | '.join('%.3f' % (k / 1e6) for k in m.index) + ' |',
          '|---|' + '---|' * len(m), '| P W | ' + ' | '.join('%.2f' % v for v in m.values) + ' |']
    L += ['', 'Temperature max %.1f C, cooling state max %d.' % (pt.t_max.max(), pt.cool.max())]
    (OUT / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
