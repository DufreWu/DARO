#!/usr/bin/env python3
"""EVIS event statistics re-batched at the TRO driver rate, against the TRO published figures.

    <python with h5py> cosim/analysis/evis_vs_tro_events.py [ladder]
        -> logs/orin_profiling/tro/evis_vs_tro_events[_ladder].{csv,md}

Default: the co-simulation recordings (integer speed plateaus, seeds 7..9). 'ladder': the TRO speed
ladder recordings logs/cosim/tro_ladder/<complexity>_s7 (0.25..5.0 m/s in 0.25 m/s steps, 8 s each,
same EVIS settings; cosim/configs/tro_ladder.yaml).

Input: the co-simulation recordings logs/cosim/orin_recordings/<complexity>_s<seed>/events.h5
(all events of the run) and batches.csv (robot speed per 40 ms recorder batch). Events are
re-batched by timestamp into windows of 1/R = 33.3 ms (R = 30 batches/s, TRO Sec. II-A); no
event is removed. A window is assigned to a speed level when the recorder speed is within
+-0.05 m/s of the level over the whole window.

Per complexity x speed level (pooled over seeds 7..9):
  events per batch (mean, SD, CV), events/s, ON fraction,
  spatial: fraction of the 346x260 pixels with >=1 event per batch, share of events in the
           busiest 10 % of the active pixels,
  temporal: CV of the 1 ms event counts inside a batch (burstiness).

Reference (digitised, not raw data): TRO Fig. 4 (envs.robot_env.EVENT_N, events per batch at
R = 30 with the DAVIS-346, 0.5..5 m/s) and Fig. 10 (histogram mean/SD per complexity over a
500 m track). The TRO raw recordings are not available, so the spatial and temporal statistics
have no TRO counterpart. EVIS was matched to the Fig. 4 magnitudes through one global contrast
threshold; that is a reference match, not a camera calibration.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
from envs.robot_env import EVENT_N, EVENT_V  # noqa: E402

REC = ROOT.parent / 'logs' / 'cosim' / 'orin_recordings'
OUT = ROOT.parent / 'logs' / 'orin_profiling' / 'tro'
R = 30.0
W, H = 346, 260
LEVELS = np.round(np.arange(0.0, 5.01, 0.25), 2)
TOL = 0.05
TRO_FIG10 = {'low': (12.23e3, 2.31e3), 'medium': (16.64e3, 4.07e3), 'high': (30.10e3, 7.50e3)}
CIDX = {'low': 0, 'medium': 1, 'high': 2}


def run_stats(d: Path) -> pd.DataFrame:
    b = pd.read_csv(d / 'batches.csv')
    with h5py.File(d / 'events.h5', 'r') as f:
        g = f['front_camera']
        t = g['t'][:]
        x = g['x'][:].astype(np.int32)
        y = g['y'][:].astype(np.int32)
        p = g['p'][:]
    t0, t1 = b.t_start.min(), b.t_end.max()
    edges = np.arange(t0, t1 - 1 / R + 1e-9, 1 / R)
    rows = []
    bt0, bt1, bv = b.t_start.to_numpy(), b.t_end.to_numpy(), b.speed_mps.to_numpy()
    lo = np.searchsorted(t, edges, 'left')
    hi = np.searchsorted(t, edges + 1 / R, 'left')
    for k, w0 in enumerate(edges):
        w1 = w0 + 1 / R
        cov = (bt1 > w0) & (bt0 < w1)
        if not cov.any():
            continue
        vs = bv[cov]
        lev = LEVELS[np.argmin(np.abs(LEVELS - vs.mean()))]
        if np.abs(vs - lev).max() > TOL:
            continue
        s = slice(lo[k], hi[k])
        n = hi[k] - lo[k]
        if n == 0:
            rows.append(dict(level=lev, n=0, on=np.nan, act=0.0, top10=np.nan, cv1ms=np.nan))
            continue
        pix = y[s] * W + x[s]
        cnt = np.bincount(pix, minlength=W * H)
        a = np.sort(cnt[cnt > 0])[::-1]
        top = a[:max(1, int(np.ceil(0.1 * a.size)))].sum() / n
        ms = np.bincount(((t[s] - w0) * 1e3).astype(np.int64).clip(0, 32), minlength=33)[:33]
        rows.append(dict(level=lev, n=n, on=float((p[s] > 0).mean()), act=a.size / (W * H),
                         top10=top, cv1ms=ms.std() / max(ms.mean(), 1e-9)))
    df = pd.DataFrame(rows)
    df['run'] = d.name
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ladder = 'ladder' in sys.argv[1:]
    src, seeds, sfx = (REC.parent / 'tro_ladder', (7,), '_ladder') if ladder else (REC, (7, 8, 9), '')
    frames = []
    for c in ('low', 'medium', 'high'):
        for s in seeds:
            d = src / f'{c}_s{s}'
            if (d / 'events.h5').exists():
                df = run_stats(d)
                df['complexity'] = c
                frames.append(df)
                print(d.name, len(df), file=sys.stderr)
    allw = pd.concat(frames, ignore_index=True)
    g = allw.groupby(['complexity', 'level'])
    tab = g.agg(windows=('n', 'size'), ev_mean=('n', 'mean'), ev_sd=('n', 'std'), on_frac=('on', 'mean'),
                active_px=('act', 'mean'), top10_share=('top10', 'mean'), cv_1ms=('cv1ms', 'mean')).reset_index()
    tab['ev_cv'] = tab.ev_sd / tab.ev_mean
    tab['ev_per_s'] = tab.ev_mean * R
    tab['tro_fig4'] = [float(np.interp(v, EVENT_V, EVENT_N[CIDX[c]])) if EVENT_V[0] <= v <= EVENT_V[-1]
                       else np.nan for c, v in zip(tab.complexity, tab.level)]
    tab['ratio_evis_tro'] = tab.ev_mean / tab.tro_fig4
    tab.to_csv(OUT / f'evis_vs_tro_events{sfx}.csv', index=False)

    L = ['# EVIS events at R = 30 batches/s vs TRO Fig. 4 / Fig. 10', '',
         'Generated by cosim/analysis/evis_vs_tro_events.py. Re-batched by timestamp (33.3 ms),',
         'no event removed; plateau windows (|v - level| <= 0.05 m/s); ' + ('TRO speed ladder, seed 7.' if ladder else 'seeds 7..9 pooled.'),
         'TRO values are digitised from the published figures (no raw data available).', '']
    for c in ('low', 'medium', 'high'):
        t = tab[(tab.complexity == c) & (np.isin(tab.level, EVENT_V if ladder else [0, 0.5, 1, 2, 3, 4, 5]))]
        L += [f'## {c}', '', '| v (m/s) | windows | EVIS ev/batch | SD | CV | TRO Fig.4 | EVIS/TRO | active px | top-10% share | 1 ms CV | ON frac |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for _, r in t.iterrows():
            L.append(f'| {r.level:.2f} | {r.windows} | {r.ev_mean:,.0f} | {r.ev_sd:,.0f} | {r.ev_cv:.2f} | '
                     + ('-' if np.isnan(r.tro_fig4) else f'{r.tro_fig4:,.0f}') + ' | '
                     + ('-' if np.isnan(r.ratio_evis_tro) else f'{r.ratio_evis_tro:.2f}')
                     + f' | {100 * r.active_px:.1f} % | {100 * r.top10_share:.0f} % | {r.cv_1ms:.2f} | {r.on_frac:.2f} |')
        m = allw[(allw.complexity == c) & (allw.level >= 0.5)]
        L += ['', f'Moving windows (v >= 0.5 m/s, all plateaus): mean {m.n.mean():,.0f}, SD {m.n.std():,.0f} '
              f'events/batch; TRO Fig. 10 (500 m track): mean {TRO_FIG10[c][0]:,.0f}, SD {TRO_FIG10[c][1]:,.0f}. '
              'The EVIS mission has a different speed profile than the TRO track, so only the order of '
              'magnitude of the pooled values is comparable.', '']
    (OUT / f'evis_vs_tro_events{sfx}.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
