#!/usr/bin/env python3
"""TRO motivation (Fig. 3-6) re-examined: TX2 reference figures and Orin NX CPU-only re-measurement.

    python3 cosim/analysis/tro_motivation_analysis.py
        -> logs/orin_profiling/tro/{hpf_points.csv, nontro_tro_qos.csv, summary.md}

Part 1  Mechanical model (envs.robot_env.motor_power_cold) vs TRO Fig. 3 and Table I.
Part 2  TX2 reference: DARO's TX2 backend (digitised TRO figures) at the TRO motivation QoS 28.
Part 3  Orin NX, TRO APP-1 = image reconstruction [23] (upstream code, high-pass filter), TRO
        application model: events re-batched by timestamp at R = 30 batches/s, size-1 drop-oldest
        input slot, race-to-idle (orin/tro_hpf, orin/run_tro_campaign.sh). Raw data:
        logs/orin_profiling/raw/tro/hpf_<rec>_{capacity,paced}.csv.
          throughput = processed batches / s (paced, saturates at R)
          PLPT       = Q3 of the per-batch processing times in each 1 s window (median window)
          feasible   = paced throughput >= QoS 28 in every repeat (TRO motivation)
          E/m        = (P_mech(v) + P_board,paced) / v
        PLPT_ref = kappa / QoS_ref = 0.9 / 28 s is reported for reference; the strict 40 ms
        deadline (fraction of batches with latency <= 1/R) only as a supplementary metric.
Part 4  Non-TRO applications measured earlier with 40 ms batches (FA-Harris, Arc*, APP-OP),
        re-expressed approximately in TRO terms: T33 = 0.833 T40 for the event-driven detectors,
        T33 = T40 for APP-OP (per-frame cost), throughput ~ min(R, 1/T33). Approximation only.
Part 5  DARO's TX2 computing model (the setting chosen by the author, 2026-12-13) at QoS 25 on the
        TRO grid (20 speeds x 11 TX2 levels): feasible region and the same coupling decomposition,
        for the 'util' (default) and 'measured' compute-power models.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
from envs.robot_env import (motor_power_cold, throughput_freq_required, compute_throughput,  # noqa: E402
                            non_motor_power, RobotParams, CPU_FREQ_GHZ)

LOG = ROOT.parent / 'logs' / 'orin_profiling'
RAW = LOG / 'raw' / 'tro'
OUT = LOG / 'tro'
R, QOS, KAPPA = 30.0, 28.0, 0.9
PLPT_REF = KAPPA / QOS
FIG3 = {0.5: 3.49, 1.0: 2.41, 1.5: 2.16, 2.0: 2.16, 2.5: 2.29, 3.0: 2.51, 3.5: 2.81, 4.0: 3.17, 4.5: 3.60, 5.0: 4.10}
FIG5 = {'low': [18.30, 10.05, 7.26, 5.98, 5.43, 5.13, 5.11, 5.25, 5.61, 5.90],
        'moderate': [18.79, 10.06, 7.40, 6.20, 5.52, 5.28, 5.39, 5.67, 5.99, 6.40],
        'high': [22.58, 11.98, 8.54, 6.95, 6.32, 6.10, 5.89, 5.88, 6.20, 6.41]}
V10 = np.arange(0.5, 5.01, 0.5)
TX2_F = np.array([0.499, 0.652, 0.806, 0.960, 1.113, 1.267, 1.420, 1.574, 1.728, 1.881, 2.035])


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        out.append('| ' + ' | '.join(f'{v:.4g}' if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |')
    return '\n'.join(out)


def part1() -> list[str]:
    v = V10
    em = np.array([motor_power_cold(x) / x for x in v])
    # Table I Newton model: m g Cr v + Cv v^2 + 0.5 rho Cd Af v^3
    newton = 3.7 * 9.81 * 0.031 * v + 0.023 * v ** 2 + 0.5 * 1.2 * 0.68 * 0.1 * v ** 3
    vv = np.linspace(0.2, 6, 2000)
    vc = vv[np.argmin([motor_power_cold(x) / x for x in vv])]
    t = pd.DataFrame({'v': v, 'Fig.3 J/m': [FIG3[x] for x in v], 'model J/m': em.round(3),
                      'TableI-Newton J/m': (newton / v).round(3)})
    return ['## 1. Mechanical model vs TRO Fig. 3 / Table I', '', md(t), '',
            f'Model optimum (continuous) {vc:.2f} m/s; on the 0.5 m/s grid {v[np.argmin(em)]:.1f} m/s '
            '(TRO: 2 m/s). Max |model - Fig.3| = %.3f J/m.' % np.max(np.abs(em - [FIG3[x] for x in v])),
            'The Table I Newton expression (no constant term) gives E/m increasing monotonically from v -> 0 '
            'and cannot produce the U-shape of Fig. 3; the DARO model is a fit to the Fig. 3 bars '
            '(constant term = electronics/ESC losses), not to Table I.', '']


def part2() -> list[str]:
    L = ['## 2. TX2 reference (digitised TRO figures, DARO TX2 backend) at QoS 28', '']
    rows = []
    for c, name in ((1.0, 'low'), (2.0, 'moderate'), (3.0, 'high')):
        fmin = []
        for v in V10:
            f = throughput_freq_required(v, QOS, c)
            fq = TX2_F[TX2_F >= f - 1e-9]
            fmin.append(fq[0] if (f == f and fq.size) else np.nan)
        tot = np.array(FIG5[name])
        rows.append(dict(complexity=name, **{f'{v:.1f}': (f'{x:.2f}' if x == x else 'inf') for v, x in zip(V10, fmin)},
                         fig5_opt_v=V10[np.argmin(tot)]))
    # Coupling decomposition with TRO's own data: a coupling-unaware but computing-aware choice assumes
    # the computing power at the mechanical optimum (2 m/s, from Fig. 5 - Fig. 3) is speed-independent,
    # picks the speed minimising (P_mech + P_c) / v, and pays the true Fig. 5 energy there (frequency
    # set by the QoS feedback). The joint optimum is the Fig. 5 minimum.
    dec = []
    for name in ('low', 'moderate', 'high'):
        tot = np.array(FIG5[name])
        pc2 = 2.0 * (tot[3] - FIG3[2.0])
        vcu = V10[np.argmin([(motor_power_cold(v) + pc2) / v for v in V10])]
        e_mech = tot[3]
        e_cu = tot[V10 == vcu][0]
        dec.append(dict(complexity=name, P_c_at_2mps_W=round(pc2, 2), v_coupling_unaware=vcu, E_cu=e_cu,
                        v_joint=V10[np.argmin(tot)], E_joint=tot.min(), E_at_2mps=e_mech,
                        saving_vs_2mps_pct=round(100 * (1 - tot.min() / e_mech), 1),
                        saving_vs_unaware_pct=round(100 * (1 - tot.min() / e_cu), 1)))
    L += [md(pd.DataFrame(rows)), '', 'Coupling decomposition on TRO Fig. 5 (J/m):', '', md(pd.DataFrame(dec)), '',
          'saving_vs_2mps: joint optimum vs the mechanical optimum (what TRO reports as the motivation gain); '
          'saving_vs_unaware: joint optimum vs a computing-aware speed choice that ignores the speed-frequency '
          'coupling (constant computing power) -- the part attributable to the coupling.', '',
          'Columns 0.5..5.0: minimum TX2 DVFS level (GHz) with modelled throughput >= 28 (DARO fit to the '
          'digitised Fig. 6 data; low/moderate scaled by complexity). fig5_opt_v: speed of the minimum of '
          'the digitised total energy per metre (Fig. 5). TRO reports the energy optimum P* = (4 m/s, 1.8 GHz) '
          'for high complexity vs the mechanical-only optimum 2 m/s, and at 0.5 GHz a throughput of ~24.5 batch/s '
          'at 1 m/s vs ~15.7 at 5 m/s (Fig. 6): the frequency needed for QoS rises with speed.', '']
    return L


def part3(grid: bool = False) -> tuple[list[str], pd.DataFrame]:
    """grid=False: integer-speed screening (6 frequencies, capacity + paced, raw/tro);
    grid=True: TRO grid (20 speeds x 11 frequencies, paced, cluster-0 pinned, raw/tro_grid)."""
    if grid:
        L = ['## 3b. Orin NX, APP-1 [23] on the TRO grid (0.25..5.0 m/s x 11 levels 0.5..2.0 GHz, cluster 0)', '']
        srcs = [(f'tro_{c}_s7', None, LOG / 'raw' / 'tro_grid' / f'hpf_tro_{c}_s7.csv') for c in ('low', 'medium', 'high')]
    else:
        L = ['## 3. Orin NX CPU-only, TRO APP-1 image reconstruction [23], TRO application model (screening)', '']
        srcs = [(r, RAW / f'hpf_{r}_capacity.csv', RAW / f'hpf_{r}_paced.csv') for r in ('low_s7', 'medium_s7', 'high_s7')]
    pts = []
    for rec, fc, fp in srcs:
        if not fp.exists() or (fc is not None and not fc.exists()):
            L.append(f'{rec}: raw data missing')
            continue
        pac = pd.read_csv(fp)
        cap = pd.read_csv(fc) if fc is not None else pac.iloc[0:0]
        for d in (cap, pac):
            d['v'] = (d.speed_mean * 4).round() / 4 if grid else d.speed_mean.round(0)
        for (v, k), g in pac.groupby(['v', 'set_khz']):
            gc = cap[(cap.v == v) & (cap.set_khz == k)]
            p_mech = motor_power_cold(v) if v > 0 else 0.0
            pts.append(dict(
                rec=rec, v=v, set_khz=k, ev_batch=g.events.mean() / g.n.mean(),
                q_cap=gc.throughput_bps.min() if len(gc) else np.nan,
                us_ev=gc.us_per_event.median() if len(gc) else g.us_per_event.median(),
                p_cap=gc.p_in_w.mean() if len(gc) else np.nan,
                thr=g.throughput_bps.min(), skip_frac=(g.skipped / g.n).max(),
                plpt_ms=1e3 * g.plpt_q3_win_med_s.max(), plpt_wmax_ms=1e3 * g.plpt_q3_win_max_s.max(),
                plpt85_ms=1e3 * g.plpt_q85_win_med_s.max(), on_time_40=(g.on_time / g.n).min(),
                p_in=g.p_in_w.mean(), p_sd=g.p_in_w.std(), util=g.cpu_util_sys.mean(),
                f_lo=g.f_min_khz.min(), f_hi=g.f_max_khz.max(), t_max=g.t_cpu_max_c.max(),
                cool=g.cool_state_max.max(), feasible=bool((g.throughput_bps >= QOS).all()),
                e_per_m=(p_mech + g.p_in_w.mean()) / v if v > 0 else np.nan))
    if not pts:
        return L, pd.DataFrame()
    P = pd.DataFrame(pts)
    OUT.mkdir(parents=True, exist_ok=True)
    P.to_csv(OUT / ('hpf_grid_points.csv' if grid else 'hpf_points.csv'), index=False)
    for rec, g in P.groupby('rec', sort=False):
        g = g.sort_values(['v', 'set_khz'])
        L += [f'### {rec}', '', 'Paced throughput (batch/s) | PLPT Q3 (ms) | board power (W):', '']
        tab = []
        for v, gv in g.groupby('v'):
            row = {'v': f'{v:g}', 'ev/batch': f'{gv.ev_batch.iloc[0]:,.0f}'}
            for _, r in gv.iterrows():
                row[f'{r.set_khz / 1e6:.2f}GHz'] = f'{r.thr:.1f} / {r.plpt_ms:.1f} / {r.p_in:.2f}' + ('' if r.feasible else ' x')
            tab.append(row)
        L += [md(pd.DataFrame(tab)), '', '`x` = below QoS 28 in at least one repeat.', '']
        mv = g[g.v > 0]
        fmin = mv[mv.feasible].groupby('v').set_khz.min()
        best = mv[mv.feasible].sort_values('e_per_m').head(1)
        vg = np.array(sorted(mv.v.unique()))
        mech_v = vg[np.argmin([motor_power_cold(x) / x for x in vg])]
        dec = mv[(mv.v == mech_v) & mv.feasible].sort_values('set_khz').head(1)
        swing = mv.groupby('v').apply(lambda d: d.p_in.max() - d.p_in.min())
        L += ['Minimum feasible frequency per speed (kHz): ' + ', '.join(f'{v:g} m/s: {int(k)}' for v, k in fmin.items())
              + ('; infeasible at ' + ', '.join(f'{v:g}' for v in sorted(set(mv.v) - set(fmin.index))) if set(mv.v) - set(fmin.index) else ''),
              f'Max skipped fraction {mv.skip_frac.max():.3f}; PLPT range {mv.plpt_ms.min():.1f}..{mv.plpt_ms.max():.1f} ms '
              f'(PLPT_ref = {1e3 * PLPT_REF:.1f} ms); strict-40 ms on-time min {mv.on_time_40.min():.3f}.',
              f'Board-power swing over frequency at fixed speed: {swing.min():.2f}..{swing.max():.2f} W '
              '(TRO TX2: ~4.2 W between P3 and P4).',
              f'CPU utilisation {mv.util.min():.2f}..{mv.util.max():.2f}; actual frequency within set: '
              f'{bool(((mv.f_lo == mv.set_khz) & (mv.f_hi == mv.set_khz)).all())}; T_max {mv.t_max.max():.1f} C, '
              f'cooling state max {int(mv.cool.max())}.']
        if len(best):
            b = best.iloc[0]
            L.append(f'Energy optimum over feasible points: v = {b.v:g} m/s, f = {int(b.set_khz)} kHz, '
                     f'{b.e_per_m:.3f} J/m.')
        if len(dec):
            d = dec.iloc[0]
            L.append(f'Mechanical optimum {mech_v:g} m/s (on this speed grid) with its minimum feasible frequency {int(d.set_khz)} kHz: '
                     f'{d.e_per_m:.3f} J/m' + (f' (joint saving {100 * (1 - best.iloc[0].e_per_m / d.e_per_m):.1f} %).' if len(best) else '.'))
        # Decomposition: is the joint optimum due to the coupling or only to the computing power level?
        # Coupling-unaware baseline: one frequency for all speeds (the lowest one feasible at every
        # moving speed), speed optimised with that frequency's measured board power.
        allv = set(mv.v)
        fixed = [k for k, d in mv.groupby('set_khz') if set(d[d.feasible].v) == allv]
        if fixed and len(best):
            kf = min(fixed)
            fx = mv[mv.set_khz == kf].sort_values('e_per_m').iloc[0]
            L.append(f'Coupling-unaware baseline (single frequency {int(kf)} kHz feasible at all speeds, speed '
                     f'optimised with its board power): v = {fx.v:g} m/s, {fx.e_per_m:.3f} J/m; the joint '
                     f'optimum saves {100 * (1 - best.iloc[0].e_per_m / fx.e_per_m):.1f} % relative to it '
                     '(the part attributable to the speed-frequency coupling).')
        if len(best) and mech_v in set(fmin.index):
            pc2 = mv[(mv.v == mech_v) & (mv.set_khz == fmin[mech_v])].p_in.iloc[0]
            vg2 = np.array(sorted(fmin.index))
            vcu = vg2[np.argmin([(motor_power_cold(x) + pc2) / x for x in vg2])]
            ecu = mv[(mv.v == vcu) & (mv.set_khz == fmin[vcu])].e_per_m.iloc[0]
            L.append(f'Same decomposition as on TRO Fig. 5: computing-aware, coupling-unaware speed (P_c = {pc2:.2f} W '
                     f'at {mech_v:g} m/s held constant) {vcu:g} m/s with its minimum feasible frequency '
                     f'{int(fmin[vcu])} kHz: {ecu:.3f} J/m; joint optimum saves '
                     f'{100 * (1 - best.iloc[0].e_per_m / ecu):.1f} % relative to it.')
        # Same analysis with the TRO controller's constraint PLPT <= PLPT_ref = kappa / QoS (worst repeat)
        ok = mv[mv.plpt_ms <= 1e3 * PLPT_REF]
        fr = ok.groupby('v').set_khz.min()
        if len(ok) and mech_v in set(fr.index):
            br = ok.sort_values('e_per_m').iloc[0]
            dm = ok[(ok.v == mech_v) & (ok.set_khz == fr[mech_v])].iloc[0]
            vg3 = np.array(sorted(fr.index))
            vcu = vg3[np.argmin([(motor_power_cold(x) + dm.p_in) / x for x in vg3])]
            ecu = ok[(ok.v == vcu) & (ok.set_khz == fr[vcu])].e_per_m.iloc[0]
            L.append(f'With PLPT <= PLPT_ref ({1e3 * PLPT_REF:.1f} ms) as the constraint: minimum frequency per speed '
                     + ', '.join(f'{v:g}: {int(k)}' for v, k in fr.items())
                     + f'; optimum v = {br.v:g} m/s, f = {int(br.set_khz)} kHz, {br.e_per_m:.3f} J/m; mechanical '
                     f'optimum {mech_v:g} m/s at {int(fr[mech_v])} kHz {dm.e_per_m:.3f} J/m (saving '
                     f'{100 * (1 - br.e_per_m / dm.e_per_m):.1f} %); coupling-unaware speed {vcu:g} m/s '
                     f'{ecu:.3f} J/m (coupling share {100 * (1 - br.e_per_m / ecu):.1f} %).')
        # PLPT scaling model of TRO: PLPT ~ f^-gamma * s^beta (v >= 1, capacity per-batch time)
        q = mv[(mv.v >= 1)]
        A = np.c_[np.ones(len(q)), np.log(q.set_khz / 1e6), np.log(q.v)]
        coef, *_ = np.linalg.lstsq(A, np.log(q.plpt_ms), rcond=None)
        L += [f'PLPT fit ln PLPT = a + g ln f + b ln v (v >= 1, paced): g = {coef[1]:.2f} (TRO assumes -1), '
              f'b = {coef[2]:.2f} (TRO beta, speed exponent).', '']
    return L, P


def part4() -> list[str]:
    L = ['## 4. Non-TRO applications (40 ms batches, earlier campaigns) in approximate TRO terms', '',
         'T40 = 1 / capacity throughput (min over repeats); T33 = 0.833 T40 (FA-Harris, Arc*; event-proportional) '
         'or T40 (APP-OP, per-frame); throughput ~ min(30, 1/T33); feasible if >= 28. Approximation, not a TRO '
         'measurement.', '']
    srcs = [('FA-Harris', LOG / 'fa_harris' / 'points.csv', 0.833), ('Arc*', LOG / 'arc_star' / 'points.csv', 0.833),
            ('APP-OP', LOG / 'coupling' / 'points_cpu.csv', 1.0)]
    rows = []
    for name, f, scale in srcs:
        if not f.exists():
            continue
        d = pd.read_csv(f)
        if 'complexity' not in d:
            d['complexity'] = 'medium'
        if 'seed' in d:
            d = d[d.seed == 's7']
        d['thr_tro'] = np.minimum(R, 1.0 / (scale / d.q_min))
        d['feas_tro'] = d.thr_tro >= QOS
        for (c, v), g in d.groupby(['complexity', 'speed']):
            ok = g[g.feas_tro]
            rows.append(dict(app=name, complexity=c, v=v, f_min_khz=int(ok.set_khz.min()) if len(ok) else 'none'))
    T = pd.DataFrame(rows)
    if len(T):
        T.to_csv(OUT / 'nontro_tro_qos.csv', index=False)
        piv = T.pivot_table(index=['app', 'complexity'], columns='v', values='f_min_khz', aggfunc='first')
        piv.columns = [f'{c:g} m/s' for c in piv.columns]
        L += [md(piv.reset_index()), '']
    return L


def part5() -> list[str]:
    q = 25.0
    V = np.round(np.arange(0.25, 5.01, 0.25), 2)
    F = CPU_FREQ_GHZ
    L = ['## 5. DARO TX2 computing model at QoS 25 (author setting), TRO grid', '']
    rows = []
    for model in ('util', 'measured'):
        p = RobotParams()
        p.compute_model, p.qos_ref = model, [q, q]
        for c, name in ((1.0, 'low'), (2.0, 'moderate'), (3.0, 'high')):
            Pc = np.array([[non_motor_power(v, f, c, p) for f in F] for v in V])
            fe = np.array([[compute_throughput(v, f, c) >= q for f in F] for v in V])
            E = (np.array([motor_power_cold(v) for v in V])[:, None] + Pc) / V[:, None]
            Em = np.where(fe, E, np.inf)
            i, j = np.unravel_index(np.argmin(Em), Em.shape)
            ok = [k for k in range(len(V)) if fe[k].any()]
            jmin = {k: int(np.argmax(fe[k])) for k in ok}
            im = int(np.argmin([motor_power_cold(v) / v for v in V]))
            pc2 = Pc[im, jmin[im]]
            icu = ok[int(np.argmin([(motor_power_cold(V[k]) + pc2) / V[k] for k in ok]))]
            swing = max(Pc[k, fe[k]].max() - Pc[k, fe[k]].min() for k in ok)
            rows.append(dict(model=model, complexity=name,
                             f_min_GHz=f'{F[jmin[ok[0]]]:.2f}..{max(F[jmin[k]] for k in ok):.2f}',
                             v_max_feasible=V[max(ok)], joint=f'({V[i]:g}, {F[j]:.2f})', E_joint=round(E[i, j], 3),
                             E_mech_opt=round(E[im, jmin[im]], 3), saving_vs_mech_pct=round(100 * (1 - E[i, j] / E[im, jmin[im]]), 1),
                             v_unaware=V[icu], E_unaware=round(E[icu, jmin[icu]], 3),
                             coupling_share_pct=round(100 * (1 - E[i, j] / E[icu, jmin[icu]]), 1),
                             P_swing_W=round(swing, 2)))
    L += [md(pd.DataFrame(rows)), '',
          'f_min: lowest TX2 level with modelled throughput >= 25 over the speeds; joint: (v, f) of minimum J/m '
          'over feasible points; E_mech_opt: mechanical optimum speed on this grid with its f_min; unaware: '
          'computing-aware speed choice with the computing power at the mechanical optimum held constant, '
          'then f_min; coupling_share: joint vs unaware; P_swing: largest computing-power difference over the '
          'feasible frequencies at one speed.', '']
    return L


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    L = ['# TRO motivation re-examination (generated by cosim/analysis/tro_motivation_analysis.py)', '']
    L += part1() + part2()
    l3, _ = part3()
    l3b, _ = part3(grid=True)
    L += l3 + l3b + part4() + part5()
    (OUT / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
