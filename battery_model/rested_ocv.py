"""Rested OCV of the LiPo cells, corrected 2RC ECM parameter sets and their validation.

Why: envs.robot_env._voc (the controllers' and the default plant's OCV) is a fit of a
LOADED 4S discharge curve of another battery, and the time-domain 2RC (pulse_rc_fit.json)
subtracts I R again, so the IR drop is counted twice; per cell the curve lies 50-370 mV
below the rested voltage of the dataset cells (logs/battery_validation/validation.md).

Data (LiPo dataset, 1 Ah cells; per EIS cycle c):
  1_c_k_pardisch.csv  k-th 360 s 1C discharge pulse. Each pulse starts from rest: before
                      it the cell rested and an EIS spectrum (5 kHz .. 0.2 Hz) was taken,
                      fitted per SOC in LiPO_<cell>_fit/model_fit_cycle_c.csv (R0, R1-CPE,
                      R2-CPE, Hsu-Mansfeld time constants 0.4 ms / 3 ms).
  0_c_1_stddischarge / 0_c_2_stdcharge   full 1C discharge / recharge.

Rested OCV at the start of pulse k (GITT-like points, ~10 % SOC apart):
  OCV_rest = V(t0) + I (R0 + R1 + R2)_EIS,   t0 = first sample, 0.43 s after the step.
  The two EIS arcs are fully developed at t0 (tau << t0); the slow branches of the
  time-domain fit contribute I R_1 (1 - exp(-t0 / tau_1)) < 1 mV. Not compensated: an
  incomplete relaxation before the pulse (rest length is not in the files).
  Filter: within a cycle, points must increase with SOC (5 mV tolerance); the
  violating points (aborted short pulses) are dropped.
OCV curve of a cycle: monotone PCHIP through the points; below the lowest point (SOC
  < ~0.05-0.1) the shape of the pseudo-OCV (mean of 1C charge / discharge) is attached
  at that point (extrapolation, flagged); above the highest point it is held.
Pack table: OCV_pack(SOC, SOH) = 4 x mean over the cells of the SOH-interpolated cycle
  curves (cells only within their measured SOH range; outside every cell's range the
  nearest covered node is held, flagged).
Resistances: R_i, R_1, R_2 re-identified on the 1C pulses with the rested OCV in place of
  the pseudo-OCV (pulse_rc_fit.py procedure, its taus kept fixed: 25 s / 110 s), so the
  OCV and the resistances of one parameter set are consistent (no double IR drop).

Parameter sets (disjoint cells):
  corrected   cells 1, 2  controllers' nominal (the cells of the original R fit)
  plant       cells 3, 4  independent simulation plant
  validation  cell 5      held out from both

    python battery_model/rested_ocv.py
      -> battery_model/params/battery_nominal_corrected.json     (cells 1-2, controllers)
         battery_model/params/battery_plant_independent.json    (cells 3-4, plant only)
         battery_model/params/rested_ocv_points.csv             (all points, flags)
         logs/battery_validation/validation.{json,md}          (cell 5)
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
DARO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(DARO))
import fit_pulse_rc as fpr          # noqa: E402

DATA = HERE / 'LiPo_dataset'
GRID = np.linspace(0.0, 1.0, 201)
SOH_NODES = np.round(np.arange(1.0, 0.649, -0.05), 2)
SETS = {'corrected': (1, 2), 'plant': (3, 4), 'validation': (5,)}
N_SERIES = 4
PACK_AH = 5.0
V_CUT_CELL = 3.0                     # = 12.0 V pack (ECMParams.voltage_min)
MONO_TOL_V = 0.005
PARAMS = HERE / 'params'
PULSE_FIT = PARAMS / 'pulse_rc_fit.json'
OUT_CTRL = PARAMS / 'battery_nominal_corrected.json'
OUT_PLANT = PARAMS / 'battery_plant_independent.json'
OUT_POINTS = PARAMS / 'rested_ocv_points.csv'
OUT_VAL = DARO / 'logs' / 'battery_validation'


# --- data -------------------------------------------------------------------------------
def eis_dir(cell):
    d = DATA / f'LiPO_{cell}'
    return next(p for p in d.iterdir() if p.name.lower() == 'eis_charge_discharge')


def cycles(cell):
    return sorted({int(m.group(1)) for f in eis_dir(cell).glob('1_*_*_pardisch.csv')
                   if (m := re.match(r'1_(\d+)_\d+_pardisch', f.name))})


def cycle_data(cell, c):
    """fit_pulse_rc.cycle_data with a case-insensitive directory (cell 4)."""
    d = eis_dir(cell)
    td, idis, vd = fpr.load(d / f'0_{c}_1_stddischarge.csv')
    q = -fpr.ah(td, idis)[-1]
    soc_d = 1.0 - (-fpr.ah(td, idis)) / q
    tc, ic, vc = fpr.load(d / f'0_{c}_2_stdcharge.csv')
    cc = ic > 0.95 * np.median(ic[ic > 0.5])
    soc_c = (fpr.ah(tc, ic) / q)[cc]
    v_dis = np.interp(GRID, soc_d[::-1], vd[::-1])
    ok = (GRID >= soc_c.min()) & (GRID <= soc_c.max())
    half_gap = 0.5 * (np.interp(GRID, soc_c, vc[cc]) - v_dis)
    gap = np.where(ok, half_gap, np.interp(GRID, GRID[ok], half_gap[ok]))
    cyc = dict(cell=cell, cycle=c, q=q, grid=GRID, pseudo=v_dis + gap, v_dis=v_dis,
               dis=dict(t=td - td[0], i=-idis, v=vd), pulses=[])
    soc0 = 1.0
    for k in range(20):
        f = d / f'1_{c}_{k}_pardisch.csv'
        if not f.exists():
            break
        t, i, v = fpr.load(f)
        t = t - t[0]
        cyc['pulses'].append(dict(k=k, t=t, i=-i, v=v, soc0=soc0))
        soc0 -= (-fpr.ah(t, i)[-1]) / q
    return cyc


def rested_points(cyc):
    fitf = DATA / f'LiPO_{cyc["cell"]}_fit' / f'model_fit_cycle_{cyc["cycle"]}.csv'
    if not fitf.exists():
        return []
    fit = pd.read_csv(fitf)
    pts = []
    for p in cyc['pulses']:
        j = int(np.argmin(np.abs(fit.SOC.values - p['soc0'])))
        if abs(fit.SOC.values[j] - p['soc0']) > 0.015 or p['soc0'] < -0.005:
            continue
        r = fit.iloc[j]
        i0 = float(np.mean(p['i'][:3]))
        r_eis = float(r.RO + r.R1 + r.R2)
        pts.append(dict(cell=cyc['cell'], cycle=cyc['cycle'], k=p['k'], soc=float(p['soc0']),
                        v0=float(p['v'][0]), t0=float(p['t'][0]), i0=i0, r_eis=r_eis,
                        ocv=float(p['v'][0]) + i0 * r_eis, keep=True))
    # monotonicity filter: drop points lying below a lower-SOC point (aborted pulses)
    pts.sort(key=lambda d: d['soc'])
    changed = True
    while changed:
        changed = False
        kept = [d for d in pts if d['keep']]
        for a, b in zip(kept[:-1], kept[1:]):
            if b['ocv'] < a['ocv'] - MONO_TOL_V:
                # drop the point that disagrees with the pseudo-OCV most
                ea = abs(a['ocv'] - np.interp(a['soc'], GRID, cyc['pseudo']))
                eb = abs(b['ocv'] - np.interp(b['soc'], GRID, cyc['pseudo']))
                (a if ea > eb else b)['keep'] = False
                changed = True
                break
    return pts


def ocv_curve(cyc, pts):
    kept = [d for d in pts if d['keep']]
    if len(kept) < 4:
        return None
    s = np.array([d['soc'] for d in kept])
    o = np.array([d['ocv'] for d in kept])
    s, idx = np.unique(s, return_index=True)
    o = np.maximum.accumulate(o[idx])
    curve = PchipInterpolator(s, o, extrapolate=False)(GRID)
    lo, hi = s[0], s[-1]
    below = GRID < lo
    curve[below] = o[0] + (cyc['pseudo'][below] - np.interp(lo, GRID, cyc['pseudo']))
    curve[GRID > hi] = o[-1]
    return dict(ocv=curve, soc_lo=float(lo), soc_hi=float(hi))


def load_cell(cell):
    out, q0, all_pts = [], None, []
    for c in cycles(cell):
        try:
            cyc = cycle_data(cell, c)
        except (OSError, ValueError, StopIteration):
            continue
        q0 = q0 or cyc['q']
        cyc['soh'] = cyc['q'] / q0
        pts = rested_points(cyc)
        for d in pts:
            d['soh'] = cyc['soh']
            d['pseudo'] = float(np.interp(d['soc'], GRID, cyc['pseudo']))
            d['v_dis'] = float(np.interp(d['soc'], GRID, cyc['v_dis']))
        all_pts += pts
        cur = ocv_curve(cyc, pts)
        if cur is None:
            continue
        cyc.update(cur)
        out.append(cyc)
    return out, all_pts


# --- pack table -------------------------------------------------------------------------
def pack_table(cells):
    """OCV_pack(SOC, SOH) on GRID x SOH_NODES from the cycles of the given cells."""
    table, used = [], []
    for s in SOH_NODES:
        curves, src = [], []
        for cell, cyc_list in cells.items():
            sohs = np.array([c['soh'] for c in cyc_list])
            if not (sohs.min() - 1e-9 <= s <= sohs.max() + 1e-9):
                continue
            order = np.argsort(sohs)
            sv = sohs[order]
            cv = np.array([cyc_list[i]['ocv'] for i in order])
            k = int(np.clip(np.searchsorted(sv, s), 1, len(sv) - 1)) if len(sv) > 1 else 0
            if len(sv) == 1 or sv[k] == sv[k - 1]:
                curves.append(cv[k])
            else:
                w = float(np.clip((s - sv[k - 1]) / (sv[k] - sv[k - 1]), 0.0, 1.0))
                curves.append((1 - w) * cv[k - 1] + w * cv[k])
            src.append(cell)
        table.append(N_SERIES * np.mean(curves, axis=0) if curves else None)
        used.append(src)
    # hold the nearest covered node outside every cell's range
    cov = [i for i, t in enumerate(table) if t is not None]
    for i, t in enumerate(table):
        if t is None:
            j = min(cov, key=lambda c: abs(c - i))
            table[i] = table[j]
            used[i] = [f'held from SOH {SOH_NODES[j]:.2f}']
    return np.array(table), used


# --- resistances ------------------------------------------------------------------------
def pulse_rows(cyc_list, soc_min=fpr.SOC_MIN):
    rows = []
    for cyc in cyc_list:
        for p in cyc['pulses']:
            if p['soc0'] < soc_min:
                continue
            soc = p['soc0'] - fpr.ah(p['t'], p['i']) / cyc['q']
            rows.append(dict(cell=cyc['cell'], cycle=cyc['cycle'], soh=cyc['soh'], soc=float(np.mean(soc)),
                             p=p, cyc=cyc, ocv=np.interp(soc, GRID, cyc['ocv'])))
    return rows


def refit_r(cyc_list, tau1, tau2):
    rows = pulse_rows(cyc_list)
    R = np.array([fpr.fit_rs(r, tau1, tau2)[0] for r in rows])
    soc = np.array([r['soc'] for r in rows])
    soh = np.array([r['soh'] for r in rows])
    model = {'tau1': tau1, 'tau2': tau2}
    for j, n in enumerate(('R_i', 'R_1', 'R_2')):
        c, k, e = fpr.fit_soc_soh(soc, soh, np.maximum(R[:, j], 1e-4))
        model[n] = dict(coefficients=c, k_soh=k, median_abs_log_err=e)
    return model, len(rows)


def r_of(model, name, soc, soh):
    m = model[name]
    return np.exp(np.polyval(m['coefficients'], np.clip(soc, 0.15, 1.0))) * (1.0 + m['k_soh'] * (1.0 - soh))


# --- cell-level models for validation ----------------------------------------------------
class CellModel:
    """Current-driven cell-level 2RC: V = OCV(SOC, SOH) - I R_i - V1 - V2 (as ECMBattery)."""

    def __init__(self, name, ocv_fn, rmodel, k_r0_extra=None):
        self.name, self.ocv_fn, self.rm = name, ocv_fn, rmodel

    def simulate(self, t, i, soc0, q_ah, soh):
        soc = soc0 - fpr.ah(t, i) / q_ah
        ocv = np.array([self.ocv_fn(s, soh) for s in soc])
        v = ocv - i * r_of(self.rm, 'R_i', soc, soh)
        for name, tau in (('R_1', self.rm['tau1']), ('R_2', self.rm['tau2'])):
            r = r_of(self.rm, name, soc, soh)
            vp = np.zeros_like(t)
            for n in range(1, len(t)):
                a = math.exp(-(t[n] - t[n - 1]) / tau)
                vp[n] = a * vp[n - 1] + (1.0 - a) * r[n] * i[n]
            v = v - vp
        return v, soc


def table_fn(table):
    def f(soc, soh):
        s = float(np.clip(soc, 0.0, 1.0))
        h = float(np.clip(soh, SOH_NODES[-1], SOH_NODES[0]))
        j = int(np.clip(np.searchsorted(-SOH_NODES, -h), 1, len(SOH_NODES) - 1))
        w = (SOH_NODES[j - 1] - h) / (SOH_NODES[j - 1] - SOH_NODES[j])
        a = np.interp(s, GRID, table[j - 1])
        b = np.interp(s, GRID, table[j])
        return ((1 - w) * a + w * b) / N_SERIES
    return f


def legacy_ocv_cell(soc, soh):
    from envs.robot_env import _voc_legacy
    return _voc_legacy(soc, soh) / N_SERIES


def to_cut(t, i, v, vcut=V_CUT_CELL):
    """Charge [Ah] and energy [Wh] delivered until v first drops below vcut."""
    below = np.nonzero(v < vcut)[0]
    n = below[0] if below.size else len(v)
    if n < 2:
        return 0.0, 0.0
    q = fpr.ah(t[:n], i[:n])[-1]
    e = float(np.sum(0.5 * (v[1:n] * i[1:n] + v[:n - 1] * i[:n - 1]) * np.diff(t[:n]))) / 3600.0
    return float(q), e


def validate(models, val_cycles, q_nom):
    """Pulses and full 1C discharges of the held-out cell."""
    res = {m.name: dict(pulse_err=[], dis_err=[], cap=[], energy=[], soc_from_ocv=[]) for m in models}
    n_excluded = 0
    for cyc in val_cycles:
        soh = cyc['soh']
        flagged = {d['k'] for d in cyc.get('points', []) if not d['keep']}
        # pulses (each from rest); pulses whose start point failed the monotonicity filter
        # (aborted short pulses of the dataset) are excluded for every model
        for p in cyc['pulses']:
            if p['soc0'] < fpr.SOC_MIN:
                continue
            if p['k'] in flagged:
                n_excluded += 1
                continue
            for m in models:
                v, _ = m.simulate(p['t'], p['i'], p['soc0'], cyc['q'], soh)
                res[m.name]['pulse_err'].append(v - p['v'])
        # full 1C discharge from SOC 1 (rest after the CC-CV charge)
        d = cyc['dis']
        q_meas, e_meas = to_cut(d['t'], d['i'], d['v'])
        for m in models:
            v, soc = m.simulate(d['t'], d['i'], 1.0, cyc['q'], soh)
            ok = d['v'] >= V_CUT_CELL
            res[m.name]['dis_err'].append((v - d['v'])[ok])
            q_mod, e_mod = to_cut(d['t'], d['i'], v)
            res[m.name]['cap'].append(dict(soh=soh, q_meas=q_meas, q_mod=q_mod, e_meas=e_meas, e_mod=e_mod,
                                           q_rated_mod=q_nom[m.name] * soh, q_cycle=cyc['q']))
        # SOC from the measured rested OCV points (inverse of each model's OCV)
        for pt in [x for x in cyc.get('points', []) if x['keep']]:
            for m in models:
                o = np.array([m.ocv_fn(s, soh) for s in GRID])
                s_hat = float(np.interp(pt['ocv'], np.maximum.accumulate(o), GRID))
                res[m.name]['soc_from_ocv'].append(s_hat - pt['soc'])
    out = {}
    for name, r in res.items():
        pe = np.concatenate(r['pulse_err'])
        p95 = 1e3 * float(np.percentile(np.abs(pe), 95))
        de = np.concatenate(r['dis_err'])
        cap = pd.DataFrame(r['cap'])
        so = np.array(r['soc_from_ocv'])
        out[name] = dict(
            pulse=dict(n_pulses=len(r['pulse_err']), n_excluded_flagged=n_excluded, mae_mv=1e3 * float(np.mean(np.abs(pe))),
                       rmse_mv=1e3 * float(np.sqrt(np.mean(pe ** 2))), bias_mv=1e3 * float(np.mean(pe)), p95_abs_mv=p95),
            discharge=dict(n_cycles=len(r['dis_err']), mae_mv=1e3 * float(np.mean(np.abs(de))),
                           rmse_mv=1e3 * float(np.sqrt(np.mean(de ** 2))), bias_mv=1e3 * float(np.mean(de))),
            capacity_to_cutoff=dict(
                mean_rel_err=float(np.mean(cap.q_mod / cap.q_meas - 1.0)),
                max_abs_rel_err=float(np.max(np.abs(cap.q_mod / cap.q_meas - 1.0)))),
            energy_to_cutoff=dict(
                mean_rel_err=float(np.mean(cap.e_mod / cap.e_meas - 1.0)),
                max_abs_rel_err=float(np.max(np.abs(cap.e_mod / cap.e_meas - 1.0)))),
            rated_capacity=dict(mean_rel_err=float(np.mean(cap.q_rated_mod / cap.q_cycle - 1.0)),
                                note='nominal cell capacity of the parameter set x measured SOH vs measured capacity'),
            soc_from_rested_ocv=dict(n=int(so.size), mae=float(np.mean(np.abs(so))) if so.size else float('nan'),
                                     bias=float(np.mean(so)) if so.size else float('nan'),
                                     max_abs=float(np.max(np.abs(so))) if so.size else float('nan')))
    return out


def main():
    base = json.loads(PULSE_FIT.read_text())['model']
    tau1, tau2 = float(base['tau1']), float(base['tau2'])
    cells, points = {}, []
    for cell in (1, 2, 3, 4, 5):
        cyc_list, pts = load_cell(cell)
        for cyc in cyc_list:
            cyc['points'] = [d for d in pts if d['cycle'] == cyc['cycle']]
        cells[cell] = cyc_list
        points += pts
    pts = pd.DataFrame(points)
    pts['set'] = pts.cell.map({c: k for k, v in SETS.items() for c in v})
    pts.to_csv(OUT_POINTS, index=False, float_format='%.5f')
    print('rested OCV points: %d (%d kept); cycles with a curve: %s'
          % (len(pts), int(pts.keep.sum()), {c: len(v) for c, v in cells.items()}))

    outs, tables, rmodels, q_cell = {}, {}, {}, {}
    for set_name in ('corrected', 'plant'):
        cs = {c: cells[c] for c in SETS[set_name]}
        table, used = pack_table(cs)
        cyc_all = [c for v in cs.values() for c in v]
        rm, n_rows = refit_r(cyc_all, tau1, tau2)
        q_c = float(np.median([v[0]['q'] for v in cs.values()]))
        tables[set_name], rmodels[set_name], q_cell[set_name] = table, rm, q_c
        outs[set_name] = dict(
            cells=list(SETS[set_name]), validation_cell=list(SETS['validation']),
            description=('rested OCV (pulse start + EIS IR compensation), PCHIP per cycle, mean over cells; '
                         '2RC resistances re-identified on the 1C pulses against this OCV (taus fixed '
                         'from pulse_rc_fit.json)'),
            cell=dict(nominal_voltage_v=3.7, capacity_ah=q_c,
                      capacity_source='median first-cycle 1C capacity of the cells of this set'),
            cell_capacity_ah=q_c, pack=dict(n_series=N_SERIES, capacity_ah=PACK_AH,
                                            r_scale=N_SERIES / (PACK_AH / q_c)),
            soc_grid=GRID.round(4).tolist(), soh_nodes=SOH_NODES.tolist(),
            ocv_pack_v=np.round(table, 5).tolist(), soh_node_sources=used,
            cell_soh_range={str(c): [float(min(x['soh'] for x in v)), float(max(x['soh'] for x in v))]
                            for c, v in cs.items()},
            soc_extrapolated_below={str(c): float(np.median([x['soc_lo'] for x in v])) for c, v in cs.items()},
            model=rm, n_pulses=n_rows,
            units='OCV pack [V]; R cell level [ohm] = exp(poly2(SOC)) * (1 + k_soh (1 - SOH)), pack x r_scale')
    OUT_CTRL.write_text(json.dumps(outs['corrected'], indent=1))
    OUT_PLANT.parent.mkdir(parents=True, exist_ok=True)
    OUT_PLANT.write_text(json.dumps(outs['plant'], indent=1))
    print('wrote', OUT_CTRL.relative_to(DARO), OUT_PLANT.relative_to(DARO))

    # --- validation on the held-out cell ---
    models = [CellModel('original', legacy_ocv_cell, base),
              CellModel('corrected', table_fn(tables['corrected']), rmodels['corrected']),
              CellModel('independent_plant', table_fn(tables['plant']), rmodels['plant'])]
    q_nom = {'original': json.loads((PARAMS / 'lipo_fit_parameters.json').read_text())['cell']['capacity_ah'],
             'corrected': q_cell['corrected'], 'independent_plant': q_cell['plant']}
    val = validate(models, cells[SETS['validation'][0]], q_nom)
    # rested-point comparison of the OCV curves themselves (all cells)
    k = pts[pts.keep]
    cmp = {}
    for set_name, cs in SETS.items():
        sub = k[k.cell.isin(cs)]
        cmp[set_name] = {lab: dict(mean_mv=float(1e3 * np.mean(sub[col] - sub.ocv)),
                                   median_mv=float(1e3 * np.median(sub[col] - sub.ocv)),
                                   rmse_mv=float(1e3 * np.sqrt(np.mean((sub[col] - sub.ocv) ** 2))))
                         for lab, col in (('pseudo_ocv', 'pseudo'), ('discharge_1C', 'v_dis'))}
        sub_l = sub.assign(leg=[legacy_ocv_cell(s, h) for s, h in zip(sub.soc, sub.soh)])
        cmp[set_name]['legacy_voc_div4'] = dict(mean_mv=float(1e3 * np.mean(sub_l.leg - sub_l.ocv)),
                                                median_mv=float(1e3 * np.median(sub_l.leg - sub_l.ocv)),
                                                rmse_mv=float(1e3 * np.sqrt(np.mean((sub_l.leg - sub_l.ocv) ** 2))))
    OUT_VAL.mkdir(parents=True, exist_ok=True)
    payload = dict(validation_cell=SETS['validation'], models=val, ocv_vs_rested_points=cmp,
                   n_points=dict(total=int(len(pts)), kept=int(pts.keep.sum())),
                   r_models={k: v for k, v in rmodels.items()}, r_model_original=base,
                   q_cell_nominal=q_nom)
    (OUT_VAL / 'validation.json').write_text(json.dumps(payload, indent=1))
    lines = ['# Battery model validation on held-out cell %s (auto-generated)' % SETS['validation'][0], '',
             '| model | pulse MAE mV | pulse RMSE mV | pulse bias mV | 1C dis. MAE mV | 1C dis. RMSE mV | '
             '1C dis. bias mV | capacity to 3.0 V | energy to 3.0 V | SOC from rested OCV (MAE / bias) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    first = next(iter(val.values()))
    lines.insert(1, 'Pulses: %d (SOC0 >= %.2f; %d aborted pulses flagged by the rested-OCV filter excluded for all models); '
                 '1C discharges: %d.' % (first['pulse']['n_pulses'], fpr.SOC_MIN, first['pulse']['n_excluded_flagged'],
                                         first['discharge']['n_cycles']))
    for name, r in val.items():
        lines.append('| %s | %.1f | %.1f | %+.1f | %.1f | %.1f | %+.1f | %+.1f %% | %+.1f %% | %.3f / %+.3f |' % (
            name, r['pulse']['mae_mv'], r['pulse']['rmse_mv'], r['pulse']['bias_mv'], r['discharge']['mae_mv'],
            r['discharge']['rmse_mv'], r['discharge']['bias_mv'], 100 * r['capacity_to_cutoff']['mean_rel_err'],
            100 * r['energy_to_cutoff']['mean_rel_err'], r['soc_from_rested_ocv']['mae'],
            r['soc_from_rested_ocv']['bias']))
    lines += ['', 'OCV curves vs rested points (curve - rested), mV:', '',
              '| cells | pseudo-OCV mean / RMSE | 1C discharge mean / RMSE | legacy _voc/4 mean / RMSE |', '|---|---|---|---|']
    for set_name, r in cmp.items():
        lines.append('| %s %s | %+.1f / %.1f | %+.1f / %.1f | %+.1f / %.1f |' % (
            set_name, SETS[set_name], r['pseudo_ocv']['mean_mv'], r['pseudo_ocv']['rmse_mv'],
            r['discharge_1C']['mean_mv'], r['discharge_1C']['rmse_mv'],
            r['legacy_voc_div4']['mean_mv'], r['legacy_voc_div4']['rmse_mv']))
    (OUT_VAL / 'validation.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
