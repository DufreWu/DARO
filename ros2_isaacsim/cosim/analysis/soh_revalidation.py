"""Re-validation of the (unchanged) SOH estimator after the battery-model correction.

Closed loop on the synthetic backend (no GPU): DA-Lag-RLS (w = 16000), 12 km, SOC0 = 0.6,
true SOH 1.0 / 0.9 / 0.8 (the conditions of independence_tests.py Part E), cell realism on.

Plant conditions (controller nominal -> plant battery):
  original     legacy nominal  -> same legacy ECM            (the earlier L1 setting)
  corrected    corrected nominal (cells 1-2) -> same corrected ECM          (L1)
  independent  corrected nominal (cells 1-2) -> independent ECM (cells 3-4)  (L3 cross-data)
  indep_r1.5   as independent, plant resistances x 1.5                       (L3 + L2)

Per step: the estimator's SOH, its error bound (the 'sensitivity indicator' exposed to the
planner) and the gate state. Metrics: final error, MAE / RMSE after the gate opened, gate
release time, convergence time (|err| <= 0.02 from then on), bound coverage (|err| <= bound),
and the available-energy error of the controller's view
    E_hat  = Q_n soh_hat  int_0^soc_hat  OCV_nom(s, soh_hat) ds,
             soc_hat = SOC0 - (SOC0 - SOC_bms) / soh_hat   (the estimator's corrected SOC)
vs the plant truth
    E_true = Q_act        int_0^soc_true OCV_plant(s, SOH_shape) ds.

    python cosim/analysis/soh_revalidation.py [--quick] [--out logs/cosim/soh_revalidation]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DARO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DARO))

CONDITIONS = {
    'original': ('legacy', {}),
    'corrected': ('corrected', {}),
    'independent': ('corrected', dict(battery_backend='independent_ecm')),
    'indep_r1.5': ('corrected', dict(battery_backend='independent_ecm', battery_r_scale=1.5)),
}
CONV_TOL = 0.02
S = np.linspace(0.0, 1.0, 201)


def plant_ocv(b, soc, soh_shape):
    from envs.robot_env import _voc
    if hasattr(b, 'table'):
        return b.table(soc, soh_shape) + b.ocv_offset_v
    return _voc(soc, soh_shape) + b.ocv_offset_v


def energy_true(b):
    shape = 1.0 - b.aging_shape * (1.0 - b.soh)
    s = S[S <= b.soc]
    if s.size < 2:
        return 0.0
    v = np.array([plant_ocv(b, x, shape) for x in s])
    return float(b.Q_act * np.trapezoid(v, s))


def energy_hat(q_n, soh_hat, soc_bms):
    from envs.robot_env import _voc
    s = S[S <= max(0.0, soc_bms)]
    if s.size < 2:
        return 0.0
    v = np.array([_voc(x, soh_hat) for x in s])
    return float(q_n * soh_hat * np.trapezoid(v, s))


def run_one(args):
    cond, soh0, dist, seed = args[:4]
    tag = args[4] if len(args) > 4 else ''
    from envs.robot_env import set_battery_nominal
    nominal, variant = CONDITIONS[cond]
    set_battery_nominal(nominal)
    from cosim.clock import SimClock
    from cosim.env import DaroCoSimEnv, SyntheticBackend
    from cosim.plant import plant_config
    from cosim.controllers import make_controller
    clock = SimClock()
    cfg = plant_config(battery_obs='bms', battery_realism=True)
    env = DaroCoSimEnv(SyntheticBackend(clock, complexity=2.0, seed=seed), cfg, clock, plant_model=variant)
    ctrl = make_controller(dict(type='policy', policy='DA-Lag-RLS (w=16000)'), cfg, seed)
    obs, info0 = env.reset(seed=seed, scenario=dict(soc_init=0.6, soh_init=soh0, mission_distance_m=dist,
                                                    max_time_s=6000.0))
    ctrl.reset(env.sensors)
    est = ctrl.policy.soh_est
    b = env.plant.env.battery
    q_n = env.plant.robot.Q_n
    trace = []
    while True:
        a = ctrl.act(obs, env.k * clock.control_dt)
        obs, _r, term, trunc, info = env.step(a)
        b = env.plant.env.battery
        trace.append((info['t_s'], float(ctrl.policy.soh_hat), float(est.err_bound), bool(est.released),
                      float(info['soc_true']), float(info['soc_bms'])))
        if term or trunc:
            break
    tr = np.array(trace, float)
    t, sh, eb, rel = tr[:, 0], tr[:, 1], tr[:, 2], tr[:, 3] > 0.5
    truth = soh0 * float(variant.get('battery_capacity_scale', 1.0))
    err = sh - truth
    rel_idx = np.nonzero(rel)[0]
    t_rel = float(t[rel_idx[0]]) if rel_idx.size else float('nan')
    after = rel
    bad = np.nonzero(np.abs(err) > CONV_TOL)[0]
    t_conv = float('nan') if (bad.size and bad[-1] == len(err) - 1) else (float(t[bad[-1] + 1]) if bad.size else float(t[0]))
    e_true = energy_true(b)
    soc0 = float(est.soc0) if est.soc0 is not None else float(tr[0, 5])
    soc_hat = float(np.clip(soc0 - (soc0 - float(tr[-1, 5])) / float(sh[-1]), 0.0, 1.0))
    e_hat = energy_hat(q_n, float(sh[-1]), soc_hat)
    # mid-mission available energy (state at half the trace is not stored; use the end and the start)
    out = dict(condition=cond, dist_km=dist / 1000.0, nominal=nominal, plant=variant, soh_true=soh0, seed=seed,
               cell=info0.get('cell'), T_s=float(t[-1]), termination=info['termination'],
               soc_true_end=float(tr[-1, 4]), soc_bms_end=float(tr[-1, 5]),
               soh_hat_end=float(sh[-1]), err_end=float(err[-1]),
               gate_released=bool(rel[-1]), t_gate_s=t_rel,
               mae_after_gate=float(np.mean(np.abs(err[after]))) if after.any() else float('nan'),
               rmse_after_gate=float(np.sqrt(np.mean(err[after] ** 2))) if after.any() else float('nan'),
               t_conv_s=t_conv, err_bound_end=float(eb[-1]),
               bound_coverage=float(np.mean(np.abs(err[after]) <= eb[after])) if after.any() else float('nan'),
               energy_true_end_kj=e_true / 1e3, energy_hat_end_kj=e_hat / 1e3,
               energy_rel_err_end=(e_hat / e_true - 1.0) if e_true > 0 else float('nan'))
    np.savez_compressed(OUT_DIR / f'trace_{cond}_soh{soh0:.1f}{tag}.npz', t=t, soh_hat=sh, err_bound=eb,
                        released=rel, soc_true=tr[:, 4], soc_bms=tr[:, 5])
    print(f"{cond:12s} SOH {soh0:.1f}: soh_hat={sh[-1]:.3f} err={err[-1]:+.3f} bound={eb[-1]:.3f} "
          f"gate@{t_rel:.0f}s T={t[-1]:.0f}s E_err={out['energy_rel_err_end']:+.3f}", flush=True)
    return out


OUT_DIR = DARO / 'logs' / 'cosim' / 'soh_revalidation'


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=str(OUT_DIR))
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    OUT_DIR = Path(a.out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sohs = (0.9,) if a.quick else (1.0, 0.9, 0.8)
    dist = 3000.0 if a.quick else 12000.0
    jobs = [(c, s, dist, 0) for c in CONDITIONS for s in sohs]
    if not a.quick:   # supplementary: deeper discharge (24 km, SOC 0.6 -> ~0.1), corrected models
        jobs += [(c, s, 24000.0, 0, '_24km') for c in ('corrected', 'independent') for s in (0.9, 0.8)]
    with mp.get_context('spawn').Pool(min(a.jobs, len(jobs)), initializer=_init, initargs=(str(OUT_DIR),)) as pool:
        res = pool.map(run_one, jobs)
    (OUT_DIR / 'results.json').write_text(json.dumps(res, indent=1, default=str))
    lines = ['# SOH estimator re-validation (auto-generated)', '',
             'DA-Lag-RLS w=16000, synthetic backend, SOC0 0.6, seed 0, cell realism on.', '',
             '| condition | km | SOH | soh_hat end | error end | gate open at s | MAE after gate | RMSE after gate | '
             'conv. time s (|e|<=0.02) | bound end | bound coverage | E_avail error end | termination | SOC true end |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in res:
        lines.append('| %s | %.0f | %.1f | %.3f | %+.3f | %.0f | %.3f | %.3f | %s | %.3f | %.2f | %+.1f %% | %s | %.3f |' % (
            r['condition'], r['dist_km'], r['soh_true'], r['soh_hat_end'], r['err_end'], r['t_gate_s'], r['mae_after_gate'],
            r['rmse_after_gate'], 'not conv.' if r['t_conv_s'] != r['t_conv_s'] else '%.0f' % r['t_conv_s'],
            r['err_bound_end'], r['bound_coverage'], 100 * r['energy_rel_err_end'], r['termination'],
            r['soc_true_end']))
    (OUT_DIR / 'results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def _init(out):
    global OUT_DIR
    OUT_DIR = Path(out)


if __name__ == '__main__':
    main()
