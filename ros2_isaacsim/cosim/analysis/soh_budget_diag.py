#!/usr/bin/env python3
"""Minimal diagnostic of the historical SOH prior and the uncertainty-aware energy budget.

Numerical (synthetic) backend, no Isaac Sim. Frozen simulator settings of run_cosim:
corrected nominal ECM for the controller, independent battery plant (LiPo cells 3/4),
Orin NX computing plant with the Orin nominal controller parameters, cell realism on.

Methods (DA-Lag-RLS w=16000, everything else unchanged):
  soh1    original: estimate starts at the rated SOH 1.0 (point budget)
  prior   historical SOH prior h0 = SOH_true + e (point budget at the estimate)
  robust  prior h0 + interval [h0 - U, h0 + U], budget = min over the interval (soh_budget.py)
  oracle  true SOH (privileged, reference only)
The interval half-width U = 0.05 is fixed BEFORE the runs (= the largest assumed prior error);
the prior errors e are diagnostic assumptions, not a validated BMS accuracy.

Scenario 'tight': mission distance and initial SOC are fixed before the runs such that at
SOH 0.8 the mission needs most of the energy above the reserve (see the report).

    python cosim/analysis/soh_budget_diag.py --jobs 18
      -> logs/cosim/soh_budget_diag/{runs.json, results.md}
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DARO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DARO))

OUT_DIR = DARO / 'logs' / 'cosim' / 'soh_budget_diag'
POLICY = 'DA-Lag-RLS (w=16000)'
U = 0.05                      # prior interval half-width (fixed a priori)
ERRORS = (0.0, -0.02, +0.02, -0.05, +0.05)
SOHS = (1.0, 0.9, 0.8)
SEEDS = (0, 1, 2)
PLANTS = {'indep': dict(compute_platform='orin_nx', battery_backend='independent_ecm'),
          'indep_r1.5': dict(compute_platform='orin_nx', battery_backend='independent_ecm',
                             battery_r_scale=1.5)}
SCEN = dict(tight=dict(soc_init=0.17, mission_distance_m=6000.0, max_time_s=6000.0),
            # added AFTER the 'tight' results (no method failed there): stricter energy level
            very_tight=dict(soc_init=0.15, mission_distance_m=6000.0, max_time_s=6000.0))
S = np.linspace(0.0, 1.0, 401)


def method_cfg(method: str, soh: float, err: float) -> dict:
    h0 = float(np.clip(soh + err, 0.70, 1.00))
    if method == 'soh1':
        return {}
    if method == 'prior':
        return dict(soh_prior=h0, soh_prior_unc=0.0)
    if method == 'robust':
        return dict(soh_prior=h0, soh_prior_unc=U, soh_budget='robust')
    if method == 'robust_soc0':
        return dict(soh_prior=h0, soh_prior_unc=U, soh_budget='robust', soh_budget_soc0_unc=0.02)
    if method == 'oracle':
        return dict(lag_soh='truth')
    raise ValueError(method)


def true_energy(b, floor: float) -> float:
    """True cell energy above floor (plant OCV, true capacity) [J]."""
    shape = 1.0 - b.aging_shape * (1.0 - b.soh)
    s = S[(S >= floor) & (S <= b.soc)]
    if s.size < 2:
        return 0.0
    if hasattr(b, 'table'):
        v = np.array([b.table(x, shape) for x in s]) + b.ocv_offset_v
    else:
        from envs.robot_env import _voc
        v = np.array([_voc(x, shape) for x in s]) + b.ocv_offset_v
    return float(b.Q_act * np.trapezoid(v, s))


def run_one(job):
    plant, scen, soh, err, method, seed, extra = job
    from envs.robot_env import set_battery_nominal, set_platform_nominal
    set_battery_nominal('corrected')
    set_platform_nominal('orin_nx')
    from cosim.clock import SimClock
    from cosim.env import DaroCoSimEnv, SyntheticBackend
    from cosim.plant import plant_config
    from cosim.controllers import PolicyController
    clock = SimClock()
    cfg = plant_config(battery_obs='bms', battery_realism=True)
    cfg.update(extra or {})
    env = DaroCoSimEnv(SyntheticBackend(clock, complexity=2.0, seed=seed), cfg, clock,
                       privileged_sensors=(method == 'oracle'), plant_model=PLANTS[plant])
    ctrl = PolicyController(POLICY, dict(cfg, **method_cfg(method, soh, err)), seed)
    pol = ctrl.policy
    obs, _ = env.reset(seed=seed, scenario=dict(SCEN[scen], soh_init=soh))
    ctrl.reset(env.sensors)
    floor = pol.soc_floor
    e0_hat = e0_true = None
    n = qos = 0
    info = {}
    while True:
        a = ctrl.act(obs, env.k * clock.control_dt)
        if e0_hat is None:                 # controller's belief after its first observation
            e0_hat = pol._usable_energy_j(floor)
            e0_true = true_energy(env.plant.env.battery, floor)
        obs, _r, term, trunc, info = env.step(a)
        n += 1
        qos += int(float(info.get('qos_violation', 0.0)) > 0)
        if term or trunc:
            break
    b = env.plant.env.battery
    reserve = float(env.plant.robot.soc_reserve)
    h0 = float(np.clip(soh + err, 0.70, 1.00))
    completed = info.get('termination') == 'completed'
    soc_end = float(b.soc)
    return dict(plant=plant, scen=scen, soh=soh, err=err, method=method, seed=seed,
                extra=extra or {}, prior=h0 if method not in ('soh1', 'oracle') else None,
                prior_covers_truth=(abs(h0 - soh) <= U + 1e-9) if method.startswith('robust') else None,
                termination=info.get('termination'), completed=completed,
                success=bool(completed and soc_end >= reserve), reserve_violation=bool(soc_end < reserve),
                t_s=float(info.get('t_s', np.nan)), distance_m=float(info.get('distance_m', np.nan)),
                soc_end=soc_end, soc_bms_end=float(info.get('soc_bms', np.nan)),
                qos_violation_frac=qos / max(n, 1), soh_hat_end=float(pol.soh_hat),
                gate_released=bool(pol.soh_est.released),
                e0_hat_kj=e0_hat / 1e3, e0_true_kj=e0_true / 1e3,
                e0_err_kj=(e0_hat - e0_true) / 1e3, e0_rel_err=e0_hat / e0_true - 1.0 if e0_true else np.nan,
                budget_plans=int(pol.diag.get('budget_plans', 0)))


def jobs_main():
    jobs = []
    for plant in PLANTS:
        for soh in SOHS:
            for seed in SEEDS:
                jobs.append((plant, 'tight', soh, 0.0, 'soh1', seed, None))
                jobs.append((plant, 'tight', soh, 0.0, 'oracle', seed, None))
                for e in ERRORS:
                    jobs.append((plant, 'tight', soh, e, 'prior', seed, None))
                    jobs.append((plant, 'tight', soh, e, 'robust', seed, None))
    # nominal-R plant only: initial-SOC uncertainty (plant BMS SOC0 error ~ U(+-0.02)) and a
    # larger planning reserve (controller reserve 0.10; success still judged at the 0.05 reserve)
    for soh in (0.9, 0.8):
        for seed in SEEDS:
            for m in ('soh1', 'robust', 'robust_soc0'):
                jobs.append(('indep', 'tight', soh, 0.0, m, seed, dict(bms_soc0_err=0.02)))
            for m in ('soh1', 'robust'):
                jobs.append(('indep', 'tight', soh, 0.0, m, seed, dict(baseline_soc_reserve=0.10)))
    return jobs


def summarise():
    import pandas as pd
    frames = []
    for f in ('runs.json', 'runs_very_tight.json'):
        if (OUT_DIR / f).exists():
            frames.append(pd.DataFrame(json.loads((OUT_DIR / f).read_text())))
    d = pd.concat(frames, ignore_index=True)
    d['variant'] = d['extra'].apply(lambda x: ','.join('%s=%s' % kv for kv in sorted(x.items())) if x else '-')
    oracle_t = d[d.method == 'oracle'].groupby(['variant', 'plant', 'scen', 'soh', 'seed'])['t_s'].first()
    d['dt_oracle'] = [r.t_s - oracle_t.get((r.variant, r.plant, r.scen, r.soh, r.seed), np.nan)
                      if r.method != 'oracle' else 0.0 for r in d.itertuples()]
    lines = ['# SOH prior / uncertainty-aware budget: diagnostic results (auto-generated)', '',
             'DA-Lag-RLS w=16000; corrected nominal ECM; independent battery plant; Orin NX computing plant; '
             'numerical backend; 3 paired seeds. Prior interval half-width U = %.2f (fixed a priori). '
             'success = completed and true final SOC >= reserve 0.05. dT = mission time - oracle (same seed). '
             'E0 error = controller usable-energy figure after its first observation vs true (above its floor).' % U, '',
             '| scenario | variant | plant | SOH | method | prior err | completed | success | reserve viol. | '
             'mission time s | dT vs oracle s | final SOC (min) | QoS-viol. share | E0 error % (kJ) | '
             'budget-mode plans | gate opened | SOH_hat end | truth in interval |',
             '|' + '---|' * 18]
    keys = ['scen', 'variant', 'plant', 'soh', 'method', 'err']
    for k, g in d.groupby(keys, sort=True):
        cov = g['prior_covers_truth'].dropna()
        lines.append('| %s | %s | %s | %.1f | %s | %+.2f | %d/%d | %d/%d | %d/%d | %.0f | %+.0f | %.3f (%.3f) | '
                     '%.3f | %+.1f (%+.2f) | %.0f | %d/%d | %.3f | %s |' % (
                         k[0], k[1], k[2], k[3], k[4], k[5], g.completed.sum(), len(g), g.success.sum(), len(g),
                         g.reserve_violation.sum(), len(g), g.t_s.mean(), g.dt_oracle.mean(), g.soc_end.mean(),
                         g.soc_end.min(), g.qos_violation_frac.mean(), 100 * g.e0_rel_err.mean(),
                         g.e0_err_kj.mean(), g.budget_plans.mean(), g.gate_released.sum(), len(g),
                         g.soh_hat_end.mean(), ('%d/%d' % (cov.sum(), len(cov))) if len(cov) else '-'))
    (OUT_DIR / 'results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=18)
    ap.add_argument('--calibrate', action='store_true', help='only the scenario calibration runs')
    ap.add_argument('--very-tight', action='store_true', help='stricter-energy subset (added later)')
    ap.add_argument('--summarise', action='store_true')
    a = ap.parse_args()
    if a.summarise:
        return summarise()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.calibrate:
        jobs = [('indep', 'tight', s, 0.0, m, 0, None) for s in SOHS for m in ('oracle', 'soh1')]
        out = OUT_DIR / 'calibration.json'
    elif a.very_tight:
        jobs = [('indep', 'very_tight', s, e, m, seed, None) for s in (0.9, 0.8) for seed in SEEDS
                for m, e in (('soh1', 0.0), ('oracle', 0.0), ('prior', 0.0), ('robust', 0.0),
                             ('robust', -0.05), ('robust', 0.05), ('prior', -0.05), ('prior', 0.05))]
        out = OUT_DIR / 'runs_very_tight.json'
    else:
        jobs = jobs_main()
        out = OUT_DIR / 'runs.json'
    with mp.get_context('spawn').Pool(min(a.jobs, len(jobs))) as pool:
        res = []
        for r in pool.imap_unordered(run_one, jobs):
            res.append(r)
            print('%-10s %-11s SOH %.1f e %+.2f seed %d: %-12s T=%5.0f s SOC_end=%.3f E0 err %+.1f%%' % (
                r['plant'], r['method'], r['soh'], r['err'], r['seed'], r['termination'], r['t_s'],
                r['soc_end'], 100 * r['e0_rel_err']), flush=True)
    out.write_text(json.dumps(res, indent=1, default=str))
    print('->', out)


if __name__ == '__main__':
    main()
