#!/usr/bin/env python3
"""DARO vs a decoupled baseline on the Orin NX APP-OP plant (numerical backend, no Isaac Sim).

  daro       DA-Lag-RLS (w=16000), joint speed + CPU-frequency decisions (unchanged)
  decoupled  the same controller, but the CPU frequency is fixed at the lowest controller level
             that is reliably QoS-feasible on the measured Orin data (1.1136 GHz; 1.0368 GHz is
             not a controller level, 0.96 GHz is only borderline); only the speed is optimised
             (by the same mechanical / energy model of DARO).
  fixed096   as decoupled at 0.96 GHz (the borderline level), for reference.

Frozen simulator settings (run_cosim defaults): Orin NX CPU-mapping computing plant + Orin
nominal controller parameters, corrected nominal ECM, independent battery plant, realism on.
Scenarios fixed before the runs; 3 paired seeds.

    python cosim/analysis/decoupled_baseline.py --jobs 18 -> logs/cosim/decoupled_baseline/{runs.json, results.md}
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
OUT_DIR = DARO / 'logs' / 'cosim' / 'decoupled_baseline'
POLICY = 'DA-Lag-RLS (w=16000)'
F_FIX = {'decoupled': 1.1136, 'fixed096': 0.96}
PLANT = dict(compute_platform='orin_nx', battery_backend='independent_ecm')
SCENARIOS = {
    'nominal_c1': dict(complexity=1.0, soc_init=0.6, soh_init=0.9, mission_distance_m=3000.0),
    'nominal_c2': dict(complexity=2.0, soc_init=0.6, soh_init=0.9, mission_distance_m=3000.0),
    'nominal_c3': dict(complexity=3.0, soc_init=0.6, soh_init=0.9, mission_distance_m=3000.0),
    'tight_c2': dict(complexity=2.0, soc_init=0.17, soh_init=0.8, mission_distance_m=6000.0),
}
SEEDS = (0, 1, 2)


def run_one(job):
    scen, method, seed = job
    from envs.robot_env import set_battery_nominal, set_platform_nominal
    set_battery_nominal('corrected')
    set_platform_nominal('orin_nx')
    from cosim.clock import SimClock
    from cosim.env import DaroCoSimEnv, SyntheticBackend
    from cosim.plant import plant_config
    from cosim.controllers import PolicyController
    sc = dict(SCENARIOS[scen])
    clock = SimClock()
    cfg = plant_config(battery_obs='bms', battery_realism=True)
    env = DaroCoSimEnv(SyntheticBackend(clock, complexity=sc.pop('complexity'), seed=seed), cfg, clock,
                       plant_model=PLANT)
    ctrl = PolicyController(POLICY, cfg, seed)
    obs, _ = env.reset(seed=seed, scenario=dict(sc, max_time_s=6000.0))
    ctrl.reset(env.sensors)
    n = qos = 0
    rew = 0.0
    f_used = []
    while True:
        a = ctrl.act(obs, env.k * clock.control_dt)
        if method in F_FIX:
            a = dict(a, cpu_frequency=F_FIX[method])
        f_used.append(a['cpu_frequency'])
        obs, r, term, trunc, info = env.step(a)
        rew += float(r)
        n += 1
        qos += int(float(info.get('qos_violation', 0.0)) > 0)
        if term or trunc:
            break
    reserve = float(env.plant.robot.soc_reserve)
    soc_end = float(env.plant.env.battery.soc)
    f_used = np.array(f_used)
    return dict(scen=scen, method=method, seed=seed, termination=info.get('termination'),
                completed=info.get('termination') == 'completed', t_s=float(info['t_s']),
                distance_m=float(info['distance_m']), soc_end=soc_end, reserve_violation=soc_end < reserve,
                cell_energy_kj=float(info.get('total_energy_j', np.nan)) / 1e3,
                qos_violation_frac=qos / max(n, 1), reward=rew,
                f_mean=float(f_used.mean()), f_levels=sorted(set(float(x) for x in np.round(f_used, 4))),
                f_share_096=float(np.mean(np.isclose(f_used, 0.96))))


def summarise(res):
    import pandas as pd
    d = pd.DataFrame(res)
    lines = ['# DARO vs decoupled baseline (Orin NX APP-OP plant, auto-generated)', '',
             '3 paired seeds; mean (min-max) over seeds.', '',
             '| scenario | method | completed | reserve violated | mission time s | cell energy kJ | '
             'QoS-violation share | return | mean f GHz | share of periods at 0.96 GHz |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for (s, m), g in d.groupby(['scen', 'method'], sort=False):
        def mm(c, f='%.1f'):
            return (f + ' (' + f + '-' + f + ')') % (g[c].mean(), g[c].min(), g[c].max())
        lines.append('| %s | %s | %d/%d | %d/%d | %s | %s | %s | %s | %.3f | %.2f |' % (
            s, m, g.completed.sum(), len(g), g.reserve_violation.sum(), len(g), mm('t_s', '%.0f'),
            mm('cell_energy_kj', '%.2f'), mm('qos_violation_frac', '%.3f'), mm('reward', '%.2f'),
            g.f_mean.mean(), g.f_share_096.mean()))
    # paired differences vs daro
    lines += ['', '## Paired difference to DARO (same seed)', '',
              '| scenario | method | d time s | d energy kJ | d QoS share | d return |', '|---|---|---|---|---|---|']
    for s, g in d.groupby('scen', sort=False):
        base = g[g.method == 'daro'].set_index('seed')
        for m in ('decoupled', 'fixed096'):
            o = g[g.method == m].set_index('seed')
            if o.empty:
                continue
            dd = o[['t_s', 'cell_energy_kj', 'qos_violation_frac', 'reward']] - base[['t_s', 'cell_energy_kj',
                                                                                       'qos_violation_frac', 'reward']]
            lines.append('| %s | %s | %+.0f (%+.0f..%+.0f) | %+.3f | %+.3f | %+.3f |' % (
                s, m, dd.t_s.mean(), dd.t_s.min(), dd.t_s.max(), dd.cell_energy_kj.mean(),
                dd.qos_violation_frac.mean(), dd.reward.mean()))
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=18)
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(s, m, seed) for s in SCENARIOS for m in ('daro', 'decoupled', 'fixed096') for seed in SEEDS]
    with mp.get_context('spawn').Pool(min(a.jobs, len(jobs))) as pool:
        res = []
        for r in pool.imap_unordered(run_one, jobs):
            res.append(r)
            print('%-11s %-10s seed %d: %-10s T=%5.0f E=%.2f kJ QoS=%.3f f=%.3f' % (
                r['scen'], r['method'], r['seed'], r['termination'], r['t_s'], r['cell_energy_kj'],
                r['qos_violation_frac'], r['f_mean']), flush=True)
    res.sort(key=lambda r: (list(SCENARIOS).index(r['scen']), r['method'], r['seed']))
    (OUT_DIR / 'runs.json').write_text(json.dumps(res, indent=1, default=str))
    md = summarise(res)
    (OUT_DIR / 'results.md').write_text(md)
    print(md)


if __name__ == '__main__':
    main()
