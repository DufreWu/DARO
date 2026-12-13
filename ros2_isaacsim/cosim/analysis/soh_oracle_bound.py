#!/usr/bin/env python3
"""Offline oracle feasibility bound for the SOH-budgeting scenarios (diagnostic only).

Controller-independent check of whether a mission is energetically feasible at all, with
perfect knowledge of the true SOH and SOC:
  E_avail(h)  = true cell energy (plant OCV, true capacity) from SOC0 down to the reserve 0.05
  E_req_min   = D * min_v [ (P_motor(v) + P_compute) / v ]     (constant-speed optimum)
P_compute is the Orin APP-OP CPU P_in at the lowest reliable level (the computing plant of the
diagnostic runs); I^2 R losses in the cell are ignored, so E_req_min is a LOWER bound on the
energy any controller needs: E_req_min > E_avail  =>  infeasible for every controller.
The bound is compared with the DARO runs of soh_budget_diag (oracle method = true SOH input).

    python cosim/analysis/soh_oracle_bound.py -> logs/cosim/soh_budget_diag/oracle_bound.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DARO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DARO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = DARO / 'logs' / 'cosim' / 'soh_budget_diag'
RESERVE = 0.05
P_COMPUTE_W = 6.28           # APP-OP CPU, paced P_in at the reliable lowest level (coupling summary)
P_COMPUTE_ARC_W = 5.81       # Arc* paced P_in at 0.4992 GHz, 3-5 m/s (arc_star summary), sensitivity


def main():
    import soh_budget_diag as sd
    from envs.robot_env import RobotParams, set_battery_nominal, set_platform_nominal
    set_battery_nominal('corrected')
    set_platform_nominal('orin_nx')
    from cosim.clock import SimClock
    from cosim.env import DaroCoSimEnv, SyntheticBackend
    from cosim.plant import plant_config
    p = RobotParams()
    v = np.linspace(0.1, 5.0, 491)
    motor = p.motor_base_w + p.motor_linear_w_per_mps * v + p.motor_cubic_w_per_mps3 * v ** 3
    runs = json.load(open(OUT / 'runs.json'))
    try:
        runs += json.load(open(OUT / 'runs_very_tight.json'))
    except FileNotFoundError:
        pass
    L = ['# Offline oracle feasibility bound (auto-generated)', '',
         'E_req_min = D * min_v (P_motor + P_compute)/v, cell losses ignored (lower bound). '
         'E_avail = true cell energy SOC0 -> %.2f. Independent battery plant (nominal R).' % RESERVE, '',
         '| scenario | SOH | E_avail kJ | E_req_min kJ (APP-OP 6.28 W) | v* m/s | ratio | '
         'E_req_min kJ (Arc* 5.81 W) | DARO oracle runs: completed / distance km / final SOC |',
         '|---|---|---|---|---|---|---|---|']
    for scen, sc in sd.SCEN.items():
        for soh in sd.SOHS:
            clock = SimClock()
            cfg = plant_config(battery_obs='bms', battery_realism=True)
            env = DaroCoSimEnv(SyntheticBackend(clock, complexity=2.0, seed=0), cfg, clock,
                               privileged_sensors=True, plant_model=sd.PLANTS['indep'])
            env.reset(seed=0, scenario=dict(sc, soh_init=soh))
            e_av = sd.true_energy(env.plant.env.battery, RESERVE)
            D = sc['mission_distance_m']
            epm = (motor + P_COMPUTE_W) / v
            k = int(np.argmin(epm))
            e_req = D * epm[k]
            e_req_arc = D * np.min((motor + P_COMPUTE_ARC_W) / v)
            o = [r for r in runs if r['scen'] == scen and r['soh'] == soh and r['method'] == 'oracle'
                 and r['plant'] == 'indep' and not r.get('extra')]
            od = '%d/%d / %.2f / %.3f' % (sum(r['completed'] for r in o), len(o),
                                          np.mean([r['distance_m'] for r in o]) / 1e3,
                                          np.mean([r['soc_end'] for r in o])) if o else '-'
            L.append('| %s | %.1f | %.1f | %.1f | %.2f | %.2f | %.1f | %s |' % (
                scen, soh, e_av / 1e3, e_req / 1e3, v[k], e_req / e_av, e_req_arc / 1e3, od))
    (OUT / 'oracle_bound.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
