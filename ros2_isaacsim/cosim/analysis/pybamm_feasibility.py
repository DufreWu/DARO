#!/usr/bin/env python3
"""Feasibility check of a PyBaMM SPMe battery plant against the LiPo dataset.

Runs a 1C constant-current discharge with SPMe for the built-in parameter sets of
LiCoO2 / NMC chemistries and compares the terminal voltage, as a function of the
discharged fraction of the cell's own 1C capacity, with the measured 1C discharge
of the LiPo cells of the repository (battery_model/LiPo_dataset, first cycle; cells
3-5 were not used to fit the ECM resistances). No parameter is fitted here: the
question is whether an off-the-shelf parameter set reproduces this LiPo cell well
enough to serve as an independent plant.

Needs PyBaMM (not in the Isaac Sim environment):
    python3 -m venv pybamm_env && pybamm_env/bin/pip install pybamm pandas
    pybamm_env/bin/python cosim/analysis/pybamm_feasibility.py [out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'battery_model' / 'LiPo_dataset'
SETS = {   # name: chemistry / cell (PyBaMM documentation)
    'Marquis2019': 'LCO / graphite (Kokam SLPB 75106100 pouch)',
    'Ramadass2004': 'LCO / graphite (Sony 18650)',
    'Ai2020': 'LCO / graphite (Enertech pouch)',
    'Chen2020': 'NMC811 / graphite-SiOx (LG M50)',
    'Mohtat2020': 'NMC532 / graphite',
    'Ecker2015': 'NMC / graphite (Kokam)',
}
V_CUT = 3.0     # LiPo dataset discharge cutoff region (cell level)


def measured_curve(cell: int):
    f = DATA / f'LiPO_{cell}' / 'EIS_Charge_discharge' / '0_0_1_stddischarge.csv'
    if not f.exists():
        f = next((DATA / f'LiPO_{cell}').glob('EIS_*/0_0_1_stddischarge.csv'))
    a = np.loadtxt(f)
    t, i, v = a[:, 0], np.abs(a[:, 1]), a[:, 2]
    keep = np.arange(len(v)) <= np.argmax(v < V_CUT) if (v < V_CUT).any() else slice(None)
    t, i, v = t[keep], i[keep], v[keep]          # same cutoff as the simulations
    q = np.concatenate([[0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))]) / 3600.0  # Ah
    return q / q[-1], v, float(q[-1]), float(np.median(i))


def simulate(name: str):
    import pybamm
    pv = pybamm.ParameterValues(name)
    q_nom = float(pv['Nominal cell capacity [A.h]'])
    model = pybamm.lithium_ion.SPMe()
    exp = pybamm.Experiment([f'Discharge at 1C until {max(V_CUT, float(pv["Lower voltage cut-off [V]"])):.2f} V'])
    sol = pybamm.Simulation(model, parameter_values=pv, experiment=exp).solve(initial_soc=1.0)
    q = sol['Discharge capacity [A.h]'].entries
    v = sol['Terminal voltage [V]'].entries
    return q / q[-1], v, float(q[-1]), q_nom, float(pv['Upper voltage cut-off [V]']), float(pv['Lower voltage cut-off [V]'])


def main(out):
    grid = np.linspace(0.02, 0.95, 94)
    meas = {c: measured_curve(c) for c in (1, 2, 3, 4, 5)}
    res = dict(measured={str(c): dict(capacity_ah=m[2], current_a=m[3], v_start=float(m[1][0]), v_end=float(m[1][-1]))
                         for c, m in meas.items()}, sets={})
    vm = {c: np.interp(grid, m[0], m[1]) for c, m in meas.items()}
    spread = float(np.sqrt(np.mean((np.vstack([vm[c] for c in (3, 4, 5)]) - np.mean([vm[c] for c in (3, 4, 5)], 0)) ** 2)))
    res['cell_to_cell_rmse_mv'] = 1e3 * spread
    ecm_file = Path(out).with_name('ecm_1c_curve.json')
    if ecm_file.exists():          # written by ecm_1c_curve() under the repository Python
        e = json.loads(ecm_file.read_text())
        for key, curve in e.items():
            vs = np.interp(grid, curve['qn'], curve['v'])
            rm = {str(c): float(1e3 * np.sqrt(np.mean((vs - vm[c]) ** 2))) for c in (3, 4, 5)}
            res['sets'][key] = dict(chemistry='repository 2RC ECM (plant), cell level = pack / 4', rmse_mv_vs_cells=rm,
                                    mean_bias_mv={str(c): float(1e3 * np.mean(vs - vm[c])) for c in (3, 4, 5)})
            print(f"{key:13s} {'2RC ECM of the plant (pack/4)':40s} RMSE vs cells 3/4/5: "
                  + ', '.join(f'{x:.0f}' for x in rm.values()) + ' mV')
    for name, chem in SETS.items():
        try:
            qn, v, q1c, q_nom, v_up, v_lo = simulate(name)
        except Exception as exc:  # noqa: BLE001
            res['sets'][name] = dict(chemistry=chem, error=repr(exc))
            continue
        vs = np.interp(grid, qn, v)
        rm = {str(c): float(1e3 * np.sqrt(np.mean((vs - vm[c]) ** 2))) for c in (3, 4, 5)}
        bias = {str(c): float(1e3 * np.mean(vs - vm[c])) for c in (3, 4, 5)}
        res['sets'][name] = dict(chemistry=chem, nominal_capacity_ah=q_nom, capacity_1c_ah=q1c,
                                 voltage_window=[v_lo, v_up], v_start=float(v[0]), v_end=float(v[-1]),
                                 rmse_mv_vs_cells=rm, mean_bias_mv=bias)
        print(f"{name:13s} {chem:40s} RMSE vs cells 3/4/5: "
              + ', '.join(f'{x:.0f}' for x in rm.values()) + ' mV')
    print(f"cell-to-cell spread of the measured curves (cells 3-5): {res['cell_to_cell_rmse_mv']:.0f} mV")
    Path(out).write_text(json.dumps(res, indent=1))


def ecm_1c_curve(out_dir):
    """1C (pack 5 A) discharge of the repository ECM at SOH 1, cell level; run with the
    repository Python (needs envs/), writes ecm_1c_curve.json next to the result."""
    import math
    sys.path.insert(0, str(ROOT))
    from envs.robot_env import ECMParams, RobotParams, _voc
    r = RobotParams()
    e = ECMParams.default(r)
    out = {}
    for label, soh in (('ECM_SOH1.0', 1.0),):
        soc, v1, v2, dt, i = 1.0, 0.0, 0.0, 1.0, r.Q_n / 3600.0
        qs, vs = [], []
        while soc > 0.0:
            r0, r1, c1, r2, c2 = e.values(soc)
            if e.k_r1 or e.k_r2:
                _, r1, c1, r2, c2 = e.aged(soc, soh)
            v = _voc(soc, soh) - v1 - v2 - i * r0 * (1 + e.resistance_aging_factor * (1 - soh))
            if v / 4.0 < V_CUT:
                break
            qs.append(1.0 - soc); vs.append(v / 4.0)
            a1, a2 = math.exp(-dt / (r1 * c1)), math.exp(-dt / (r2 * c2))
            v1, v2 = a1 * v1 + (1 - a1) * r1 * i, a2 * v2 + (1 - a2) * r2 * i
            soc -= i * dt / (e.eta * r.Q_n * soh)
        q = np.array(qs)
        out[label] = dict(qn=list(q / q[-1]), v=vs)
    Path(out_dir, 'ecm_1c_curve.json').write_text(json.dumps(out))


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--ecm':
        ecm_1c_curve(sys.argv[2]); sys.exit(0)
    main(sys.argv[1] if len(sys.argv) > 1 else 'pybamm_feasibility.json')
