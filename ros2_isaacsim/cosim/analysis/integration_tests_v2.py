"""Minimal integration tests of the new plant models (no GPU; T7 runs on Isaac Sim separately).

Plant under test: measured Orin NX APP-OP computing plant (plant_model.compute_platform=orin_nx)
+ independent ECM of LiPo cells 3-4 (battery_backend=independent_ecm); controllers: corrected
battery nominal (cells 1-2) + Orin nominal computing parameters (seed-8 fit).

Inputs: the EVIS recordings of the validation seed (logs/cosim/orin_recordings/*_s9: measured
motion per control period + EVIS events per batch), replayed open loop (the motion and the
events do not depend on the plant), and the synthetic backend for closed-loop checks.

T1 fixed speed + frequency      plant outputs = table lookup of the measured events, flags
T2 high workload                beyond the measured N: value held (no extrapolation), flagged
T3 CPU frequency switching      outputs change at period boundaries only, monotone in f
T4 battery SOC / SOH dynamics   SOC = coulomb count on Q_act, rest OCV = cell-3/4 table, SOH loss > 0
T5 power / energy consistency   P = V I, E = sum P dt, subsystem sum
T6 ground-truth isolation       controllers see no plant model / truth

    python cosim/analysis/integration_tests_v2.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DARO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DARO))

from envs.robot_env import set_battery_nominal, set_platform_nominal, CPU_FREQ_GHZ  # noqa: E402

set_battery_nominal('corrected')
set_platform_nominal('orin_nx')

from cosim.plant import CoSimPlant, PeriodMeasurement, plant_config, SensorBus  # noqa: E402
from cosim.orin_compute import OrinTable, TABLES, LEVEL_KHZ  # noqa: E402
from cosim import plant_variants as pv  # noqa: E402
from cosim.analysis.independence_tests import load_replay, summarize  # noqa: E402

NEW = dict(compute_platform='orin_nx', battery_backend='independent_ecm')
REC = DARO / 'logs' / 'cosim' / 'orin_recordings'
OUT = DARO / 'logs' / 'cosim' / 'integration_v2'
RESULTS = []


def check(test, name, ok, detail=''):
    RESULTS.append(dict(test=test, check=name, ok=bool(ok), detail=str(detail)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {test} {name} {detail}")


def replay(periods, levels, variant=NEW, soc0=0.9, soh0=0.9, scale_events=1.0):
    plant = CoSimPlant(plant_config(battery_obs='bms', battery_realism=False), soc0, soh0, 1e5, None, variant)
    plant.reset(0)
    rows = []
    for k, p in enumerate(periods):
        cold, hot = plant.motor_power_sample(p['v'], p['a'])
        bs = [dict(b, n_events=int(b['n_events'] * scale_events)) for b in p['bs']]
        m = PeriodMeasurement(t_start=p['t_start'], dt=p['dt'], distance_m=p['dist'], speed_mean=p['v'],
                              accel=p['a'], motor_w=hot, motor_cold_w=cold, v_cmd=p['v'], batches=bs,
                              extra=dict(yaw_rate_mean=p['yaw']))
        obs, r, term, trunc, info = plant.step(m, float(CPU_FREQ_GHZ[levels(k)]))
        info['q_act'] = float(plant.env.battery.Q_act)
        info['n_mean'] = float(np.mean([b['n_events'] for b in bs]))
        rows.append(info)
        if term or trunc:
            break
    return plant, rows


def t1_t2_t3_t5():
    tab = OrinTable(TABLES['cpu'])
    for c in ('low', 'medium', 'high'):
        periods, meta = load_replay(REC / f'{c}_s9')
        # T1: fixed level 4 (1.1136 GHz)
        plant, rows = replay(periods, lambda k: 4)
        err_q = max(abs(r['throughput'][1] - tab(r['n_mean'], LEVEL_KHZ[4])['q_op']) for r in rows)
        err_p = max(abs(r['compute_power_w'] - tab(r['n_mean'], LEVEL_KHZ[4])['p_in_w']) for r in rows)
        check('T1', f'{c}: q_OP = table(N, f)', err_q < 1e-9, f'max err {err_q:.1e}')
        check('T1', f'{c}: P = table(N, f)', err_p < 1e-9, f'max err {err_p:.1e}')
        check('T1', f'{c}: APP-DT flagged missing, QoS on APP-OP', all(r['app_dt_missing'] for r in rows)
              and all(r['throughput'][0] == r['throughput'][1] for r in rows))
        check('T1', f'{c}: 25 batches every period', all(r['n_batches'] == 25 for r in rows))
        s = summarize(rows, plant)
        # T5
        check('T5', f'{c}: P_load = V I', s['err_PVI'] < 1e-9, f"{s['err_PVI']:.1e}")
        check('T5', f'{c}: SOC drop = I dt / Q_act', s['err_soc'] < 1e-9, f"{s['err_soc']:.1e}")
        check('T5', f'{c}: power = motor + compute', max(abs(r['power_w'] - r['motor_power_w'] - r['compute_power_w'])
                                                       for r in rows) < 1e-9)
        # T3: DVFS schedule 10, 7, 4, 0 per 10 periods
        sched = (10, 7, 4, 0)
        plant3, rows3 = replay(periods, lambda k: sched[(k // 10) % 4])
        khz = [r['orin_khz'] for r in rows3]
        ok_map = all(khz[k] == LEVEL_KHZ[sched[(k // 10) % 4]] for k in range(len(rows3)))
        check('T3', f'{c}: Orin frequency follows the request each period', ok_map)
        # monotone in f at equal N (same period evaluated at every level)
        mono = True
        for r in rows3[::7]:
            q = [tab(r['n_mean'], k)['q_op'] for k in LEVEL_KHZ]
            p = [tab(r['n_mean'], k)['p_in_w'] for k in LEVEL_KHZ]
            mono &= bool(np.all(np.diff(q) > 0)) and bool(np.all(np.diff(p) > -0.05))
        check('T3', f'{c}: throughput increases with f, power non-decreasing (+-0.05 W)', mono)
    # T2: high workload, events x2 (beyond the measured range)
    periods, _ = load_replay(REC / 'high_s9')
    fast = [p for p in periods if p['v'] > 4.5]
    plant, rows = replay(fast, lambda k: 10, scale_events=2.0)
    beyond = [r for r in rows if r['n_mean'] > tab.n_max]
    held = all(abs(r['throughput'][1] - tab(tab.n_max, LEVEL_KHZ[10])['q_op']) < 1e-9 for r in beyond)
    check('T2', 'events x2 at 5 m/s: periods beyond measured N flagged', len(beyond) > 0
          and all(r['orin_n_beyond_measured'] for r in beyond), f'{len(beyond)}/{len(rows)} periods, '
          f'N max measured {tab.n_max:.0f}')
    check('T2', 'beyond measured N: value held at the last node (no extrapolation)', held)
    plant, rows = replay(fast, lambda k: 10)
    check('T2', 'recorded 5 m/s high workload inside the measured range',
          not any(r['orin_n_beyond_measured'] for r in rows), f"N max {max(r['n_mean'] for r in rows):.0f}")


def t4():
    from cosim.clock import SimClock
    from cosim.env import DaroCoSimEnv, SyntheticBackend
    from cosim.controllers import make_controller
    for soh in (1.0, 0.8):
        clock = SimClock()
        env = DaroCoSimEnv(SyntheticBackend(clock, complexity=2.0, seed=0),
                           plant_config(battery_obs='bms', battery_realism=False), clock, plant_model=NEW)
        ctrl = make_controller(dict(type='fixed', speed=3.0, cpu_frequency_ghz=1.1136), env.plant_cfg, 0)
        obs, info0 = env.reset(seed=0, scenario=dict(soc_init=0.7, soh_init=soh, mission_distance_m=1500.0,
                                                    max_time_s=900.0))
        b = env.plant.env.battery
        table = pv.OcvTable(pv.INDEPENDENT_BATTERY)
        check('T4', f'SOH {soh}: plant battery is the cell-3/4 ECM', type(b).__name__ == 'LipoOcvECMBattery'
              and 'pulse_fit:battery_plant_independent' in b.ecm.source, b.ecm.source)
        check('T4', f'SOH {soh}: rest voltage = cell-3/4 OCV table', abs(float(obs[5]) - table(0.7, soh)) < 1e-3,
              f'{float(obs[5]):.4f} vs {table(0.7, soh):.4f}')
        ctrl.reset(env.sensors)
        rows = []
        while True:
            obs, r, term, trunc, info = env.step(ctrl.act(obs, env.k))
            rows.append(info)
            if term or trunc:
                break
        I = np.array([x['current_a'] for x in rows])
        dt = np.array([x['dt_s'] for x in rows])
        drop = 0.7 - rows[-1]['soc_true']
        pred = float(np.sum(I * dt)) / (b.ecm.eta * b.Q_act)
        check('T4', f'SOH {soh}: SOC drop = coulomb count on Q_act = SOH Q_n', abs(drop - pred) < 1e-9,
              f'{drop:.5f} vs {pred:.5f}')
        check('T4', f'SOH {soh}: terminal voltage below OCV under load',
              all(x['voltage_v'] < x['ocv_v'] for x in rows))
        check('T4', f'SOH {soh}: mission completed', rows[-1]['termination'] == 'completed', rows[-1]['termination'])


def t6():
    import re
    from cosim.clock import SimClock
    from cosim.env import DaroCoSimEnv, SyntheticBackend
    from cosim.controllers import make_controller
    for f in [ROOT / 'cosim' / 'controllers.py', DARO / 'methods' / 'lag_rls.py', DARO / 'methods' / 'baselines.py',
              DARO / 'methods' / 'soh_estimator.py', DARO / 'methods' / 'degradation_aware.py']:
        check('T6', f'{f.name}: no reference to the plant models',
              not re.search(r'plant_variants|CoSimPlant|plant_model|orin_compute|OrinTable|battery_plant_independent',
                            f.read_text()))
    clock = SimClock()
    env = DaroCoSimEnv(SyntheticBackend(clock, complexity=2.0, seed=0),
                       plant_config(battery_obs='bms', battery_realism=True), clock, plant_model=NEW)
    ctrl = make_controller(dict(type='policy', policy='DA-Lag-RLS (w=16000)'), env.plant_cfg, 0)
    obs, _ = env.reset(seed=0, scenario=dict(soc_init=0.6, soh_init=0.9, mission_distance_m=60.0, max_time_s=200.0))
    ctrl.reset(env.sensors)
    soh_obs = []
    while True:
        obs, r, term, trunc, info = env.step(ctrl.act(obs, env.k))
        soh_obs.append(float(obs[3]))
        if term or trunc:
            break
    check('T6', 'obs SOH channel constant 1 (BMS mode)', max(soh_obs) == 1.0 and min(soh_obs) == 1.0)
    check('T6', 'plant_model keys absent from the controller config',
          not any(k in ctrl.cfg for k in pv.DEFAULT_PLANT_MODEL) and 'plant_model' not in ctrl.cfg)
    est = ctrl.policy.soh_est
    check('T6', "controller's battery = corrected nominal (cells 1-2), plant's = cells 3-4",
          'battery_nominal_corrected' in est.ecm.source and 'battery_plant_independent' in env.plant.env.battery.ecm.source,
          f'{est.ecm.source} / {env.plant.env.battery.ecm.source}')
    try:
        _ = env.sensors.battery
        check('T6', 'SensorBus.battery refused', False)
    except PermissionError:
        check('T6', 'SensorBus.battery refused', True)
    keys = set().union(*[set(x) for x in env.sensors.trajectory])
    check('T6', 'SensorBus exposes the whitelist only', keys == set(SensorBus.SENSOR_KEYS), sorted(keys))


def main():
    t1_t2_t3_t5()
    t4()
    t6()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'results.json').write_text(json.dumps(RESULTS, indent=1))
    n_ok = sum(r['ok'] for r in RESULTS)
    lines = ['# Integration tests v2 (offline, auto-generated)', '', f'{n_ok}/{len(RESULTS)} checks passed.', '',
             '| test | check | ok | detail |', '|---|---|---|---|']
    lines += [f"| {r['test']} | {r['check']} | {'PASS' if r['ok'] else 'FAIL'} | {r['detail']} |" for r in RESULTS]
    (OUT / 'results.md').write_text('\n'.join(lines) + '\n')
    print(f'{n_ok}/{len(RESULTS)} checks passed')
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
