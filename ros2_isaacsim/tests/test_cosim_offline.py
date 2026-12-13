#!/usr/bin/env python3
"""Offline tests of the co-simulation (no Isaac Sim, no GPU): clock, event batching,
computing model, battery integration, ground-truth isolation, reset, wall-clock
independence, backward compatibility with RobotEnv, controller integration.

    $ISAAC_PYTHON tests/test_cosim_offline.py        (or any Python with numpy/scipy/yaml)
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pc'))

from cosim.clock import SimClock, check_batches  # noqa: E402
from cosim.plant import (CoSimPlant, EventComputeModel, PeriodMeasurement, SensorBus,  # noqa: E402
                         freq_to_level, plant_config, EVENT_DTYPE)
from cosim.env import DaroCoSimEnv, SyntheticBackend  # noqa: E402
from cosim.controllers import FixedController, ScheduleController, PolicyController  # noqa: E402
from daro_hil.events import Batcher  # noqa: E402
from envs.robot_env import (RobotEnv, ECMParams, StressParams, CPU_FREQ_GHZ, events_per_batch,  # noqa: E402
                            util_compute_power, compute_throughput, cpu_utilization)
from envs.test_env import make_robot  # noqa: E402

RESULTS = []


def check(name, cond, detail=''):
    RESULTS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


def run_episode(env, ctrl, scen, seed=0, max_steps=10_000):
    obs, info0 = env.reset(seed=seed, scenario=scen)
    ctrl.reset(env.sensors)
    rows = []
    for _ in range(max_steps):
        a = ctrl.act(obs, env.k * env.clock.control_dt)
        obs, r, term, trunc, info = env.step(a)
        rows.append(info)
        if term or trunc:
            break
    return info0, rows


# ---------------------------------------------------------------------------------------
def test_clock():
    print('test_clock')
    c = SimClock()
    check('control period = 60 frames', c.control_frames == 60)
    check('planner every 10 control steps', c.planner_every == 10)
    check('25 batches per control period', c.batches_per_control == 25)
    for bad in (dict(control_dt=1.01), dict(planner_dt=2.5), dict(batch_dt=0.03)):
        try:
            SimClock(**bad)
            check(f'reject {bad}', False)
        except ValueError:
            check(f'reject {bad}', True)


def test_batcher_60hz_40ms():
    print('test_batcher_60hz_40ms')
    rng = np.random.default_rng(1)
    b = Batcher(0.04, EVENT_DTYPE)
    b.t_start = 0.0
    out, n_in = [], 0
    T = 600.0
    nf = int(T * 60)
    for k in range(1, nf + 1):
        t = k / 60.0
        n = 0 if (k // 120) % 5 == 0 else int(rng.integers(0, 500))   # empty stretches
        ts = np.sort(t - rng.uniform(0, 1 / 60, n))
        z = np.zeros(n, np.uint16)
        ps = np.ones(n, np.int8)
        n_in += n
        out += b.push(ts, z, z, ps, t)
    starts = np.array([s for s, _ in out])
    counts = np.array([e.size for _, e in out])
    check('number of batches = T / 40 ms', len(out) == int(round(T / 0.04)), f'{len(out)}')
    check('batch starts exact grid', np.allclose(starts, 0.04 * np.arange(len(out)), atol=1e-9))
    check('events conserved (none lost/duplicated)', counts.sum() == n_in, f'{counts.sum()} vs {n_in}')
    check('empty batches kept', (counts == 0).sum() > 0, f'{(counts == 0).sum()} empty')
    ok = all(((e['t'] >= -1e-6) & (e['t'] < 0.04 + 1e-6)).all() for _, e in out)
    check('event times inside their window', ok)
    # every 1 s window: 25 batches
    per_s = [sum(1 for s in starts if k <= s < k + 1 - 1e-9) for k in range(int(T))]
    check('25 batches in every 1 s window', set(per_s) == {25})
    # restart (reset) drops nothing new, starts a fresh grid
    b.t_start = 1000.0
    out2 = b.push(np.array([1000.01]), np.zeros(1, np.uint16), np.zeros(1, np.uint16),
                  np.ones(1, np.int8), 1000.05)
    check('restart: fresh grid at t0', len(out2) == 1 and abs(out2[0][0] - 1000.0) < 1e-12)


def test_compute_model_equivalence():
    print('test_compute_model_equivalence')
    robot = make_robot(plant_config())
    m = EventComputeModel(robot)
    err_p = err_q = err_u = 0.0
    for c in (1.0, 2.0, 3.0):
        for v in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
            for f in CPU_FREQ_GHZ[::3]:
                r = m.evaluate(v, f, events_per_batch(v, c))
                err_p = max(err_p, abs(r.compute_power_w - util_compute_power(v, f, c, robot)))
                err_q = max(err_q, abs(r.throughput[0] - compute_throughput(v, f, c)))
                err_u = max(err_u, abs(r.cpu_util - cpu_utilization(v, f, c, max(robot.qos_ref))))
    check('N = table N(v,c): power = util_compute_power', err_p < 1e-6, f'max err {err_p:.2e} W')
    check('N = table N(v,c): throughput = compute_throughput', err_q < 1e-6, f'max err {err_q:.2e}')
    check('N = table N(v,c): utilization = cpu_utilization', err_u < 1e-9, f'max err {err_u:.2e}')
    r_lo = m.evaluate(3.0, 1.0, 10_000)
    r_hi = m.evaluate(3.0, 1.0, 60_000)
    check('more events -> more busy load, lower throughput',
          r_hi.busy_ghz > r_lo.busy_ghz and r_hi.throughput[0] < r_lo.throughput[0])
    check('throughput is not the 25 batch/s generation rate', abs(r_lo.throughput[0] - 25.0) > 0.5,
          f'thr={r_lo.throughput[0]:.1f}')
    check('DVFS: request maps to lowest level >= f', freq_to_level(1.0) == int(np.searchsorted(CPU_FREQ_GHZ, 1.0))
          and freq_to_level(99) == len(CPU_FREQ_GHZ) - 1 and freq_to_level(0) == 0)


def _measure(v, dt=1.0, n=20_000, t=0.0, motor=None, plant=None):
    if motor is None:
        motor = plant.motor_power_sample(v, 0.0)
    cold, hot = motor
    batches = [dict(t_start=t + k * 0.04, t_end=t + (k + 1) * 0.04, n_events=n, n_on=n // 2,
                    n_off=n - n // 2, proc_ms=0.0) for k in range(25)]
    return PeriodMeasurement(t_start=t, dt=dt, distance_m=v * dt, speed_mean=v, accel=0.0,
                             motor_w=hot, motor_cold_w=cold, v_cmd=v, batches=batches)


def test_battery_energy_consistency():
    print('test_battery_energy_consistency')
    p = CoSimPlant(plant_config(battery_realism=False), 1.0, 1.0, 10_000.0)
    p.reset(0)
    eta = p.env.ecm_params.eta
    max_pv = max_soc = max_cell = 0.0
    e_cell = e_term = 0.0
    for k in range(300):
        v = 3.0
        soc0 = p.env.battery.soc
        q_act = p.env.battery.Q_act
        obs, r, term, trunc, info = p.step(_measure(v, t=float(k), plant=p), 1.4208)
        pv = info['voltage_v'] * info['current_a']
        max_pv = max(max_pv, abs(pv - info['power_w']) / info['power_w'])
        max_soc = max(max_soc, abs((soc0 - info['soc_true']) - info['current_a'] * info['dt_s'] / (eta * q_act)))
        max_cell = max(max_cell, abs(info['cell_energy_j'] - info['current_a'] * info['ocv_v'] * info['dt_s']))
        e_cell += info['cell_energy_j']
        e_term += info['terminal_energy_j']
    check('P_load = V_terminal * I (constant-power ECM)', max_pv < 1e-9, f'max rel err {max_pv:.1e}')
    check('SOC drop = I dt / (eta Q_act)', max_soc < 1e-12, f'max err {max_soc:.1e}')
    check('cell energy = OCV I dt', max_cell < 1e-9)
    check('subsystem sum: power = motor + compute', abs(info['power_w'] - info['motor_power_w']
                                                         - info['compute_power_w']) < 1e-9)
    check('cell-side energy > terminal-side energy (ECM losses)', e_cell > e_term,
          f'cell {e_cell / 1e3:.2f} kJ, terminal {e_term / 1e3:.2f} kJ, loss {100 * (1 - e_term / e_cell):.2f} %')
    check('totals accumulate', abs(info['total_energy_j'] - e_cell) < 1e-6
          and abs(info['total_terminal_energy_j'] - e_term) < 1e-6)
    check('polarization states finite and positive', info['v1_v'] > 0 and info['v2_v'] > 0)


def test_soh_levels():
    print('test_soh_levels')
    res = {}
    for soh in (1.0, 0.9, 0.8):
        p = CoSimPlant(plant_config(battery_realism=False), 0.9, soh, 10_000.0)
        p.reset(0)
        b = p.env.battery
        r0 = b._resistance()
        for k in range(120):
            obs, r, term, trunc, info = p.step(_measure(3.0, t=float(k), plant=p), 1.4208)
        res[soh] = dict(q=b.Q_act, drop=0.9 - info['soc_true'], v=info['voltage_v'], r0=r0,
                        obs_soh=float(obs[3]), i=info['current_a'])
    q_ok = all(abs(res[s]['q'] - s * res[1.0]['q']) < 1e-9 for s in res)
    check('Q_act = SOH x Q_n', q_ok)
    ratio = res[0.8]['drop'] / res[1.0]['drop']
    check('SOC drop scales ~ 1/SOH (same load)', 1.2 < ratio < 1.32, f'drop ratio 0.8/1.0 = {ratio:.3f}')
    check('R0 increases with ageing', res[0.8]['r0'] > res[0.9]['r0'] > res[1.0]['r0'],
          f"R0 {res[1.0]['r0']*1e3:.1f}/{res[0.9]['r0']*1e3:.1f}/{res[0.8]['r0']*1e3:.1f} mOhm")
    check('terminal voltage lower when aged', res[0.8]['v'] < res[1.0]['v'],
          f"{res[1.0]['v']:.3f} / {res[0.9]['v']:.3f} / {res[0.8]['v']:.3f} V")


def test_infeasible_power():
    print('test_infeasible_power')
    p = CoSimPlant(plant_config(battery_realism=False), 0.05, 0.8, 10_000.0)
    p.reset(0)
    obs, r, term, trunc, info = p.step(_measure(5.0, plant=p, motor=(3000.0, 3000.0)), 2.0352)
    finite = all(math.isfinite(float(x)) for x in obs)
    check('excess power: episode terminates with battery_limit', term and info['battery_limit'] is not None,
          f"{info['termination']}")
    check('excess power: no NaN / negative current / extra distance',
          finite and info['current_a'] >= 0 and info['delta_distance_m'] == 0.0 and info['energy_j'] == 0.0)
    p = CoSimPlant(plant_config(battery_realism=False), 0.031, 1.0, 10_000.0)
    p.reset(0)
    n = 0
    while True:
        obs, r, term, trunc, info = p.step(_measure(3.0, t=float(n), plant=p), 1.4208)
        n += 1
        if term or trunc or n > 5000:
            break
    check('depletion terminates (low SOC or battery limit), SOC >= 0',
          term and info['soc_true'] >= 0 and info['termination'] in ('low_soc',) or 'battery_limit' in info['termination'],
          f"{info['termination']} after {n} s, SOC {info['soc_true']:.4f}")


def test_ground_truth_isolation():
    print('test_ground_truth_isolation')
    clock = SimClock()
    env = DaroCoSimEnv(SyntheticBackend(clock, complexity=2.0, seed=0), plant_config(), clock)
    obs, info = env.reset(seed=1, scenario=dict(soc_init=0.9, soh_init=0.8, mission_distance_m=50))
    obs, r, term, trunc, info = env.step({'speed': 2.0, 'cpu_frequency': 1.5})
    check('obs SOH is the nominal 1.0 (SOH unknown)', abs(obs[3] - 1.0) < 1e-9 and abs(info['soh_true'] - 0.8) < 1e-12)
    check('obs SOC is the BMS SOC, not the true SOC', abs(obs[2] - info['soc_true']) > 1e-6
          and abs(obs[2] - info['soc_bms']) < 1e-6, f"bms {obs[2]:.5f} true {info['soc_true']:.5f}")
    try:
        env.sensors.battery
        check('SensorBus refuses .battery', False)
    except PermissionError:
        check('SensorBus refuses .battery', True)
    keys = set(env.sensors.trajectory[-1])
    check('SensorBus exposes only whitelisted platform sensors', keys == set(SensorBus.SENSOR_KEYS),
          f'{sorted(keys)}')
    leaked = {'soc', 'soh', 'soc_true', 'soh_true', 'v1_v', 'v2_v', 'ocv_v'} & keys
    check('no battery ground truth in sensors', not leaked)


def test_reset_and_wall_clock_independence():
    print('test_reset_and_wall_clock_independence')
    clock = SimClock()
    scen = dict(soc_init=0.8, soh_init=0.9, mission_distance_m=40)
    sched = ScheduleController([(0, 1.0, 1.0), (5, 3.0, 2.0352), (10, 5.0, 1.4), (15, 1.0, 0.8)])
    env = DaroCoSimEnv(SyntheticBackend(clock, seed=3), plant_config(), clock)
    _i0, a = run_episode(env, sched, scen, seed=5)
    i1, b = run_episode(env, sched, scen, seed=5)          # second episode, same env
    check('reset: second episode starts fresh', abs(i1['soc_true'] - 0.8) < 1e-12 and b[0]['t_s'] == 1.0
          and abs(b[0]['total_energy_j'] - b[0]['energy_j']) < 1e-9)
    env2 = DaroCoSimEnv(SyntheticBackend(clock, seed=3, wall_delay_s=0.002), plant_config(), clock)
    t0 = time.monotonic()
    _i, c = run_episode(env2, sched, scen, seed=5)
    slow = time.monotonic() - t0
    keys = ('t_s', 'distance_m', 'speed_mps', 'events_per_batch', 'power_w', 'soc_true', 'voltage_v',
            'compute_power_w', 'batch_n')
    same = len(a) == len(c) and all(all(x[k] == y[k] for k in keys) for x, y in zip(a, c))
    check('injected wall-clock delays change nothing (same seed)', same,
          f'{len(a)} control steps, slowed run {slow:.1f} s wall')
    check('every control period has 25 complete batches', all(r['batch_ok'] for r in a + c))
    ticks = [k for k, r in enumerate(a) if r['planner_tick']]
    check('planner tick exactly every 10 control steps (10 s sim time)',
          ticks == list(range(0, len(a), 10)), f'ticks at steps {ticks}')


def test_backward_compat_robotenv():
    """Synthetic backend (table events, kinematics) vs the original RobotEnv, steady speed."""
    print('test_backward_compat_robotenv')
    clock = SimClock()
    cfg = plant_config(battery_realism=False)
    scen = dict(soc_init=1.0, soh_init=0.9, mission_distance_m=600)
    env = DaroCoSimEnv(SyntheticBackend(clock, complexity=2.0, seed=0), cfg, clock)
    _i, rows = run_episode(env, FixedController(3.0, 1.4208), scen)
    robot = make_robot(cfg)
    renv = RobotEnv(robot=robot, ecm=ECMParams.default(robot), stress=StressParams(), soc_init=1.0,
                    soh_init=0.9, complexity=2.0, mode='test', complexity_jitter=0.0)
    renv.reset(seed=0, options=dict(mission_distance_m=600))
    ref = []
    while True:
        _o, _r, term, trunc, info = renv.step([3.0, int(np.searchsorted(CPU_FREQ_GHZ, 1.4208 - 1e-9))])
        ref.append(info)
        if term or trunc:
            break
    ss = lambda rs, k: float(np.mean([r[k] for r in rs[20:150]]))   # steady state
    for k in ('motor_power_w', 'compute_power_w', 'power_w', 'current_a'):
        a, b = ss(rows, k), ss(ref, k)
        check(f'steady {k}: co-sim vs RobotEnv', abs(a - b) / b < 0.01, f'{a:.3f} vs {b:.3f}')
    a, b = ss(rows, 'throughput'.replace('throughput', 'qos_violation')), ss(ref, 'qos_violation')
    check('steady QoS violation equal', abs(a - b) < 0.02, f'{a:.3f} vs {b:.3f}')
    ta, tb = rows[-1]['t_s'], ref[-1]['t_s']
    ea, eb = rows[-1]['total_energy_j'], ref[-1]['total_energy_j']
    check('mission time / energy within 2 %', abs(ta - tb) / tb < 0.02 and abs(ea - eb) / eb < 0.02,
          f'T {ta:.0f}/{tb:.0f} s, E {ea / 1e3:.2f}/{eb / 1e3:.2f} kJ')


def test_daro_controller_smoke():
    print('test_daro_controller_smoke')
    clock = SimClock()
    cfg = plant_config()
    env = DaroCoSimEnv(SyntheticBackend(clock, complexity=2.0, seed=0), cfg, clock)
    scen = dict(soc_init=0.6, soh_init=0.9, mission_distance_m=300)
    ok = {}
    for name in ('DA-Lag-RLS (w=16000)', 'BA-EPD', 'QoS-EPD'):
        ctrl = PolicyController(name, cfg, seed=0)
        _i, rows = run_episode(env, ctrl, scen, seed=0)
        ok[name] = rows[-1]['termination']
        vs = [r['v_cmd'] for r in rows]
        check(f'{name}: completes, commands in range', rows[-1]['termination'] == 'completed'
              and min(vs) >= 0.5 - 1e-9 and max(vs) <= 5.0 + 1e-9,
              f"T={rows[-1]['t_s']:.0f}s v_cmd {min(vs):.2f}-{max(vs):.2f} SOC_end {rows[-1]['soc_true']:.3f}")
    try:
        env.privileged = False
        ctrl = PolicyController('DA-Lag-RLS (w=16000)', dict(cfg, lag_soh='truth'), seed=0)
        run_episode(env, ctrl, scen, seed=0, max_steps=3)
        check('privileged (true-SOH) controller refused without privileged_sensors', False)
    except PermissionError:
        check('privileged (true-SOH) controller refused without privileged_sensors', True)


def test_plant_variants():
    print('test_plant_variants')
    from cosim import plant_variants as pv
    # throughput table reproduces every digitised cell; fit vs table differ (different model)
    tt = pv.ThroughputTable()
    rows = [ln for ln in (ROOT / 'cosim' / 'data' / 'throughput_table.csv').read_text().splitlines()
            if ln and not ln.startswith('#')][1:]
    err = 0.0
    for r in rows:
        vals = r.split(',')
        f = float(vals[0]) / 1000.0
        for j, x in enumerate(vals[1:]):
            if x:
                err = max(err, abs(tt(j + 1.0, f, 3.0) - float(x)))
    check('throughput table reproduces digitised data', err < 1e-9, f'max err {err:.2e}')
    check('throughput table monotone in f at s=3', all(
        tt(3.0, CPU_FREQ_GHZ[i + 1], 3.0) >= tt(3.0, CPU_FREQ_GHZ[i], 3.0) - 1e-9 for i in range(10)))
    ocv = pv.OcvTable()
    check('LiPo pack OCV range plausible (4S, 12-17 V)', 12.0 < ocv(0.0, 1.0) < ocv(0.5, 1.0) < ocv(1.0, 1.0) < 17.0,
          f'{ocv(0.0, 1.0):.2f}/{ocv(0.5, 1.0):.2f}/{ocv(1.0, 1.0):.2f} V')
    # nominal plant_model == no plant_model (bitwise)
    m = _measure(3.0, motor=(8.0, 8.4))
    outs = []
    for pm in (None, {}, dict(pv.DEFAULT_PLANT_MODEL)):
        pl = CoSimPlant(plant_config(), 0.8, 0.9, 1e4, None, pm)
        pl.reset(0)
        outs.append(pl.step(m, 2.0352)[4])
    check('nominal plant_model identical to default', all(
        o['voltage_v'] == outs[0]['voltage_v'] and o['soc'] == outs[0]['soc'] for o in outs))
    # battery swap carries the state and changes only the OCV
    pl = CoSimPlant(plant_config(), 0.8, 0.9, 1e4, None, dict(battery_backend='lipo_ocv_ecm'))
    pl.reset(0)
    b = pl.env.battery
    check('lipo_ocv_ecm: state carried (SOC, SOH, cell)', isinstance(b, pv.LipoOcvECMBattery)
          and abs(b.soc - 0.8) < 1e-12 and abs(b.soh - 0.9) < 1e-12)
    info = pl.step(m, 2.0352)[4]
    check('lipo_ocv_ecm: higher OCV -> lower current, same power', info['current_a'] < outs[0]['current_a']
          and abs(info['power_w'] - outs[0]['power_w']) < 1e-9,
          f"I {info['current_a']:.3f} vs {outs[0]['current_a']:.3f} A")
    pl = CoSimPlant(plant_config(), 0.8, 0.9, 1e4, None, dict(battery_capacity_scale=0.9, motor_scale=1.2,
                                                               motor_const_w=1.0))
    pl.reset(0)
    check('capacity scale applied to true capacity', abs(pl.env.battery.Q_act - 0.81 * pl.robot.Q_n) < 1e-6)
    info = pl.step(m, 2.0352)[4]
    check('motor perturbation applied', abs(info['motor_power_w'] - (1.2 * m.motor_w + 1.0)) < 1e-9)
    # the controller never receives plant_model
    clock = SimClock()
    env = DaroCoSimEnv(SyntheticBackend(clock, seed=0), plant_config(), clock,
                       plant_model=dict(compute_power='measured', battery_backend='lipo_ocv_ecm'))
    env.reset(0, dict(soc_init=0.8, soh_init=0.9, mission_distance_m=20))
    ctrl = PolicyController('DA-Lag-RLS (w=16000)', env.plant_cfg, 0)
    check('plant_model not in controller config', 'plant_model' not in ctrl.cfg
          and 'battery_backend' not in ctrl.cfg and ctrl.policy._p_nom.compute_model != 'measured'
          and env.plant.robot.compute_model == 'measured')


def test_corrected_battery_and_orin():
    print('test_corrected_battery_and_orin')
    import envs.robot_env as re_
    from cosim import plant_variants as pv
    # default stays legacy; switching changes _voc and the ECM, switching back restores both
    v_leg, r_leg = re_._voc(0.6, 0.9), ECMParams.default().values(0.5)[0]
    re_.set_battery_nominal('corrected')
    try:
        v_cor, r_cor = re_._voc(0.6, 0.9), ECMParams.default().values(0.5)[0]
    finally:
        re_.set_battery_nominal('legacy')
    check('battery nominal default legacy, corrected differs, switch reversible',
          re_._voc(0.6, 0.9) == v_leg and ECMParams.default().values(0.5)[0] == r_leg and v_cor > v_leg + 0.3,
          f'_voc(0.6,0.9) legacy {v_leg:.3f} V, corrected {v_cor:.3f} V')
    # independent plant battery: different cells (3-4) from the controllers' nominal (1-2)
    import json as _json
    dn = _json.loads(re_.CORRECTED_NOMINAL_PATH.read_text())
    di = _json.loads(pv.INDEPENDENT_BATTERY.read_text())
    check('independent battery uses cells disjoint from the nominal',
          set(dn.get('cells', [1, 2])).isdisjoint(di.get('cells', [3, 4])) and dn['ocv_pack_v'] != di['ocv_pack_v'])
    m = _measure(3.0, motor=(8.0, 8.4))
    pl = CoSimPlant(plant_config(), 0.8, 0.9, 1e4, None, dict(battery_backend='independent_ecm'))
    pl.reset(0)
    b = pl.env.battery
    info = pl.step(m, 2.0352)[4]
    check('independent_ecm: state carried, pack voltage plausible',
          abs(b.soc - 0.8) < 1e-3 and abs(b.soh - 0.9) < 1e-12 and 13.0 < info['voltage_v'] < 17.0,
          f"V {info['voltage_v']:.2f}")
    # Orin computing plant: table lookup, no extrapolation beyond measured N, flags set
    from cosim.orin_compute import OrinComputeModel, OrinTable, TABLES
    if not Path(TABLES['cpu']).exists():
        check('Orin table present', False, str(TABLES['cpu']))
        return
    t = OrinTable(TABLES['cpu'])
    k0 = int(t.khz[0])
    nd = t.nodes[k0]
    check('Orin table reproduces its nodes', all(abs(t(n, k0)['q_op'] - q) < 1e-9 for n, q in zip(nd['n'], nd['q_op'])
                                                 if t.n_min <= n <= t.n_max))
    big = t(10 * t.n_max, t.khz[-1])
    check('Orin table held (not extrapolated) beyond measured N',
          big['n_beyond_measured'] and abs(big['q_op'] - t(t.n_max, t.khz[-1])['q_op']) < 1e-9)
    check('Orin q_op increases with frequency at mid N',
          t(0.5 * (t.n_min + t.n_max), t.khz[-1])['q_op'] > t(0.5 * (t.n_min + t.n_max), t.khz[0])['q_op'])
    pl = CoSimPlant(plant_config(), 0.8, 0.9, 1e4, None, dict(compute_platform='orin_nx'))
    pl.reset(0)
    info = pl.step(m, 2.0352)[4]
    check('orin_nx plant: extra fields, APP-DT flagged missing',
          info.get('compute_platform') == 'orin_nx_cpu' and info.get('app_dt_missing') is True
          and info.get('orin_khz') == 1984000, f"P_compute keys ok, khz {info.get('orin_khz')}")



def test_soh_prior_and_robust_budget():
    print('test_soh_prior_and_robust_budget')
    import envs.robot_env as re_
    from methods.lag_rls import LagRLSEPD
    from envs.test_env import make_robot
    cfg = plant_config(battery_obs='bms', battery_realism=False)
    obs = np.zeros(12, np.float32)
    obs[2], obs[5], obs[7] = 0.5, 15.0, 1.0
    def policy(**kw):
        p = LagRLSEPD(make_robot(cfg), dict(cfg, **kw))
        p.soh_est.update(obs)
        p._soc, p._soh = float(obs[2]), p.soh_est.soh
        return p
    base = policy()
    check('defaults: estimator prior 1.0, point budget', base.soh_est.soh == 1.0 and base.soh_budget == 'point')
    pr = policy(soh_prior=0.85)
    check('historical prior held while the gate is closed', pr.soh_est.soh == 0.85 and not pr.soh_est.released)
    rb = policy(soh_prior=0.85, soh_prior_unc=0.05, soh_budget='robust')
    pt = policy(soh_prior=0.85)
    pt._soh = 0.85
    e_pt, e_rb = pt._usable_energy_j(0.05), rb._usable_energy_j(0.05)
    from methods.soh_budget import usable_energy_at
    e_lo = usable_energy_at(rb.p.Q_n, 0.5, 0.5, 0.80, 0.05)
    check('robust budget = minimum over the interval (<= point budget)', e_rb <= e_pt + 1e-9
          and abs(e_rb - e_lo) < 1e-6, f'point {e_pt/1e3:.1f} kJ, robust {e_rb/1e3:.1f} kJ')
    check('robust SOC re-derived per SOH from the BMS count', usable_energy_at(1.0, 0.6, 0.4, 0.8, 0.0)
          < usable_energy_at(1.0, 0.6, 0.4, 1.0, 0.0))


if __name__ == '__main__':
    t0 = time.time()
    for fn in (test_clock, test_batcher_60hz_40ms, test_compute_model_equivalence,
               test_battery_energy_consistency, test_soh_levels, test_infeasible_power,
               test_ground_truth_isolation, test_reset_and_wall_clock_independence,
               test_backward_compat_robotenv, test_daro_controller_smoke, test_plant_variants,
               test_corrected_battery_and_orin, test_soh_prior_and_robust_budget):
        fn()
    n_fail = sum(1 for _n, ok, _d in RESULTS if not ok)
    print(f'\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed in {time.time() - t0:.1f} s')
    sys.exit(1 if n_fail else 0)
