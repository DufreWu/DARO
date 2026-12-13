#!/usr/bin/env python3
"""Evaluate the Isaac Sim system tests (cosim/run_system_tests.sh output).

    python3 cosim/analysis/system_tests.py logs/cosim/system_tests

Writes results.json and results.md into the test directory. Every check prints the
measured values; PASS/FAIL criteria are stated next to each check.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))
from cosim.plant import EventComputeModel, plant_config  # noqa: E402
from envs.robot_env import (ECMParams, RobotParams, motor_power_cold, CPU_FREQ_GHZ)  # noqa: E402
from envs.test_env import make_robot  # noqa: E402

RES = []
LINES = []


def say(s=''):
    print(s)
    LINES.append(s)


def check(test, name, ok, detail=''):
    RES.append(dict(test=test, check=name, ok=bool(ok), detail=detail))
    say(f"- [{'PASS' if ok else 'FAIL'}] **{test}** {name}: {detail}")


def load(root: Path, name: str):
    d = root / name
    if not (d / 'meta.json').exists():
        return None
    meta = json.loads((d / 'meta.json').read_text())
    c = pd.read_csv(d / 'control.csv') if (d / 'control.csv').exists() else pd.DataFrame()
    b = pd.read_csv(d / 'batches.csv') if (d / 'batches.csv').exists() else pd.DataFrame()
    f = pd.read_csv(d / 'frames.csv') if (d / 'frames.csv').exists() else pd.DataFrame()
    return dict(meta=meta, c=c, b=b, f=f)


def run_ok(test, r):
    if r is None:
        check(test, 'run exists', False, 'no log')
        return False
    m = r['meta']
    ok = 'finished' in m and 'error' not in m and 'close_error' not in m
    check(test, 'run finished without exception', ok,
          f"episodes={len(m.get('episodes', []))} error={m.get('error')} close_error={m.get('close_error')}")
    return ok


def t1(root):
    r = load(root, 't1_init_reset')
    if not run_ok('T1', r):
        return
    m, c = r['meta'], r['c']
    eps = m['episodes']
    check('T1', 'two episodes completed to max_time', len(eps) == 2 and all(e['termination'] == 'max_time' for e in eps),
          str([e['termination'] for e in eps]))
    for e in eps:
        ini = e['initial']
        check('T1', f"episode {e['episode']} initial state", abs(ini['soc_true'] - 0.9) < 1e-12
              and abs(ini['soh_true'] - 1.0) < 1e-12, f"SOC0={ini['soc_true']} SOH0={ini['soh_true']} cell={ini['cell']}")
    for ep, g in c.groupby('episode'):
        g0 = g.iloc[0]
        check('T1', f'episode {ep} starts from zero time/distance/energy',
              abs(g0['t_s'] - 1.0) < 1e-9 and g0['distance_m'] < 2.5 and abs(g0['total_energy_j'] - g0['energy_j']) < 1e-6,
              f"t={g0['t_s']} d={g0['distance_m']:.3f} E={g0['total_energy_j']:.2f} J speed0={g0['speed_mps']:.3f}")
    e0, e1 = (c[c['episode'] == k] for k in (0, 1))
    if len(e0) == len(e1):
        dd = np.abs(e0['distance_m'].to_numpy() - e1['distance_m'].to_numpy()).max()
        ds = np.abs(e0['soc_true'].to_numpy() - e1['soc_true'].to_numpy()).max()
        check('T1', 'same action -> similar trajectories (new seed, new cell, other route section)',
              dd < 0.5, f'max |d0-d1| = {dd:.3f} m, max |SOC0-SOC1| = {ds:.2e}')
    check('T1', 'EVIS realigned per episode (all batches complete)', all(e['all_batches_complete'] for e in eps))


def t2(root):
    r = load(root, 't2_static')
    if not run_ok('T2', r):
        return
    c, b = r['c'], r['b']
    p = RobotParams()
    check('T2', 'rover at rest', c['speed_max'].max() < 0.02, f"max speed {c['speed_max'].max():.4f} m/s")
    check('T2', 'motor idle power = motor_base_w (P(v=0))', np.allclose(c['motor_power_w'], p.motor_base_w, atol=0.02),
          f"{c['motor_power_w'].mean():.4f} W (model {p.motor_base_w} W)")
    n = b['n_events']
    say(f"  static background events/batch: mean {n.mean():.0f}, median {n.median():.0f}, p95 {n.quantile(.95):.0f}, "
        f"max {n.max()}, ON frac {b['n_on'].sum() / max(n.sum(), 1):.3f}")
    check('T2', 'static background events small vs moving workload (< 5 % of 12k)', n.mean() < 600,
          f'mean {n.mean():.0f} events/batch')
    say(f"  compute power {c['compute_power_w'].mean():.3f} W at {c['cpu_ghz'].iloc[0]:.4f} GHz, "
        f"util {c['cpu_util'].mean():.4f}, current {c['current_a'].mean():.4f} A, voltage {c['voltage_v'].iloc[-1]:.4f} V")
    eta = ECMParams.default(RobotParams()).eta
    soc_pred = 0.9 - np.cumsum(c['current_a'] * c['dt_s']) / (eta * RobotParams().Q_n * 1.0)
    err = np.abs(soc_pred - c['soc_true']).max()
    check('T2', 'SOC falls by integral(I dt)/(eta Q_act)', err < 1e-9,
          f"SOC 0.9 -> {c['soc_true'].iloc[-1]:.6f} in {c['t_s'].iloc[-1]:.0f} s, max err {err:.1e}")


def steady(g, t_from):
    return g[g['t_s'] > t_from]


def t3(root):
    r = load(root, 't3_fixed_speed')
    if not run_ok('T3', r):
        return
    c = r['c']
    robot = make_robot(plant_config())
    model = EventComputeModel(robot)
    say('  | v_cmd | v_actual (steady) | events/batch | motor W | model P_cold(v) W | compute W | thr | util | QoS viol | P_total W | I A | dSOC/min |')
    say('  |---|---|---|---|---|---|---|---|---|---|---|---|')
    for ep, g in c.groupby('episode'):
        vc = g['v_cmd'].iloc[0]
        s = steady(g, 15)
        va = s['speed_mps'].mean()
        check('T3', f'v_cmd={vc:g}: actual speed tracks command', abs(va - vc) < 0.05,
              f'steady {va:.3f} m/s (min {s["speed_min"].min():.3f}, max {s["speed_max"].max():.3f})')
        pc = float(motor_power_cold(va, 0.0, robot))
        check('T3', f'v_cmd={vc:g}: motor power = fitted model at actual speed (+thermal)',
              s['motor_power_w'].mean() >= pc - 1e-6 and s['motor_power_w'].mean() < pc * 1.2,
              f"{s['motor_power_w'].mean():.3f} W vs cold fit {pc:.3f} W")
        re = [model.evaluate(v, f, n) for v, f, n in zip(s['speed_mps'], s['cpu_ghz'], s['events_per_batch'])]
        err = max(abs(x.compute_power_w * robot.compute_scale - y) for x, y in zip(re, s['compute_power_w']))
        check('T3', f'v_cmd={vc:g}: compute power = EventComputeModel(v, f, N)', err < 1e-6, f'max err {err:.1e} W')
        dsoc = (g['soc_true'].iloc[0] - g['soc_true'].iloc[-1]) / (len(g) / 60.0)
        say(f"  | {vc:g} | {va:.3f} | {s['events_per_batch'].mean():,.0f} | {s['motor_power_w'].mean():.2f} | {pc:.2f} | "
            f"{s['compute_power_w'].mean():.2f} | {s['throughput_0'].mean():.2f} | {s['cpu_util'].mean():.3f} | "
            f"{s['qos_violation'].mean():.3f} | {s['power_w'].mean():.2f} | {s['current_a'].mean():.3f} | {dsoc:.5f} |")


def t4(root):
    r = load(root, 't4_speed_step')
    if not run_ok('T4', r):
        return
    c, f = r['c'], r['f']
    t0 = float(c['t_sim_abs'].iloc[0] - c['t_s'].iloc[0])
    f = f[f['t_sim'] >= t0 - 1e-9].copy()
    f['t'] = f['t_sim'] - t0
    for t_step, v_to in ((0, 1.0), (20, 3.0), (40, 5.0), (60, 1.0)):
        g = f[(f['t'] >= t_step) & (f['t'] < t_step + 20)]
        hit = g[(g['speed'] - v_to).abs() <= 0.05 * max(v_to, 1)]
        t_reach = float(hit['t'].iloc[0] - t_step) if len(hit) else float('nan')
        v_from = {0: 0.0, 20: 1.0, 40: 3.0, 60: 5.0}[t_step]
        t_ideal = abs(v_to - v_from) / (0.75 if v_to > v_from else 1.5)
        check('T4', f'step to {v_to:g} m/s reached (ramp limit {t_ideal:.2f} s)',
              math.isfinite(t_reach) and t_reach < t_ideal + 1.5, f'{t_reach:.2f} s to within 5 %')
    ev = c.set_index('t_s')['events_per_batch']
    say('  events/batch per control period: ' + ', '.join(f'{int(t)}s:{v/1e3:.1f}k' for t, v in ev.items() if int(t) % 2 == 0))
    v = c.set_index('t_s')['voltage_v']
    for ts in (20, 40):
        say(f'  terminal voltage around t={ts}s: ' + ', '.join(f'{v.get(t, np.nan):.4f}' for t in range(ts - 1, ts + 5)))
    check('T4', 'voltage drops when power steps up (t=40->42 s)', v.get(43) < v.get(40), f'{v.get(40):.4f} -> {v.get(43):.4f} V')
    check('T4', 'voltage recovers after step down (t=60->65 s)', v.get(65) > v.get(60), f'{v.get(60):.4f} -> {v.get(65):.4f} V')
    check('T4', 'SOC monotone non-increasing', bool((np.diff(c['soc_true']) <= 1e-15).all()))
    check('T4', 'all control periods 25 complete batches', bool(c['batch_ok'].all()), f"{int(c['batch_n'].sum())} batches")
    e = c.groupby((c['t_s'] - 1) // 20)['events_per_batch'].apply(lambda s: s.iloc[8:].mean())
    check('T4', 'event workload follows speed (1 < 3 < 5 m/s, back down at 1 m/s)',
          e.iloc[0] < e.iloc[1] < e.iloc[2] and e.iloc[3] < e.iloc[2], ', '.join(f'{x/1e3:.1f}k' for x in e))


def t5(root):
    r = load(root, 't5_freq_step')
    if not run_ok('T5', r):
        return
    c = r['c']
    robot = make_robot(plant_config())
    model = EventComputeModel(robot)
    say('  | f GHz | events/batch | compute W | throughput | util | QoS viol |')
    say('  |---|---|---|---|---|---|')
    agg = []
    for k, g in c.groupby((c['t_s'] - 1) // 15):
        s = g.iloc[3:]
        agg.append((s['cpu_ghz'].iloc[0], s['events_per_batch'].mean(), s['compute_power_w'].mean(),
                    s['throughput_0'].mean(), s['cpu_util'].mean(), s['qos_violation'].mean()))
        say('  | ' + ' | '.join(f'{x:.4f}' if i == 0 else f'{x:,.3f}' for i, x in enumerate(agg[-1])) + ' |')
    re = [model.evaluate(v, f, n) for v, f, n in zip(c['speed_mps'], c['cpu_ghz'], c['events_per_batch'])]
    err_p = max(abs(x.compute_power_w - y) for x, y in zip(re, c['compute_power_w']))
    err_q = max(abs(x.throughput[0] - y) for x, y in zip(re, c['throughput_0']))
    check('T5', 'logged power/throughput = model(v, f, N) every period', err_p < 1e-6 and err_q < 1e-6,
          f'max err {err_p:.1e} W, {err_q:.1e} batch/s')
    a = sorted(agg[1:4])        # 0.4992, 1.1136, 1.728
    check('T5', 'throughput increases with f', a[0][3] < a[1][3] < a[2][3], ', '.join(f'{x[3]:.2f}' for x in a))
    check('T5', 'frequency takes effect in the period after the command',
          c['cpu_ghz'].iloc[15] == CPU_FREQ_GHZ[0] and c['cpu_ghz'].iloc[14] == CPU_FREQ_GHZ[-1],
          f"f(14 s)={c['cpu_ghz'].iloc[14]}, f(16 s)={c['cpu_ghz'].iloc[15]}")


def t6(root):
    r = load(root, 't6_soh')
    if not run_ok('T6', r):
        return
    c = r['c']
    eps = r['meta']['episodes']
    out = {}
    for e in eps:
        g = c[c['episode'] == e['episode']]
        soh = e['scenario']['soh_init']
        out[soh] = dict(drop=0.6 - g['soc_true'].iloc[-1], v=g['voltage_v'].iloc[5:].mean(),
                        i=g['current_a'].iloc[5:].mean(), p=g['power_w'].iloc[5:].mean(), obs_soh=g['obs_soh'].iloc[-1],
                        T=g['temperature_c'].iloc[-1], soc_bms=g['soc_bms'].iloc[-1], soc=g['soc_true'].iloc[-1])
    say('  | SOH | SOC drop (60 s) | V mean | I mean | P mean | T end | obs SOH | SOC_bms - SOC |')
    say('  |---|---|---|---|---|---|---|---|')
    for s, o in sorted(out.items(), reverse=True):
        say(f"  | {s} | {o['drop']:.6f} | {o['v']:.4f} | {o['i']:.4f} | {o['p']:.3f} | {o['T']:.3f} | {o['obs_soh']} | "
            f"{o['soc_bms'] - o['soc']:.2e} |")
    if {1.0, 0.8} <= set(out):
        # same power, different current/time: SOC drop ~ I/(SOH) relative
        ratio = out[0.8]['drop'] / out[1.0]['drop']
        exp = out[0.8]['i'] / out[1.0]['i'] / 0.8 * (out[0.8]['p'] / out[0.8]['p'])
        check('T6', 'SOC drop ratio = (I_0.8/I_1.0)/0.8 (capacity scaling)', abs(ratio - exp) / exp < 0.02,
              f'{ratio:.4f} vs {exp:.4f}')
        check('T6', 'aged cell: lower terminal voltage, higher current', out[0.8]['v'] < out[0.9]['v'] < out[1.0]['v']
              and out[0.8]['i'] > out[1.0]['i'], '')
        check('T6', 'controller observation SOH stays 1.0 (BMS, SOH unknown)', all(o['obs_soh'] == 1.0 for o in out.values()))
        check('T6', 'BMS SOC drifts above true SOC when aged (rated-capacity counter)',
              out[0.8]['soc_bms'] - out[0.8]['soc'] > 1e-5 and abs(out[1.0]['soc_bms'] - out[1.0]['soc']) < 1e-6,   # obs is float32
              f"{out[0.8]['soc_bms'] - out[0.8]['soc']:.2e}")


def t7(root):
    names = ['t7a_headless', 't7e_headless_repeat', 't7b_realtime_ros', 't7c_wall_delay', 't7d_gui']
    runs = {n: load(root, n) for n in names}
    ref = runs['t7a_headless']
    if not run_ok('T7', ref):
        return
    keys = ['distance_m', 'speed_mps', 'events_per_batch', 'compute_power_w', 'soc_true', 'voltage_v', 'cpu_ghz']
    a = ref['c'].set_index('t_s')
    say('  | run | rtf | wall s | max|dd| m | max|dv| m/s | max rel dN | max|dSOC| | max|dV| | f equal | batches ok |')
    say('  |---|---|---|---|---|---|---|---|---|---|')
    for n in names:
        r = runs[n]
        if r is None or 'finished' not in r['meta']:
            say(f'  | {n} | not run / failed: {None if r is None else r["meta"].get("error")} |')
            if n != 't7d_gui':
                check('T7', f'{n} ran', False)
            continue
        e = r['meta']['episodes'][0]
        b = r['c'].set_index('t_s').reindex(a.index)
        d = {k: (b[k] - a[k]).abs().max() for k in keys}
        dn = ((b['events_per_batch'] - a['events_per_batch']).abs() / a['events_per_batch']).max()
        same_t = len(r['c']) == len(ref['c'])
        say(f"  | {n} | {e['rtf']:.2f} | {e['wall_s']:.0f} | {d['distance_m']:.4f} | {d['speed_mps']:.4f} | {dn:.3f} | "
            f"{d['soc_true']:.2e} | {d['voltage_v']:.2e} | {d['cpu_ghz'] == 0} | {e['all_batches_complete']} |")
        if n == 't7a_headless':
            continue
        check('T7', f'{n}: same control schedule (periods, frequencies) in simulation time',
              same_t and d['cpu_ghz'] == 0 and bool(r['c']['batch_ok'].all()), f"{len(r['c'])} periods, rtf {e['rtf']:.2f}")
        check('T7', f'{n}: same physical state within rendering/physics nondeterminism',
              d['distance_m'] < 0.5 and d['speed_mps'] < 0.05 and d['soc_true'] < 1e-4,
              f"max |dd| {d['distance_m']:.4f} m, |dv| {d['speed_mps']:.4f}, |dSOC| {d['soc_true']:.1e}, rel dN {dn:.3f}")


def t8(root):
    eta = ECMParams.default(RobotParams()).eta
    qn = RobotParams().Q_n
    worst = dict(pv=0.0, soc=0.0, sum=0.0, cell=0.0)
    n = 0
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        r = load(root, d.name)
        if r is None or r['c'].empty:
            continue
        c = r['c']
        ok = c['battery_limit'].isna()
        c = c[ok]
        worst['pv'] = max(worst['pv'], ((c['voltage_v'] * c['current_a'] - c['power_w']).abs() / c['power_w']).max())
        worst['sum'] = max(worst['sum'], (c['power_w'] - c['motor_power_w'] - c['compute_power_w'] - c['aux_power_w']).abs().max())
        worst['cell'] = max(worst['cell'], (c['cell_energy_j'] - c['current_a'] * c['ocv_v'] * c['dt_s']).abs().max())
        q = qn * c['soh_true']
        worst['soc'] = max(worst['soc'], (c['soc_drop'] - c['current_a'] * c['dt_s'] / (eta * q)).abs().max())
        for ep, g in c.groupby('episode'):
            et, ec = g['terminal_energy_j'].sum(), g['cell_energy_j'].sum()
            if not (ec >= et):
                check('T8', f'{d.name} ep{ep}: cell-side >= terminal-side energy', False, f'{ec:.1f} < {et:.1f} J')
        n += len(c)
    check('T8', 'P_load = V_terminal x I_battery (all logged periods)', worst['pv'] < 1e-9, f"max rel err {worst['pv']:.1e} over {n} periods")
    check('T8', 'P_load = P_motor + P_compute + P_aux', worst['sum'] < 1e-9, f"max err {worst['sum']:.1e} W")
    check('T8', 'cell-side energy = OCV I dt', worst['cell'] < 1e-6, f"max err {worst['cell']:.1e} J")
    check('T8', 'SOC drop = I dt / (eta SOH Q_n)', worst['soc'] < 1e-12, f"max err {worst['soc']:.1e}")


def t9(root):
    for name in ('t9_smoke_daro', 't9_smoke_fixed'):
        r = load(root, name)
        if not run_ok('T9', r):
            continue
        c = r['c']
        e = r['meta']['episodes'][0]
        check('T9', f'{name}: mission completes', e['termination'] == 'completed',
              f"{e['termination']} T={e['sim_s']:.0f} s d={e['distance_m']:.1f} m SOC {e['initial']['soc_true']:.3f}->{e['final_soc']:.3f} "
              f"rtf {e['rtf']:.2f}")
        lag = (c['speed_mps'].iloc[5:].to_numpy() - c['v_cmd'].iloc[5:].to_numpy())
        check('T9', f'{name}: commands applied (speed follows v_cmd)', np.median(np.abs(lag)) < 0.1,
              f'median |v - v_cmd| {np.median(np.abs(lag)):.3f} m/s, v_cmd {c["v_cmd"].min():.2f}-{c["v_cmd"].max():.2f}, '
              f'f {c["cpu_ghz"].min():.2f}-{c["cpu_ghz"].max():.2f} GHz')
        check('T9', f'{name}: all batches complete, no ROS dependency', e['all_batches_complete']
              and not r['meta']['config']['simulation']['ros'])
        if e.get('controller_decision_s') is not None:
            say(f"  {name}: controller decision time {1e3 * e['controller_decision_s'] / e['control_steps']:.2f} ms/step")


if __name__ == '__main__':
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / 'logs' / 'cosim' / 'system_tests')
    for name, fn in (('Test 1 init/reset', t1), ('Test 2 static', t2), ('Test 3 fixed speed', t3),
                     ('Test 4 speed step', t4), ('Test 5 CPU frequency step', t5), ('Test 6 battery health', t6),
                     ('Test 7 timing independence', t7), ('Test 8 energy consistency', t8),
                     ('Test 9 closed-loop smoke', t9)):
        say(f'\n### {name}\n')
        try:
            fn(root)
        except Exception as exc:  # noqa: BLE001
            check(name.split()[1], 'analysis', False, repr(exc))
    nf = sum(not r['ok'] for r in RES)
    say(f'\n{len(RES) - nf}/{len(RES)} checks passed')
    (root / 'results.json').write_text(json.dumps(RES, indent=1))
    (root / 'results.md').write_text('\n'.join(LINES))
