"""Plant-controller independence tests with fixed action sequences (no Isaac Sim needed).

Part A  open-loop REPLAY of the Isaac Sim + EVIS calibration runs (logs/cosim/evis_calibration):
        the measured motion and EVIS events of every control period are fed to plant
        variants (cosim/plant_variants.py) under a fixed DVFS schedule. Motion and events do
        not depend on the plant, so every variant sees exactly the same measured inputs.
        Per variant: deviation from the nominal plant (= the controllers' own models evaluated
        on the measured inputs), energy/charge consistency, simulation-time consistency.
        Replay approximation: the motor power is evaluated per period from the mean speed and
        acceleration (the live co-simulation averages it per frame).
Part B  closed loop on the synthetic backend (event table workload): the same controllers
        (DA-Lag-RLS w=16000, Lag-RLS, BA-EPD, fixed) under the plant variants; outcomes and
        the controller's SOH estimate vs the plant truth.
Part C  ground-truth isolation checks under every variant.
Part D  degradation cross-model: Xu mission fade (evaluation metric, the model DA-Lag-RLS
        also uses) vs the Ah-throughput fade of the held-out LiPo cells (plant_variants.AhFade).

    python cosim/analysis/independence_tests.py [--calib DIR] [--out DIR] [--quick]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DARO = ROOT.parent
sys.path.insert(0, str(ROOT))

from cosim.clock import SimClock  # noqa: E402
from cosim.env import DaroCoSimEnv, SyntheticBackend  # noqa: E402
from cosim.plant import CoSimPlant, PeriodMeasurement, plant_config, SensorBus  # noqa: E402
from cosim.controllers import make_controller  # noqa: E402
from cosim import plant_variants as pv  # noqa: E402
from envs.robot_env import CPU_FREQ_GHZ  # noqa: E402
from envs.test_env import make_robot  # noqa: E402
from evaluation.metrics import xu_mission_fd  # noqa: E402

VARIANTS = {
    'nominal (L1)': {},
    'L2 motor x1.15': dict(motor_scale=1.15),
    'L2 motor +1.5 W const': dict(motor_const_w=1.5),
    'L2 motor turn 2 W/(rad/s)': dict(motor_turn_w_per_radps=2.0),
    'L2 R0 x1.5': dict(battery_r_scale=1.5),
    'L2 capacity x0.93': dict(battery_capacity_scale=0.93),
    'L2 compute power x1.10': dict(compute_power_scale=1.10),
    'L3 throughput table': dict(throughput='table'),
    'L3 compute power measured-table': dict(compute_power='measured'),
    'L3 battery lipo_ocv_ecm': dict(battery_backend='lipo_ocv_ecm'),
    'combined (L3 batt + table + L2 mech/R0)': dict(
        battery_backend='lipo_ocv_ecm', throughput='table', motor_scale=1.15, motor_const_w=1.5,
        battery_r_scale=1.3),
}
DVFS_SCHEDULE = (10, 7, 4, 0)            # level per 10-s block, repeating (fixed action sequence)
CHARGE_C = 1.0


def md(rows, cols, fmt=None):
    fmt = fmt or {}
    out = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, '')
            if isinstance(v, float):
                v = format(v, fmt.get(c, '.3g'))
            cells.append(str(v))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


# --------------------------------------------------------------------------------------
def load_replay(run_dir: Path):
    ctrl = list(csv.DictReader(open(run_dir / 'control.csv')))
    bat = list(csv.DictReader(open(run_dir / 'batches.csv')))
    meta = json.loads((run_dir / 'meta.json').read_text())
    t0 = None
    periods = []
    for r in ctrl:
        ts, dt = float(r['t_start_s']), float(r['dt_s'])
        periods.append(dict(t_start=ts, dt=dt, dist=float(r['delta_distance_m']),
                            v=float(r['speed_mps']), a=float(r['acceleration_mps2']),
                            yaw=float(r['yaw_rate_mean'] or 0.0), bs=[]))
    # batches carry absolute sim time; align to the period grid by count (25 per period)
    nb = len(bat)
    per = int(round(len(bat) / max(len(periods), 1)))
    for i, b in enumerate(bat):
        k = i // 25
        if k < len(periods):
            periods[k]['bs'].append(dict(n_events=int(b['n_events']), n_on=int(b['n_on']),
                                         n_off=int(b['n_off']), proc_ms=float(b['proc_ms'])))
    return periods, dict(n_batches=nb, per_period=per, complexity=meta['config']['environment']['complexity'])


def replay(periods, variant: dict, soc0=0.9, soh0=0.9, seed=0):
    cfg = plant_config(battery_obs='bms', battery_realism=False)
    plant = CoSimPlant(cfg, soc0, soh0, 1e5, None, variant)
    obs, _ = plant.reset(seed)
    rows = []
    for k, p in enumerate(periods):
        lvl = DVFS_SCHEDULE[(k // 10) % len(DVFS_SCHEDULE)]
        cold, hot = plant.motor_power_sample(p['v'], p['a'])
        m = PeriodMeasurement(t_start=p['t_start'], dt=p['dt'], distance_m=p['dist'],
                              speed_mean=p['v'], accel=p['a'], motor_w=hot, motor_cold_w=cold,
                              v_cmd=p['v'], batches=p['bs'], extra=dict(yaw_rate_mean=p['yaw']))
        obs, r, term, trunc, info = plant.step(m, float(CPU_FREQ_GHZ[lvl]))
        info['obs_voltage'] = float(obs[5])
        info['q_act'] = float(plant.env.battery.Q_act)
        rows.append(info)
        if term or trunc:
            break
    return plant, rows


def summarize(rows, plant):
    dt = np.array([r['dt_s'] for r in rows])
    P = np.array([r['power_w'] for r in rows])
    I = np.array([r['current_a'] for r in rows])
    V = np.array([r['voltage_v'] for r in rows])
    thr = np.array([min(r['throughput']) for r in rows])
    e_load = float(np.sum(P * dt))
    e_term = float(np.sum(V * I * dt))
    q_act = rows[-1]['q_act']
    eta = plant.env.ecm_params.eta
    soc_drop = rows[0]['soc'] + rows[0]['soc_drop'] - rows[-1]['soc']
    soc_pred = float(np.sum(I * dt)) / (eta * q_act)
    return dict(T_s=float(dt.sum()), n=len(rows),
                motor_w=float(np.mean([r['motor_power_w'] for r in rows])),
                compute_w=float(np.mean([r['compute_power_w'] for r in rows])),
                thr_mean=float(thr.mean()), qos_viol_pct=100.0 * float(np.mean(thr < 25.0 - 1e-9)),
                v_mean=float(V.mean()), v_end=float(V[-1]), i_mean=float(I.mean()),
                soc_drop=float(soc_drop), e_load_kj=e_load / 1e3,
                err_PVI=abs(e_load - e_term) / max(e_load, 1e-9),
                err_soc=abs(soc_drop - soc_pred) / max(soc_drop, 1e-12),
                batch_ok=all(r.get('n_batches') == 25 for r in rows),
                termination=rows[-1].get('termination', ''))


def part_a(calib: Path, quick: bool):
    runs = sorted(d for d in calib.iterdir() if d.is_dir() and (d / 'control.csv').exists())
    if quick:
        runs = runs[:3]
    res = []
    for d in runs:
        periods, info = load_replay(d)
        base = None
        for name, var in VARIANTS.items():
            plant, rows = replay(periods, var)
            s = summarize(rows, plant)
            if base is None:
                base = s
            s.update(run=d.name, variant=name,
                     d_motor_pct=100 * (s['motor_w'] / base['motor_w'] - 1),
                     d_compute_pct=100 * (s['compute_w'] / base['compute_w'] - 1),
                     d_thr=s['thr_mean'] - base['thr_mean'],
                     d_soc_drop_pct=100 * (s['soc_drop'] / base['soc_drop'] - 1),
                     d_v_mean=s['v_mean'] - base['v_mean'])
            res.append(s)
    return res


# --------------------------------------------------------------------------------------
def run_closed(policy, variant, soc0=0.6, soh0=0.9, dist=1500.0, seed=0, realism=True, c=2.0,
               max_time=900.0):
    clock = SimClock()
    cfg = plant_config(battery_obs='bms', battery_realism=realism)
    env = DaroCoSimEnv(SyntheticBackend(clock, complexity=c, seed=seed), cfg, clock, plant_model=variant)
    spec = (dict(type='policy', policy=policy) if not policy.startswith('fixed')
            else dict(type='fixed', speed=float(policy.split(':')[1]), cpu_frequency_ghz=2.0352))
    ctrl = make_controller(spec, cfg, seed)
    scen = dict(soc_init=soc0, soh_init=soh0, mission_distance_m=dist, max_time_s=float(max_time))
    obs, info0 = env.reset(seed=seed, scenario=scen)
    ctrl.reset(env.sensors)
    obs_hist, rows = [obs], []
    while True:
        a = ctrl.act(obs, env.k * clock.control_dt)
        obs, r, term, trunc, info = env.step(a)
        obs_hist.append(obs)
        rows.append(info)
        if term or trunc:
            break
    pol = getattr(ctrl, 'policy', None)
    soh_hat = float(pol.soh_hat) if pol is not None and hasattr(pol, 'soh_hat') else float('nan')
    fade = xu_mission_fd(env.plant.env, CHARGE_C)
    ah = float(np.sum([x['current_a'] * x['dt_s'] for x in rows])) / 3600.0
    af = pv.AhFade.load()
    qn = env.plant.robot.Q_n / 3600.0
    lo, hi = af.band(ah, qn, soh0)
    return dict(policy=policy, T_s=float(rows[-1]['t_s']), completed=bool(rows[-1]['completed']),
                termination=rows[-1]['termination'], soc_end=float(rows[-1]['soc_true']),
                soc_bms_end=float(rows[-1]['soc_bms']), energy_kj=float(rows[-1]['total_energy_j']) / 1e3,
                v_mean=float(np.mean([x['speed_mps'] for x in rows])),
                qos_viol_pct=100.0 * float(np.mean([x['qos_violation'] > 0 for x in rows])),
                soh_true=soh0, soh_hat=soh_hat, ah=ah,
                xu_dsoh=fade['delta_soh'], ah_dsoh=af.delta_soh(ah, qn, soh0), ah_dsoh_lo=lo, ah_dsoh_hi=hi,
                obs_soh_max=float(max(o[2 + 1] for o in obs_hist)),
                env=env, ctrl=ctrl, rows=rows)


def part_b(quick: bool):
    pols = ['DA-Lag-RLS (w=16000)', 'Lag-RLS', 'BA-EPD', 'fixed:3.0']
    names = list(VARIANTS) if not quick else list(VARIANTS)[:3]
    out = []
    for pol in pols:
        for name in names:
            r = run_closed(pol, VARIANTS[name])
            for k in ('env', 'ctrl', 'rows'):
                r.pop(k)
            r['variant'] = name
            out.append(r)
            print(f'  B {pol:22s} {name:40s} T={r["T_s"]:.0f} {r["termination"]} soh_hat={r["soh_hat"]:.3f}')
    return out


# --------------------------------------------------------------------------------------
def part_c():
    checks = []

    def check(name, ok, detail=''):
        checks.append(dict(check=name, ok=bool(ok), detail=detail))

    # controller-side code never imports the plant variants or reads the plant
    import re
    for f in [ROOT / 'cosim' / 'controllers.py', DARO / 'methods' / 'lag_rls.py',
              DARO / 'methods' / 'baselines.py', DARO / 'methods' / 'soh_estimator.py',
              DARO / 'methods' / 'degradation_aware.py']:
        src = f.read_text()
        check(f'{f.name}: no plant_variants / CoSimPlant reference',
              not re.search(r'plant_variants|CoSimPlant|plant_model', src))
    for name, var in VARIANTS.items():
        r = run_closed('DA-Lag-RLS (w=16000)', var, dist=60.0)
        env, ctrl = r['env'], r['ctrl']
        check(f'[{name}] obs SOH channel constant 1 (BMS mode)', r['obs_soh_max'] == 1.0)
        check(f'[{name}] plant_model absent from controller config',
              'plant_model' not in ctrl.cfg and not any(k in ctrl.cfg for k in pv.DEFAULT_PLANT_MODEL))
        cr = ctrl.policy._p_nom      # the controller's nominal RobotParams copy
        check(f'[{name}] controller robot keeps nominal models',
              cr.compute_model == make_robot(env.plant_cfg).compute_model
              and cr.motor_base_w == make_robot(env.plant_cfg).motor_base_w,
              f'controller compute_model={cr.compute_model}, '
              f'plant compute_model={env.plant.robot.compute_model}')
        try:
            _ = env.sensors.battery
            check(f'[{name}] SensorBus.battery refused', False)
        except PermissionError:
            check(f'[{name}] SensorBus.battery refused', True)
        keys = set().union(*[set(x) for x in env.sensors.trajectory])
        check(f'[{name}] SensorBus exposes whitelist only', keys == set(SensorBus.SENSOR_KEYS), str(sorted(keys)))
    return checks


# --------------------------------------------------------------------------------------
def part_d():
    rows = []
    for v in (1.0, 2.0, 3.0, 4.0, 5.0):
        for name in ('nominal (L1)', 'L3 battery lipo_ocv_ecm'):
            r = run_closed(f'fixed:{v}', VARIANTS[name], soc0=0.9, soh0=0.9, dist=1000.0, max_time=1500.0)
            rows.append(dict(speed=v, variant=name, T_s=r['T_s'], ah=r['ah'], xu_dsoh=r['xu_dsoh'],
                             ah_dsoh=r['ah_dsoh'], ah_lo=r['ah_dsoh_lo'], ah_hi=r['ah_dsoh_hi'],
                             ratio=r['xu_dsoh'] / max(r['ah_dsoh'], 1e-15)))
    def spearman(a, b):
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])
    stats = {}
    for name in ('nominal (L1)', 'L3 battery lipo_ocv_ecm'):
        sub = [r for r in rows if r['variant'] == name]
        stats[name] = dict(spearman_xu_vs_ah=spearman([r['xu_dsoh'] for r in sub], [r['ah_dsoh'] for r in sub]),
                           argmin_xu=min(sub, key=lambda r: r['xu_dsoh'])['speed'],
                           argmin_ah=min(sub, key=lambda r: r['ah_dsoh'])['speed'])
    return rows, stats


def part_e(quick: bool):
    """Long, deep-discharge missions: does the controller's SOH estimate (built on the
    controller's own OCV/ECM) track the plant's true SOH when the plant battery differs?"""
    names = ['nominal (L1)', 'L2 R0 x1.5', 'L2 capacity x0.93', 'L3 battery lipo_ocv_ecm']
    out = []
    for soh0 in ((0.9,) if quick else (1.0, 0.9, 0.8)):
        for name in names:
            r = run_closed('DA-Lag-RLS (w=16000)', VARIANTS[name], soc0=0.6, soh0=soh0,
                           dist=12000.0, max_time=6000.0)
            est = r['ctrl'].policy.soh_est
            for k in ('env', 'ctrl', 'rows'):
                r.pop(k)
            cap = VARIANTS[name].get('battery_capacity_scale', 1.0)
            out.append(dict(variant=name, soh_true=soh0, capacity_true=soh0 * cap, T_s=r['T_s'],
                            termination=r['termination'], soc_end=r['soc_end'],
                            soc_bms_end=r['soc_bms_end'], soh_hat=r['soh_hat'],
                            soh_err=r['soh_hat'] - soh0 * cap, gate_released=bool(est.released),
                            err_bound=float(est.err_bound)))
            print(f'  E {name:28s} soh={soh0} T={r["T_s"]:.0f} soc_end={r["soc_end"]:.3f} '
                  f'soh_hat={r["soh_hat"]:.3f}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', default=str(DARO / 'logs' / 'cosim' / 'evis_calibration'))
    ap.add_argument('--out', default=str(DARO / 'logs' / 'cosim' / 'independence'))
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print('Part A: replay of Isaac+EVIS runs')
    A = part_a(Path(a.calib), a.quick)
    print('Part B: closed loop (synthetic backend)')
    B = part_b(a.quick)
    print('Part C: ground-truth isolation')
    C = part_c()
    print('Part D: degradation cross-model')
    D, Dstats = part_d()
    print('Part E: SOH estimate under battery-plant mismatch')
    E = part_e(a.quick)
    res = dict(variants=VARIANTS, dvfs_schedule=DVFS_SCHEDULE, A=A, B=B, C=C, D=D, D_stats=Dstats, E=E,
               elapsed_s=time.time() - t0)
    (out / 'independence_results.json').write_text(json.dumps(res, indent=1, default=str))

    # aggregate Part A over runs per variant
    aggA = []
    for name in VARIANTS:
        sub = [r for r in A if r['variant'] == name]
        g = lambda k: float(np.mean([r[k] for r in sub]))  # noqa: E731
        aggA.append(dict(variant=name, runs=len(sub), d_motor_pct=g('d_motor_pct'),
                         d_compute_pct=g('d_compute_pct'), d_thr=g('d_thr'),
                         qos_viol_pct=g('qos_viol_pct'), d_soc_drop_pct=g('d_soc_drop_pct'),
                         d_v_mean=g('d_v_mean'), max_err_PVI=max(r['err_PVI'] for r in sub),
                         max_err_soc=max(r['err_soc'] for r in sub),
                         T_ok=all(abs(r['T_s'] - r['n']) < 1e-6 for r in sub),
                         batches_ok=all(r['batch_ok'] for r in sub)))
    lines = ['# Plant-controller independence tests (fixed action sequences)', '',
             f'Elapsed {res["elapsed_s"]:.0f} s. Variants: cosim/plant_variants.py. '
             f'DVFS schedule (Part A): levels {DVFS_SCHEDULE} per 10-s block.', '',
             '## A. Replay of the Isaac Sim + EVIS calibration runs (mean over runs; deltas vs nominal plant)', '',
             md(aggA, ['variant', 'runs', 'd_motor_pct', 'd_compute_pct', 'd_thr', 'qos_viol_pct',
                       'd_soc_drop_pct', 'd_v_mean', 'max_err_PVI', 'max_err_soc', 'T_ok', 'batches_ok'],
                dict(max_err_PVI='.1e', max_err_soc='.1e')), '',
             '## B. Closed loop, synthetic backend (1500 m, SOC0 0.6, SOH 0.9, c = 2)', '',
             md(B, ['policy', 'variant', 'T_s', 'termination', 'soc_end', 'soc_bms_end', 'energy_kj',
                    'qos_viol_pct', 'soh_hat', 'xu_dsoh', 'ah_dsoh'],
                dict(xu_dsoh='.2e', ah_dsoh='.2e', soh_hat='.3f', soc_end='.3f', soc_bms_end='.3f')), '',
             f'## C. Ground-truth isolation: {sum(c["ok"] for c in C)}/{len(C)} checks pass', '',
             md([c for c in C if not c['ok']] or [dict(check='(all pass)', ok=True, detail='')],
                ['check', 'ok', 'detail']), '',
             '## D. Degradation cross-model (fixed speed, 1000 m, SOC0 0.9, SOH 0.9)', '',
             md(D, ['variant', 'speed', 'T_s', 'ah', 'xu_dsoh', 'ah_dsoh', 'ah_lo', 'ah_hi', 'ratio'],
                dict(xu_dsoh='.2e', ah_dsoh='.2e', ah_lo='.2e', ah_hi='.2e')), '',
             '```', json.dumps(Dstats, indent=1), '```', '',
             '## E. DA-Lag-RLS SOH estimate vs plant truth (12 km, SOC0 0.6)', '',
             md(E, ['variant', 'soh_true', 'capacity_true', 'T_s', 'termination', 'soc_end',
                    'soc_bms_end', 'soh_hat', 'soh_err', 'gate_released', 'err_bound'],
                dict(soc_end='.3f', soc_bms_end='.3f', soh_hat='.3f', soh_err='+.3f'))]
    (out / 'independence_results.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
