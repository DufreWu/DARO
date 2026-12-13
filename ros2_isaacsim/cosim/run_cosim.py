#!/usr/bin/env python3
"""Run the DARO mechanical-computing-battery co-simulation.

    # Isaac Sim + EVIS (Isaac Sim Python):
    $ISAAC_PYTHON cosim/run_cosim.py --config cosim/configs/example_fixed.yaml --out logs/cosim/run1
    # offline synthetic backend (any Python with numpy/scipy, no GPU):
    python3 cosim/run_cosim.py --config cosim/configs/example_fixed.yaml --set simulation.backend=synthetic

The configuration is YAML (cosim/configs/*.yaml); --set key.sub=value overrides
single entries (values parsed as YAML). Outputs in --out: meta.json (configuration,
versions, per-episode summary), control.csv (one row per control period: action,
observation, ground truth), batches.csv (one row per 40 ms event batch),
frames.csv (rover state every simulation.frames_every frames), optional events.h5.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'simulator'))

DEFAULTS = {
    'simulation': dict(seed=42, sim_hz=60.0, control_dt=1.0, planner_dt=10.0, backend='isaac',
                       headless=True, ros=False, realtime=False, wall_delay_ms=0.0, frames_every=6,
                       settling_frames=60, privileged_sensors=False),
    'environment': dict(complexity='medium', scene='grid', route_scale=2.5, scene_seed=7,
                        synthetic_c=2.0),
    'robot': dict(route_speed_cap=6.0),
    'event_camera': dict(backend='evis', width=346, height=260, contrast_threshold=0.2,
                         event_source='hdr', warp=False, batch_dt=0.04, antialiasing='keep',
                         noise=False, cal_thresholds=[], save_events_h5=False, batch_csv=True,
                         evis_path='~/Documents/Github/isaac-sim-event-camera-plugin', seed=0),
    # nominal: the controllers' (and nominal plant's) battery model, envs.robot_env.set_battery_nominal
    'battery': dict(nominal='corrected', realism=True, battery_obs='bms', initial_soc=1.0, initial_soh=1.0,
                    initial_temperature_c=25.0),
    # model: TX2 compute-power form (plant_model.compute_platform=tx2 only);
    # controller_nominal: the controllers' computing-model parameters (envs.robot_env.set_platform_nominal)
    'computing': dict(model='util', controller_nominal='orin_nx'),
    'plant': {},
    # plant-only model variants (cosim/plant_variants.py), never seen by controllers. Default: the
    # measured Orin NX APP-OP computing plant and the independent ECM of LiPo cells 3-4. The
    # earlier setting (plant = the controllers' models) is plant_model: {compute_platform: tx2,
    # battery_backend: nominal_ecm} with battery.nominal: legacy, computing.controller_nominal: tx2.
    'plant_model': dict(compute_platform='orin_nx', battery_backend='independent_ecm'),
    'mission': dict(distance_m=200.0, max_time_s=900.0),
    'episodes': None,
    'controller': dict(type='fixed', speed=2.0, cpu_frequency_ghz=2.0352),
}


def deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path, sets) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        deep_update(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for s in sets or []:
        key, val = s.split('=', 1)
        node = cfg
        parts = key.split('.')
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    if cfg['event_camera'].get('warp'):
        raise SystemExit('event_camera.warp is not validated (see KNOWN_ISSUES.md); use direct 60 Hz')
    return cfg


def daro_sim_argv(cfg: dict) -> list:
    s, e, ec = cfg['simulation'], cfg['environment'], cfg['event_camera']
    argv = ['--complexity', str(e['complexity']), '--scene', str(e['scene']),
            '--route-scale', str(e['route_scale']), '--seed', str(e['scene_seed']),
            '--sim-hz', str(s['sim_hz']), '--settling-frames', str(s['settling_frames']),
            '--control-mode', 'hybrid', '--disable-depth', '--no-realtime',
            '--event-camera', 'evis', '--evis-path', str(ec['evis_path']),
            '--evis-width', str(ec['width']), '--evis-height', str(ec['height']),
            '--evis-threshold', str(ec['contrast_threshold']), '--evis-source', str(ec['event_source']),
            '--evis-batch-ms', str(1000.0 * float(ec['batch_dt'])), '--evis-aa', str(ec['antialiasing']),
            '--evis-seed', str(ec['seed']), '--evis-image-topic', '']
    if ec['cal_thresholds']:
        argv += ['--evis-cal-thresholds', ','.join(str(x) for x in ec['cal_thresholds'])]
    if ec['noise']:
        argv.append('--evis-noise')
    if s['headless']:
        argv.append('--headless')
    if not s['ros']:
        argv.append('--no-ros')
    return argv


def build_scenarios(cfg: dict) -> list:
    b, m = cfg['battery'], cfg['mission']
    base = dict(soc_init=b['initial_soc'], soh_init=b['initial_soh'],
                mission_distance_m=m['distance_m'], max_time_s=m['max_time_s'],
                plant=cfg['plant'] or None)
    eps = cfg['episodes'] or [{}]
    return [dict(base, **e) for e in eps]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--set', action='append', default=[], help='override, e.g. controller.speed=3')
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    sim = cfg['simulation']
    out = Path(args.out or ROOT.parent / 'logs' / 'cosim' / time.strftime('%Y%m%d_%H%M%S')).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    from cosim.clock import SimClock
    clock = SimClock(sim['sim_hz'], sim['control_dt'], sim['planner_dt'], cfg['event_camera']['batch_dt'])
    from cosim.logger import RunLogger, version_info
    log = RunLogger(out, frames=True)

    ds = None
    if sim['backend'] == 'isaac':
        argv = daro_sim_argv(cfg)
        if cfg['event_camera']['save_events_h5']:
            argv += ['--evis-out', str(out / 'events.h5')]
        sys.argv = [str(ROOT / 'simulator' / 'daro_sim.py')] + argv
        import daro_sim as ds  # noqa: F811  (starts SimulationApp)
        from cosim.isaac_backend import IsaacBackend
        backend = IsaacBackend(ds, clock, route_speed_cap=cfg['robot']['route_speed_cap'],
                               ros=sim['ros'], realtime=sim['realtime'],
                               wall_delay_s=float(sim['wall_delay_ms']) / 1000.0,
                               frame_logger=log.frame_row, frames_every=sim['frames_every'],
                               delay_seed=sim['seed'])
    elif sim['backend'] == 'synthetic':
        from cosim.env import SyntheticBackend
        backend = SyntheticBackend(clock, complexity=cfg['environment']['synthetic_c'], seed=sim['seed'],
                                   wall_delay_s=float(sim['wall_delay_ms']) / 1000.0)
    else:
        raise SystemExit(f"unknown backend {sim['backend']!r}")

    from cosim.env import DaroCoSimEnv
    from cosim.plant import plant_config
    from cosim.controllers import make_controller

    b = cfg['battery']
    from envs.robot_env import set_battery_nominal
    set_battery_nominal(str(b['nominal']))
    from envs.robot_env import set_platform_nominal
    set_platform_nominal(str(cfg['computing']['controller_nominal']))
    plant_cfg = plant_config(battery_obs=b['battery_obs'], battery_realism=bool(b['realism']),
                             robot_overrides=dict(T_amb=float(b['initial_temperature_c']),
                                                  compute_model=str(cfg['computing']['model'])))
    env = DaroCoSimEnv(backend, plant_cfg, clock, privileged_sensors=sim['privileged_sensors'],
                       plant_model=cfg['plant_model'])
    meta = dict(config=cfg, out=str(out), argv_daro_sim=(sys.argv[1:] if ds else []),
                clock=dict(sim_hz=clock.sim_hz, control_dt=clock.control_dt, planner_dt=clock.planner_dt,
                           batch_dt=clock.batch_dt, control_frames=clock.control_frames),
                versions=version_info(cfg['event_camera']['evis_path']), backend=backend.meta(),
                episodes=[], started=time.strftime('%Y-%m-%d %H:%M:%S'))
    log.write_meta(meta)

    status = 0
    try:
        for ei, scen in enumerate(build_scenarios(cfg)):
            seed = int(sim['seed']) + ei
            scen = dict(scen)
            ctrl = make_controller(scen.pop('controller', None) or cfg['controller'], plant_cfg, seed)
            obs, info0 = env.reset(seed=seed, scenario=scen)
            ctrl.reset(env.sensors)
            wall0 = time.monotonic()
            t_ep, rows, last = 0.0, 0, {}
            all_batches_ok, n_batches = True, 0
            print(f'[cosim] episode {ei} seed={seed} {scen} controller={ctrl.name}', flush=True)
            while True:
                if env.k % clock.planner_every == 0:
                    ctrl.planner_tick(t_ep)
                action = ctrl.act(obs, t_ep)
                obs, reward, term, trunc, info = env.step(action)
                info['reward_step'] = reward
                log.control_row(ei, seed, obs, action, info, time.monotonic() - wall0)
                log.batch_rows(ei, env.last_batches)
                t_ep = info['t_episode_s']
                rows += 1
                all_batches_ok &= bool(info['batch_ok'])
                n_batches += int(info['batch_n'])
                last = info
                if rows % 10 == 0:
                    print(f"[cosim] t={t_ep:5.0f}s d={info['distance_m']:7.1f}m v={info['speed_mps']:.2f} "
                          f"(cmd {action['speed']:.2f}) f={info['cpu_ghz']:.2f} N={info['events_per_batch']:,.0f} "
                          f"thr={info['throughput'][0]:.1f} P={info['power_w']:.1f}W SOC={info['soc_true']:.4f} "
                          f"rtf={t_ep / max(time.monotonic() - wall0, 1e-9):.2f}", flush=True)
                if term or trunc:
                    break
            wall = time.monotonic() - wall0
            ep = dict(episode=ei, seed=seed, scenario=scen, controller=ctrl.describe(),
                      initial=dict(soc_true=info0['soc_true'], soh_true=info0['soh_true'],
                                   soc_init=info0['soc_init'], cell=info0.get('cell')),
                      termination=last.get('termination'), sim_s=t_ep, wall_s=wall, rtf=t_ep / max(wall, 1e-9),
                      distance_m=last.get('distance_m'), final_soc=last.get('soc_true'),
                      final_soc_bms=last.get('soc_bms'), cell_energy_kj=last.get('total_energy_j', 0) / 1e3,
                      terminal_energy_kj=last.get('total_terminal_energy_j', 0) / 1e3,
                      control_steps=rows, batches=n_batches, all_batches_complete=all_batches_ok,
                      controller_decision_s=getattr(ctrl, 'decision_s', None))
            meta['episodes'].append(ep)
            log.write_meta(meta)
            print(f"[cosim] episode {ei} done: {ep['termination']} T={t_ep:.0f}s wall={wall:.0f}s "
                  f"rtf={ep['rtf']:.2f} batches_ok={all_batches_ok}", flush=True)
    except Exception as exc:  # noqa: BLE001
        status = 1
        meta['error'] = repr(exc)
        import traceback
        traceback.print_exc()
    finally:
        log.close()
        try:
            backend.close()
        except Exception as exc:  # noqa: BLE001
            meta['close_error'] = repr(exc)
        meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
        if hasattr(backend, 'frame_dt_err_max'):
            meta['frame_dt_err_max'] = backend.frame_dt_err_max
        log.write_meta(meta)
        if ds is not None:
            ds.simulation_app.close()
    sys.exit(status)


if __name__ == '__main__':
    main()
