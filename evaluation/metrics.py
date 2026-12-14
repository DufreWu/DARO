"""Episode runner and metrics.

Capacity fade uses the Xu half-cycle + calendar model from battery_model.py
(LiPo-fitted k_cyc) applied to the env's own SOC / temperature trajectory.
The training stress proxy is reported separately and never used for SOH.
The Xu model is also the degradation model of DA-Lag-RLS (model-consistent prediction); the
independent check is ah_mission_fd: charge-throughput fade fitted on LiPo cells 3-5
(battery_model/fit_ah_fade.py), which share neither model structure nor cells with Xu.

Per mission ("cycle" = discharge mission + recharge to the initial SOC):
  fd_discharge = Xu half-cycle(DoD, avg SOC, mean T) + calendar during mission
  fd_charge    = Xu half-cycle(DoD, avg SOC, T_amb) + calendar during charge
  dSOH         = SOH * (1 - exp(-(fd_discharge + fd_charge)))
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

import json
from pathlib import Path

from envs.robot_env import RobotEnv, BATTERY_PARAMS_DIR
from battery_model import _DEFAULT_AGING_PARAMS, _xu_fd_halfcycle, _xu_calendar_fd

AH_FADE_PATH = BATTERY_PARAMS_DIR / 'ah_fade_independent.json'
_AH_FADE = None


def ah_mission_fd(env: RobotEnv) -> dict:
    """Independent mission capacity loss (mission + recharge of the same charge):
    dSOH = SOH0 (1 - exp(-k N_efc)), N_efc = discharged Ah / (Q_n SOH0) = SOC0 - SOC_end
    (SOC counts charge against the actual capacity). Band: the per-cell k of cells 3-5."""
    global _AH_FADE
    if _AH_FADE is None:
        _AH_FADE = json.loads(Path(AH_FADE_PATH).read_text())
    soh0 = env.soh_init
    efc = max(0.0, env.soc_init - float(env.battery.soc)) if env.trajectory else 0.0
    d = lambda k: soh0 * (1.0 - math.exp(-float(k) * efc))
    ks = list(_AH_FADE['k_per_efc_cells'].values())
    return {'delta_soh': d(_AH_FADE['k_per_efc']), 'delta_soh_lo': d(min(ks)),
            'delta_soh_hi': d(max(ks)), 'n_efc': efc}


def xu_mission_fd(env: RobotEnv, charge_c_rate: float) -> dict:
    ap = _DEFAULT_AGING_PARAMS
    traj = env.trajectory
    soc0, soh0 = env.soc_init, env.soh_init
    if not traj:
        return {'fd_discharge': 0.0, 'fd_charge': 0.0, 'fd_cycle': 0.0, 'delta_soh': 0.0}
    soc_end = float(traj[-1]['soc'])
    dod = max(0.0, soc0 - soc_end)
    avg = 0.5 * (soc0 + soc_end)
    dts = np.array([s['dt_s'] for s in traj], dtype=float)
    temps_k = np.array([s['temperature_c'] for s in traj], dtype=float) + 273.15
    t_mean = float(np.sum(dts * temps_k) / max(np.sum(dts), 1e-9))
    fd_dis = _xu_fd_halfcycle(dod, avg, t_mean, **ap)
    soc_prev = soc0
    for s, dt, tk in zip(traj, dts, temps_k):
        fd_dis += _xu_calendar_fd(soc_prev, float(s['soc']), float(dt), float(tk), **ap)
        soc_prev = float(s['soc'])
    t_amb_k = env.robot.T_amb + 273.15
    t_charge_s = dod * 3600.0 / charge_c_rate  # CC charge of dod at c-rate (of actual capacity)
    fd_chg = (_xu_fd_halfcycle(dod, avg, t_amb_k, **ap)
              + _xu_calendar_fd(soc_end, soc0, t_charge_s, t_amb_k, **ap))
    fd = fd_dis + fd_chg
    return {'fd_discharge': fd_dis, 'fd_charge': fd_chg, 'fd_cycle': fd,
            'delta_soh': soh0 * (1.0 - math.exp(-fd))}


# Degradation weight used to price capacity loss in the full mission cost J_DA (same for
# every method; = DARO's w_D so that J_DA is the objective DARO optimises).
EVAL_W_DEG = 16000.0


def separated_metrics(env: RobotEnv, steps: int, viol_steps: int, fade: dict) -> dict:
    """T-ASE P0-C/F: separately defined metrics (the legacy 'return' is unchanged).

    j_time, j_energy, j_qos, j_reserve: the terms of the mission objective J (eq. objective),
        summed from the env's own per-step reward terms (identical weights for all methods);
    j_exec = j_time + j_energy + j_qos + j_reserve: mission execution cost (no completion
        bonus / failure penalty / progress utility);
    j_da = j_exec + EVAL_W_DEG * dSOH / (1 - SOH_EOL): full degradation-aware cost;
    legacy return R = 2 d / L + (2 if completed else -10) - j_exec (stress term is 0);
    fail_reason: 'none' | 'soc_cutoff' | 'battery_limit' | 'timeout';
    reserve_short: SOC points below the reserve at the end (magnitude, >= 0);
    min_soc: lowest SOC; qos_depth_mean: mean shortfall 1 - q/q_ref over all steps;
    qos_viol_max_run_s: longest run of consecutive violating steps;
    ok_all: completed AND no reserve violation AND QoS-violation share <= rho (5 %).
    """
    tr, p = env.trajectory, env.robot
    if not tr:
        return {}
    last = tr[-1]
    j_t = float(sum(s['T_d'] for s in tr))
    j_e = float(sum(s['E_d'] for s in tr))
    j_q = float(sum(s['Q_d'] for s in tr))
    soc_end = float(env.battery.soc)
    j_r = float(p.w_reserve * np.clip((p.soc_reserve - soc_end) / p.soc_reserve, 0.0, 1.0)) \
        if p.soc_reserve > 0 else 0.0
    j_exec = j_t + j_e + j_q + j_r
    if last['completed']:
        reason = 'none'
    elif last['battery_limit']:
        reason = 'battery_limit'
    elif soc_end <= 0.02:
        reason = 'soc_cutoff'
    else:
        reason = 'timeout'
    run = best = 0
    for s in tr:
        run = run + 1 if s['qos_violation'] > 0 else 0
        best = max(best, run)
    qpct = 100.0 * viol_steps / max(steps, 1)
    rv = soc_end < p.soc_reserve - 1e-9
    return dict(j_time=j_t, j_energy=j_e, j_qos=j_q, j_reserve=j_r, j_exec=j_exec,
                j_da=j_exec + EVAL_W_DEG * fade['delta_soh'] / max(1.0 - p.SOH_EOL, 1e-6),
                fail_reason=reason, reserve_short=max(0.0, p.soc_reserve - soc_end),
                min_soc=float(min(s['soc'] for s in tr)),
                qos_depth_mean=float(np.mean([s['qos_violation'] for s in tr])),
                qos_viol_max_run_s=float(best),
                ok_all=float(bool(last['completed']) and not rv and qpct <= 5.0 + 1e-9))


def run_episode(env: RobotEnv, policy, seed: Optional[int] = None,
                deterministic: bool = True, charge_c_rate: float = 1.0,
                options: Optional[dict] = None) -> dict:
    """One episode; options are passed to env.reset (plant, complexity switching, ...)."""
    if getattr(policy, 'needs_sensors', False):     # event count etc. (methods.baselines)
        policy.attach_sensors(env, 0 if seed is None else seed)
    obs, _ = env.reset(seed=seed, options=options)
    if hasattr(policy, 'reset'):
        policy.reset()
    ret, viol_steps, steps, info, done = 0.0, 0, 0, {}, False
    while not done:
        action = policy.select_action(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        ret += reward
        viol_steps += int(info['qos_violation'] > 0.0)
        steps += 1
    dist_km = max(env.distance_m, 1e-9) / 1000.0
    fade = xu_mission_fd(env, charge_c_rate)
    fade_ah = ah_mission_fd(env)
    return {
        'return':         ret,
        'energy_kj':      env.total_energy_j / 1e3,
        'wh_per_km':      env.total_energy_j / 3600.0 / dist_km,
        'mission_time_s': float(info.get('t_s', 0.0)),
        'avg_speed_mps':  env.distance_m / max(float(info.get('t_s', 0.0)), 1e-9),
        'completed':      float(bool(info.get('completed', False))),
        'qos_viol_pct':   100.0 * viol_steps / max(steps, 1),
        'stress_proxy':   env.total_stress,
        'delta_soc':      env.soc_init - float(env.battery.soc),
        'final_soc':      float(env.battery.soc),
        # ended below the SOC reserve (whether or not the mission was completed)
        'reserve_viol':   float(float(env.battery.soc) < env.robot.soc_reserve - 1e-9),
        'delta_soh_ppm':  1e6 * fade['delta_soh'],
        'fd_cycle':       fade['fd_cycle'],
        'delta_soh_ah_ppm': 1e6 * fade_ah['delta_soh'],   # independent evaluator (cells 3-5)
        'peak_temp_c':    max((s['temperature_c'] for s in env.trajectory),
                              default=env.robot.T_amb),
        'steps':          steps,
        **separated_metrics(env, steps, viol_steps, fade),
    }


def aggregate(eps: List[dict]) -> dict:
    out = {}
    for k in eps[0]:
        vals = np.array([e[k] for e in eps], dtype=float)
        out[k] = float(np.mean(vals))
        out[k + '_std'] = float(np.std(vals))
    return out
