"""Evaluate minimum-time policies across battery ageing levels.

Grid: SOH x complexity x mission length x initial charge (full / tight k), common random
numbers (same seeds for every policy). For each cell: completion, mission time, and the four
constraint statistics of the CMDP (QoS-violating steps, V < V_min steps, I > I_max steps,
missions ending below SOC_min or unfinished).

    cd rl_train/daro_sac
    python -m min_time.evaluate --ckpt checkpoints/min_time/seed_0
    python -m min_time.evaluate --ckpt checkpoints/min_time/seed_0 --baselines QoS-EPD "BA-EPD (full info)" "DARO (full info)"

The rule-based and Lagrangian controllers (methods/) are only imported and run on the same
plant; they optimise their own objectives (energy / time / ageing), not the minimum time.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np

from . import REPO_ROOT  # noqa: F401
from .env import MinTimeEnv, MinTimeConfig
from envs.robot_env import tight_soc_init

GRID = dict(soh=(1.0, 0.9, 0.8), complexity=(1.0, 2.0, 3.0), distance_m=(2000.0, 5000.0),
            charge=('full', 'k1.25', 'k1.05'))
VAL_GRID = dict(soh=(1.0, 0.9, 0.8), complexity=(1.0, 2.0, 3.0), distance_m=(2000.0,),
                charge=('full', 'k1.1'))


def grid_cases(grid: dict, soc_min: float) -> List[dict]:
    out = []
    for soh, c, L, ch in itertools.product(grid['soh'], grid['complexity'], grid['distance_m'], grid['charge']):
        soc0 = 1.0 if ch == 'full' else tight_soc_init({}, soh, c, L, float(ch[1:]), soc_reserve=soc_min)
        out.append(dict(soh_init=soh, soc_init=soc0, complexity=c, mission_distance_m=L,
                        complexity_switch_period_s=0.0, _charge=ch))
    return out


def run_case(env: MinTimeEnv, act: Callable, case: dict, seed: int, raw: bool = False,
             reset_policy: Optional[Callable] = None) -> dict:
    opts = {k: v for k, v in case.items() if not k.startswith('_')}
    obs, _ = env.reset(seed=seed, options=opts)
    if reset_policy:
        reset_policy(env)
    done, ret, info = False, 0.0, {}
    while not done:
        if raw:
            obs, r, c, done, info = env.step_env(act(env.raw_obs))
        else:
            obs, r, c, done, info = env.step(act(obs))
        ret += r
    ep = dict(info['episode'], ret=ret, charge=case['_charge'], complexity=case['complexity'])
    ep['t_ratio'] = ep['mission_time_s'] / (ep['L'] / env.robot.v_max)
    return ep


def summarise(eps: List[dict], env: MinTimeEnv) -> dict:
    keys = ('completed', 'mission_time_s', 't_ratio', 'energy_kj', 'rate_qos', 'rate_volt',
            'rate_curr', 'soc_viol', 'soc_end', 'ret')
    s = {k: float(np.mean([e[k] for e in eps])) for k in keys}
    J = np.mean([env.episode_constraint_values(e) for e in eps], axis=0)
    s['feasible'] = bool(np.all(J <= env.limits() + 1e-12))
    # validation score: mean time ratio, plus a large penalty per unit of limit exceeded
    over = np.maximum(J - env.limits(), 0.0) / np.maximum(env.limits(), 0.01)
    s['score'] = s['t_ratio'] + 10.0 * float(over.sum())
    return s


def evaluate_agent(agent, cfg: MinTimeConfig, grid: dict, seeds=(0,)) -> List[dict]:
    env = MinTimeEnv(cfg, mode='test')
    act = lambda o: agent.act(o, deterministic=True)
    return [run_case(env, act, case, 10_000 + s) for case in grid_cases(grid, cfg.soc_min) for s in seeds]


# ------------------------------------------------------------------ comparison controllers
def make_controller(name: str, env: MinTimeEnv):
    from methods import ASMFBaseline, QoSAwareEPD, BatteryAwareEPD, LagRLSEPD
    from methods.degradation_aware import DegAwareLagRLS
    from envs.test_env import EVAL_CONFIG
    cfg = dict(EVAL_CONFIG, battery_obs=env.cfg.battery_obs)
    table = {
        'AS-MF': (ASMFBaseline, {}),
        'QoS-EPD': (QoSAwareEPD, {}),
        'BA-EPD (full info)': (BatteryAwareEPD, {}),
        'Lag-RLS (full info)': (LagRLSEPD, dict(lag_soh='obs')),
        'DARO (full info)': (DegAwareLagRLS, dict(deg_weight=16000.0, lag_soh='obs')),
    }
    from envs.test_env import make_robot
    cls, over = table[name]
    cfg = dict(cfg, **over)
    return cls(make_robot(cfg), cfg)


def evaluate_controller(name: str, cfg: MinTimeConfig, grid: dict, seeds=(0,)) -> List[dict]:
    env = MinTimeEnv(cfg, mode='test')
    pol = make_controller(name, env)

    def reset_policy(e):
        if getattr(pol, 'needs_sensors', False):
            pol.attach_sensors(e.env, 0)
        if hasattr(pol, 'reset'):
            pol.reset()

    act = lambda raw: pol.select_action(raw, deterministic=True)
    return [run_case(env, act, case, 10_000 + s, raw=True, reset_policy=reset_policy)
            for case in grid_cases(grid, cfg.soc_min) for s in seeds]


def by_soh(eps: List[dict], env: MinTimeEnv) -> Dict[str, dict]:
    out = {}
    for h in sorted({e['soh'] for e in eps}, reverse=True):
        out[f'{h:.2f}'] = summarise([e for e in eps if e['soh'] == h], env)
    out['all'] = summarise(eps, env)
    return out


def print_table(name: str, table: Dict[str, dict]):
    print(f'\n{name}')
    print(f"{'SOH':>5} {'done%':>6} {'T [min]':>8} {'T/Tmin':>7} {'E [kJ]':>7} {'QoS%':>6} "
          f"{'V<Vmin%':>8} {'I>Imax%':>8} {'SOC_T<min%':>10} {'feas':>5}")
    for h, s in table.items():
        print(f"{h:>5} {100*s['completed']:6.1f} {s['mission_time_s']/60:8.2f} {s['t_ratio']:7.3f} "
              f"{s['energy_kj']:7.2f} {100*s['rate_qos']:6.2f} {100*s['rate_volt']:8.2f} "
              f"{100*s['rate_curr']:8.2f} {100*s['soc_viol']:10.1f} {str(s['feasible']):>5}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', nargs='*', default=[], help='checkpoint folder(s) of min_time.train')
    ap.add_argument('--baselines', nargs='*', default=['QoS-EPD', 'BA-EPD (full info)', 'DARO (full info)'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    ap.add_argument('--out', default=None, help='JSON output (default: <first ckpt>/evaluation.json)')
    args = ap.parse_args()

    from .agent import ConstrainedSAC
    results, cfg = {}, None
    for ck in args.ckpt:
        with open(os.path.join(ck, 'config.json')) as f:
            cfg = MinTimeConfig.from_dict(json.load(f)['env'])
        agent = ConstrainedSAC.from_checkpoint(ck)
        eps = evaluate_agent(agent, cfg, GRID, args.seeds)
        name = os.path.relpath(os.path.normpath(ck), os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints'))
        results[f'SAC ({name})'] = eps
    cfg = cfg or MinTimeConfig()
    for b in args.baselines:
        results[b] = evaluate_controller(b, cfg, GRID, args.seeds)
    env = MinTimeEnv(cfg, mode='test')
    tables = {}
    for name, eps in results.items():
        tables[name] = by_soh(eps, env)
        print_table(name, tables[name])
    out = args.out or (os.path.join(args.ckpt[0], 'evaluation.json') if args.ckpt else 'min_time_baselines.json')
    with open(out, 'w') as f:
        json.dump(dict(config=cfg.to_dict(), grid=GRID, summary=tables, episodes=results), f, indent=1)
    print(f'\n-> {out}')


if __name__ == '__main__':
    main()
