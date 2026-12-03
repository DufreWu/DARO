"""Train the minimum-mission-time constrained SAC.

    cd rl_train/daro_sac
    python -m min_time.train --seed 0                       # -> checkpoints/min_time/seed_0
    python -m min_time.train --seeds 0 1 2 --workers 3
    python -m min_time.train --seed 0 --steps 20000 --tag smoke   # quick check
    python -m min_time.train --seed 0 --obs paper           # state = [SOC, SOH, V, I, v, d_rem] only
    python -m min_time.train --seed 0 --battery-obs bms     # SOH unknown (=1), BMS coulomb-counted SOC

Outputs in checkpoints/min_time[/<tag>]/seed_<s>/:
  config.json, best/ (lowest validation score, feasibility first), last/, train_log.jsonl
  (one line per episode), val_log.jsonl (one line per validation).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch

from . import REPO_ROOT  # noqa: F401
from .agent import ConstrainedSAC
from .env import MinTimeEnv, MinTimeConfig, COSTS
from .evaluate import VAL_GRID, evaluate_agent, summarise

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # rl_train/daro_sac

TRAIN = dict(steps=400_000, warmup=10_000, update_every=1, batch=128, hidden=(128, 128),
             lr=3e-4, gamma=0.999, gamma_cost=0.999, tau=0.005, alpha0=0.1,
             lam_lr=0.005, lam_window=20, lam_init=0.0, val_every_steps=25_000, device='cpu')


def train(seed: int, env_cfg: MinTimeConfig, tcfg: dict, out: str, threads: int = 1) -> dict:
    torch.set_num_threads(threads)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(dict(seed=seed, env=env_cfg.to_dict(), train=tcfg), f, indent=1)
    env = MinTimeEnv(env_cfg, mode='train')
    agent = ConstrainedSAC(env.obs_dim, env.act_dim, env.n_costs, env.limits(),
                           hidden=tuple(tcfg['hidden']), lr=tcfg['lr'], gamma=tcfg['gamma'],
                           gamma_cost=tcfg['gamma_cost'], tau=tcfg['tau'], batch=tcfg['batch'],
                           alpha0=tcfg['alpha0'], lam_lr=tcfg['lam_lr'], lam_init=tcfg['lam_init'],
                           cost_names=COSTS, seed=seed, device=tcfg['device'])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    ep_seed = np.random.SeedSequence([seed, 2]).generate_state(1)[0]
    obs, _ = env.reset(seed=int(ep_seed))
    recent, ep_i, best, t0 = [], 0, None, time.time()
    flog = open(os.path.join(out, 'train_log.jsonl'), 'w')
    vlog = open(os.path.join(out, 'val_log.jsonl'), 'w')
    losses = {}
    meta = dict(seed=seed, env=env_cfg.to_dict(), train=tcfg)

    def save(sub, **extra):
        agent.save(os.path.join(out, sub), extra=extra)
        with open(os.path.join(out, sub, 'config.json'), 'w') as f:
            json.dump(meta, f, indent=1)
    for step in range(1, tcfg['steps'] + 1):
        a = rng.uniform(-1, 1, env.act_dim) if step <= tcfg['warmup'] else agent.act(obs)
        obs2, r, c, done, info = env.step(a)
        agent.buf.add(obs, a, r, c, obs2, float(done))
        obs = obs2
        if step > tcfg['warmup'] and step % tcfg['update_every'] == 0:
            losses = agent.update()
        if done:
            ep = info['episode']
            recent.append(env.episode_constraint_values(ep))
            recent = recent[-tcfg['lam_window']:]
            if step > tcfg['warmup']:
                agent.update_lambda(np.mean(recent, axis=0))
            ep_i += 1
            flog.write(json.dumps(dict(ep=ep_i, step=step, **{k: float(v) for k, v in ep.items()},
                                       lam=agent.lam.tolist(), **losses)) + '\n')
            if ep_i % 20 == 0:
                flog.flush()
                print(f'[seed {seed}] step {step:7d} ep {ep_i:5d} L={ep["L"]:.0f} SOH={ep["soh"]:.2f} '
                      f'T/Tmin={ep["mission_time_s"] / (ep["L"] / 5.0):.2f} done={ep["completed"]:.0f} '
                      f'qos={ep["rate_qos"]:.3f} V={ep["rate_volt"]:.3f} I={ep["rate_curr"]:.3f} '
                      f'soc_end={ep["soc_end"]:.3f} lam={np.round(agent.lam, 2).tolist()} '
                      f'alpha={agent.alpha:.3f} ({time.time() - t0:.0f}s)', flush=True)
            obs, _ = env.reset()
        if step % tcfg['val_every_steps'] == 0 or step == tcfg['steps']:
            s = summarise(evaluate_agent(agent, env_cfg, VAL_GRID), env)
            key = (not s['feasible'], s['score'])
            improved = best is None or key < best
            if improved:
                best = key
                save('best', step=step, val=s)
            vlog.write(json.dumps(dict(step=step, lam=agent.lam.tolist(), best=improved, **s)) + '\n')
            vlog.flush()
            print(f'[seed {seed}] VAL step {step}: T/Tmin={s["t_ratio"]:.3f} done={s["completed"]:.2f} '
                  f'qos={s["rate_qos"]:.4f} V={s["rate_volt"]:.4f} I={s["rate_curr"]:.4f} '
                  f'soc={s["soc_viol"]:.3f} feasible={s["feasible"]} score={s["score"]:.3f}'
                  f'{"  *best*" if improved else ""}', flush=True)
            save('last', step=step)
    flog.close(); vlog.close()
    return dict(seed=seed, best=best, minutes=(time.time() - t0) / 60)


def _run(args):
    return train(*args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seeds', type=int, nargs='*')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--steps', type=int)
    ap.add_argument('--tag', default='', help='subfolder of checkpoints/min_time')
    ap.add_argument('--obs', choices=('ext', 'paper'))
    ap.add_argument('--battery-obs', choices=('true', 'bms'))
    ap.add_argument('--v-min', type=float, help='V_min [V]')
    ap.add_argument('--i-max', type=float, help='I_max [A]')
    ap.add_argument('--soc-min', type=float, help='SOC_min')
    ap.add_argument('--device', default=None)
    args = ap.parse_args()

    env_cfg = MinTimeConfig()
    for k, v in (('obs', args.obs), ('battery_obs', args.battery_obs), ('v_min_volt', args.v_min),
                 ('i_max_amp', args.i_max), ('soc_min', args.soc_min)):
        if v is not None:
            setattr(env_cfg, k, v)
    tcfg = dict(TRAIN)
    if args.steps:
        tcfg['steps'] = args.steps
        tcfg['val_every_steps'] = min(tcfg['val_every_steps'], max(args.steps // 4, 1000))
        tcfg['warmup'] = min(tcfg['warmup'], args.steps // 5)
    if args.device:
        tcfg['device'] = args.device
    root = os.path.join(HERE, 'checkpoints', 'min_time', args.tag)
    seeds = args.seeds if args.seeds else [args.seed]
    jobs = [(s, env_cfg, tcfg, os.path.join(root, f'seed_{s}'), args.threads) for s in seeds]
    if args.workers > 1 and len(jobs) > 1:
        with Pool(min(args.workers, len(jobs))) as pool:
            res = pool.map(_run, jobs)
    else:
        res = [_run(j) for j in jobs]
    for r in res:
        print(r)


if __name__ == '__main__':
    main()
