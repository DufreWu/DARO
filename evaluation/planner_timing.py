"""Single-process timing of DARO vs. the planner period T_p (baseline_replan_s).

Per T_p: mean and 99th-percentile decision time per step, the mean time of one planner
call (_plan_lag) and the number of changes of the planner output (lam or budget action) per
mission, on every k-th scenario of the suite with one seed. Run on an idle machine.

    python -m evaluation.planner_timing --every 8
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import EVAL_CONFIG
from .benchmark import POLICIES
from .metrics import run_episode
from .scenarios import build_suite, make_env
from envs.test_env import make_robot


class _Probe:
    def __init__(self, pol):
        self.pol, self.steps, self.plans, self.lams = pol, [], [], []
        orig = pol._plan_lag

        def timed(*a, **k):
            t0 = time.perf_counter()
            r = orig(*a, **k)
            self.plans.append(time.perf_counter() - t0)
            self.lams.append(r[1] if r[0] == 'lag' else ('budget', r[1]))
            return r
        pol._plan_lag = timed

    needs_sensors = property(lambda self: bool(getattr(self.pol, 'needs_sensors', False)))

    def attach_sensors(self, env, seed=0):
        self.pol.attach_sensors(env, seed)

    def reset(self):
        self.pol.reset()

    def select_action(self, obs, deterministic=True):
        t0 = time.perf_counter()
        a = self.pol.select_action(obs, deterministic)
        self.steps.append(time.perf_counter() - t0)
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=8, help='use every k-th scenario')
    ap.add_argument('--out', default='logs/paper/benchmark_tp/timing.json')
    args = ap.parse_args()
    suite = build_suite()[::args.every]
    names = ['DARO Tp=1', 'DARO Tp=2', 'DARO Tp=5', 'DA-Lag-RLS (w=16000)', 'DARO Tp=20',
             'DARO Tp=30', 'DARO Tp=60', 'DARO Tp=inf']
    res = {}
    for n in names:
        cls, over, _ = POLICIES[n]
        cfg = dict(EVAL_CONFIG, **over)
        steps, plans, changes = [], [], []
        for k, sc in enumerate(suite):
            pr = _Probe(cls(make_robot(cfg), cfg))
            run_episode(make_env(cfg, sc), pr, seed=EVAL_CONFIG['seed'] + 1000 * k,
                        charge_c_rate=cfg['charge_c_rate'], options=sc.options())
            steps += pr.steps
            plans += pr.plans
            changes.append(sum(a != b for a, b in zip(pr.lams, pr.lams[1:])))
        s, p = 1e3 * np.array(steps), 1e3 * np.array(plans)
        res[n] = dict(step_mean_ms=float(s.mean()), step_p99_ms=float(np.percentile(s, 99)),
                      step_max_ms=float(s.max()), plan_mean_ms=float(p.mean()),
                      plans_per_step=len(p) / len(s), n_steps=len(s),
                      lam_changes_per_mission=float(np.mean(changes)), n_missions=len(changes))
        print(f"{n:<22} step {s.mean():.2f} ms (p99 {np.percentile(s, 99):.2f}, max {s.max():.1f})"
              f"  plan {p.mean():.2f} ms x {len(p) / len(s):.3f}/step"
              f"  lam changes {np.mean(changes):.1f}/mission", flush=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
