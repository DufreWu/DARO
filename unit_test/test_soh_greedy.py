"""SOH-Greedy baseline (T-ASE revision P0-2), stdlib unittest.

    python -m unittest unit_test.test_soh_greedy -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluation  # noqa: E402,F401
from evaluation import EVAL_CONFIG  # noqa: E402
from evaluation.benchmark import POLICIES, BMS  # noqa: E402
from evaluation.metrics import run_episode  # noqa: E402
from envs.scenarios import build_suite, make_env  # noqa: E402
from envs.test_env import make_robot  # noqa: E402
from methods.lag_rls import LagRLSEPD  # noqa: E402
from methods.soh_greedy import SohGreedy  # noqa: E402


def _make(name):
    cls, over, _ = POLICIES[name]
    cfg = dict(EVAL_CONFIG, **over)
    return cls(make_robot(cfg), cfg), cfg


class SohGreedyTest(unittest.TestCase):
    def test_same_components_as_daro(self):
        g, _ = _make('SOH-Greedy')
        d, _ = _make('DA-Lag-RLS (w=16000)')
        self.assertIsInstance(g, LagRLSEPD)
        for a in ('soh_mode', 'use_rls', 'use_probe', 'use_eta', 'use_cd', 'workload', 'qos_mode',
                  'rho', 'c_unc', 'safety', 'soc_reserve'):
            self.assertEqual(getattr(g, a), getattr(d, a), a)
        np.testing.assert_array_equal(g.v_grid, d.v_grid)
        self.assertNotIn('deg_weight', POLICIES['SOH-Greedy'][1])   # no degradation cost

    def test_fastest_within_budget(self):
        """After the probing phase, the executed (v, f) is the fastest QoS-feasible point
        whose energy per metre fits the reserve budget (or the least-energy point)."""
        sc = next(s for s in build_suite(('tight',)) if 'soh1.00_c2_k1.25' in s.name)
        g, cfg = _make('SOH-Greedy')
        env = make_env(cfg, sc)
        g.attach_sensors(env, 1)
        obs, _ = env.reset(seed=1, options=sc.options())
        g.reset()
        for _ in range(200):
            obs, *_ = env.step(g.select_action(obs))
        q_ref = float(min(env.robot.qos_ref))
        e2, ok = g._candidates(g.c_hat, q_ref)
        budget = g._usable_energy_j(g.soc_reserve) / (g._eta * (1 + g.safety) * g._d_rem)
        mode, (v, f) = g._greedy(q_ref, g.c_hat, g.c_hat)
        fit = ok & (e2 <= budget)
        self.assertEqual(mode, 'greedy')
        if fit.any():
            self.assertAlmostEqual(v, float(g.v_grid[np.flatnonzero(fit.any(axis=1))[-1]]))
            self.assertTrue(e2[np.flatnonzero(g.v_grid == v)[0]].min() <= budget + 1e-9)

    def test_margin_variant_is_slower(self):
        sc = next(s for s in build_suite(('tight',)) if 'soh1.00_c2_k1' in s.name)
        t = {}
        for name in ('SOH-Greedy', 'SOH-Greedy eps=0.3'):
            pol, cfg = _make(name)
            m = run_episode(make_env(cfg, sc), pol, seed=3, options=sc.options())
            t[name] = m['mission_time_s']
            self.assertEqual(m['completed'], 1.0)
        self.assertGreaterEqual(t['SOH-Greedy eps=0.3'], t['SOH-Greedy'])


if __name__ == '__main__':
    unittest.main()
