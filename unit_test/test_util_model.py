"""Tests of the utilization compute-power model and the application-load estimator
(stdlib unittest).

    python -m unittest unit_test.test_util_model -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluation  # noqa: E402,F401
from evaluation import EVAL_CONFIG  # noqa: E402
from evaluation.benchmark import POLICIES  # noqa: E402
from evaluation.metrics import run_episode  # noqa: E402
from envs.robot_env import (RobotParams, CPU_FREQ_GHZ, COMP_P0_W, COMP_K_U_W_PER_GHZ,  # noqa: E402
                            cpu_utilization, non_motor_power, tight_soc_init, fit_compute_power)
from envs.scenarios import build_suite, make_env  # noqa: E402
from envs.test_env import make_robot  # noqa: E402


class UtilPowerModel(unittest.TestCase):
    def test_default_is_util(self):
        if os.environ.get('DARO_COMPUTE_MODEL') is None:
            self.assertEqual(RobotParams().compute_model, 'util')

    def test_power_from_busy_load(self):
        """P = P0 + K_U u f + k_dyn (f/2)^3 with the utilization u reported by the environment."""
        p = RobotParams()
        p.compute_model = 'util'
        for v in (0.5, 2.0, 3.3, 5.0):
            for c in (1.0, 2.0, 3.0, 4.5):
                for f in CPU_FREQ_GHZ:
                    u = cpu_utilization(v, f, c, max(p.qos_ref))
                    expect = COMP_P0_W + COMP_K_U_W_PER_GHZ * u * f + p.compute_dynamic_w * (f / 2.0) ** 3
                    self.assertAlmostEqual(non_motor_power(v, f, c, p), expect, places=9)

    def test_fit_constants(self):
        p0, k_u, _, rmse, _ = fit_compute_power()
        self.assertAlmostEqual(p0, COMP_P0_W, places=2)
        self.assertAlmostEqual(k_u, COMP_K_U_W_PER_GHZ, places=2)
        self.assertLess(rmse, 0.5)


class AppLoadScenarios(unittest.TestCase):
    def test_soc0_constant_schedule_unchanged(self):
        a = tight_soc_init({}, 0.8, 2.0, 5000.0, 1.1)
        b = tight_soc_init({}, 0.8, 2.0, 5000.0, 1.1, app_load=((0.0, 1.0),))
        self.assertEqual(a, b)

    def test_soc0_follows_true_load(self):
        base = tight_soc_init({}, 0.8, 3.0, 5000.0, 1.1)
        up = tight_soc_init({}, 0.8, 3.0, 5000.0, 1.1, app_load=((0.0, 1.0), (300.0, 1.5)))
        self.assertGreater(up, base)


class KappaTracking(unittest.TestCase):
    def test_kappa_hat_tracks_pulse(self):
        """kappa_hat follows 1 -> 1.6 -> 1 within a few steps; QoS violations stay rare."""
        sc = [s for s in build_suite(('appload',)) if s.name == 'pulse_c2'][0]
        cls, over, _ = POLICIES['DA-Lag-RLS (w=16000)']
        cfg = dict(EVAL_CONFIG, **over)
        pol = cls(make_robot(cfg), cfg)
        self.assertEqual(pol.workload, 'util')
        env = make_env(cfg, sc)
        kap = []
        orig = pol.select_action

        def sa(obs, deterministic=True):
            a = orig(obs, deterministic)
            kap.append(pol._kappa)
            return a
        pol.select_action = sa
        m = run_episode(env, pol, seed=1, options=sc.options())
        # kap[t + 1] uses the measurement of step t (applied at mission time t s)
        for t, k_true in ((200, 1.0), (260, 1.6), (450, 1.6), (520, 1.0)):
            self.assertAlmostEqual(kap[t + 1], k_true, delta=0.05 * k_true, msg=f't={t}')
        self.assertLess(m['qos_viol_pct'], 1.0)


if __name__ == '__main__':
    unittest.main()
