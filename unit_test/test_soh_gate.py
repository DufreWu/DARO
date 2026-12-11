"""P0-G5: identifiability gate of the SOH estimator (synthetic BMS observations)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.robot_env import ECMParams, _voc          # noqa: E402
from envs.test_env import make_robot                # noqa: E402
from evaluation import EVAL_CONFIG                  # noqa: E402
from methods.soh_estimator import SohEstimator      # noqa: E402


def _feed(est, soh, soc0, steps, i=2.0, r0_scale=1.0, ocv_off=0.0, d_soc=2e-5):
    """Steady discharge at current i; true cell with the given SOH and R0 / OCV deviation."""
    p, ecm = est.p, est.ecm
    for k in range(steps):
        used = k * d_soc                              # charge used / rated capacity
        s = soc0 - used / soh
        r0, r1, _, r2, _ = ecm.aged(s, soh)
        v = _voc(s, soh, p.V_nom) + ocv_off - i * (r0_scale * r0 + r1 + r2)
        obs = np.zeros(12, dtype=np.float32)
        obs[2], obs[5], obs[7] = soc0 - used, v, i
        est.update(obs)


class SohGate(unittest.TestCase):
    def setUp(self):
        self.robot = make_robot(dict(EVAL_CONFIG, battery_obs='bms'))

    def test_full_charge_bias_held_at_prior(self):
        """Full charge, R0 x 1.26: ungated estimate is biased low; the gate holds the prior."""
        off = SohEstimator(self.robot, dict(soh_gate=False))
        _feed(off, 1.0, 1.0, 600, r0_scale=1.26)
        self.assertLess(off.soh, 0.96)
        on = SohEstimator(self.robot, {})
        _feed(on, 1.0, 1.0, 600, r0_scale=1.26)
        self.assertFalse(on.released)
        self.assertEqual(on.soh, 1.0)
        self.assertGreater(on.err_bound, on.gate_tol)

    def test_low_soc_released_and_accurate(self):
        """Low SOC (steep OCV), nominal cell: the gate opens and the estimate is unbiased."""
        est = SohEstimator(self.robot, {})
        _feed(est, 0.8, 0.35, 600)
        self.assertTrue(est.released)
        self.assertAlmostEqual(est.soh, 0.8, delta=0.011)
        self.assertLessEqual(est.soh_upper(), 1.0)
        self.assertGreaterEqual(est.soh_upper(), est.soh)

    def test_gate_off_is_legacy(self):
        """soh_gate=False: the estimate is never held (pre-P0-G5 behaviour)."""
        a = SohEstimator(self.robot, dict(soh_gate=False))
        _feed(a, 0.9, 0.6, 300, r0_scale=1.1)
        self.assertTrue(a.released)
        self.assertEqual(a.soh_upper(), min(1.0, a.soh + a.err_bound))


if __name__ == '__main__':
    unittest.main()
