"""Plant / controller separation of the battery model (stdlib unittest).

    python -m unittest unit_test.test_battery_independence -v

Checks that the 'independent' plant battery (LiPo cells 3-4) is used by the simulated
robot only, that the controllers keep their nominal model, that the parameter sets were
identified on disjoint cells, and that the default configuration is unchanged.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluation  # noqa: E402,F401
from evaluation import EVAL_CONFIG  # noqa: E402
from evaluation.benchmark import POLICIES, BMS  # noqa: E402
from evaluation.metrics import run_episode  # noqa: E402
import envs.robot_env as renv  # noqa: E402
from envs.scenarios import build_suite, make_env  # noqa: E402
from envs.test_env import make_robot  # noqa: E402

PARAMS = renv.BATTERY_PARAMS_DIR
DA = 'DA-Lag-RLS (w=16000)'


def _load(name):
    return json.loads((PARAMS / name).read_text())


class BatteryIndependence(unittest.TestCase):
    def setUp(self):
        self._saved = (renv.BATTERY_NOMINAL, renv.BATTERY_PLANT)
        self.cfg = dict(EVAL_CONFIG, **BMS)
        self.sc = next(s for s in build_suite(('tight',)) if s.tags.get('c') == 2)

    def tearDown(self):
        renv.set_battery_nominal(self._saved[0])
        renv.set_battery_plant(self._saved[1])

    def _setup(self, nominal, plant):
        renv.set_battery_nominal(nominal)
        renv.set_battery_plant(plant)

    def test_cells_disjoint(self):
        """Controller sets (fit on cells 1-2) and plant / evaluator sets share no training cell."""
        ctrl = set(_load('lipo_fit_parameters.json')['train_dataset_ids'])
        ctrl |= set(_load('pulse_rc_fit.json')['train_cells'])
        ctrl |= set(_load('battery_nominal_corrected.json')['cells'])
        plant = set(_load('battery_plant_independent.json')['cells'])
        fade = set(_load('ah_fade_independent.json')['cells'])
        self.assertEqual(ctrl, {1, 2})
        self.assertFalse(ctrl & plant)
        self.assertFalse(ctrl & fade)

    def test_default_plant_is_nominal(self):
        if renv.BATTERY_PLANT != 'nominal':
            self.skipTest('DARO_BATTERY_PLANT set')
        env = make_env(self.cfg, self.sc)
        self.assertIsNone(env.battery.ocv_table)
        self.assertEqual(env.battery_plant, 'nominal')

    def test_independent_plant_only_in_env(self):
        self._setup('corrected', 'independent')
        env = make_env(self.cfg, self.sc)
        pol = POLICIES[DA][0](make_robot(self.cfg), self.cfg)
        self.assertIn('battery_plant_independent', env.ecm_params.source)
        self.assertIsNotNone(env.battery.ocv_table)
        # the controller's SOH estimator keeps the nominal (cells 1-2) ECM ...
        self.assertIn('battery_nominal_corrected', pol.soh_est.ecm.source)
        # ... and the nominal OCV differs from the plant's
        b = env.battery
        b.soc = 0.5
        self.assertGreater(abs(b._ocv() - renv._voc(0.5, b.soh)), 1e-3)

    def test_controller_blind_to_plant_setting(self):
        """A controller built under either plant setting has the same internal model."""
        models = []
        for plant in ('nominal', 'independent'):
            self._setup('corrected', plant)
            pol = POLICIES[DA][0](make_robot(self.cfg), self.cfg)
            e = pol.soh_est.ecm
            models.append((e.source, e.values(0.5), e.aged(0.5, 0.9), renv._voc(0.5, 0.9)))
        self.assertEqual(models[0], models[1])

    def test_episode_and_independent_fade(self):
        self._setup('corrected', 'independent')
        env = make_env(self.cfg, self.sc)
        pol = POLICIES[DA][0](make_robot(self.cfg), self.cfg)
        m = run_episode(env, pol, seed=0, options=self.sc.options())
        self.assertGreater(m['delta_soh_ah_ppm'], 0.0)
        self.assertGreater(m['delta_soh_ppm'], 0.0)
        # charge-throughput fade: N_efc = SOC0 - SOC_end
        k = _load('ah_fade_independent.json')['k_per_efc']
        dod = env.soc_init - float(env.battery.soc)
        self.assertAlmostEqual(m['delta_soh_ah_ppm'], 1e6 * env.soh_init * (1 - pow(2.718281828459045, -k * dod)),
                               delta=1e-3)


if __name__ == '__main__':
    unittest.main()
