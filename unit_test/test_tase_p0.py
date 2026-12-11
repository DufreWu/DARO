"""Regression tests for the T-ASE P0 fixes (stdlib unittest; no pytest needed).

    python -m unittest unit_test.test_tase_p0 -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluation  # noqa: E402,F401
from evaluation import EVAL_CONFIG  # noqa: E402
from evaluation.benchmark import POLICIES, _episode  # noqa: E402
from evaluation.metrics import run_episode  # noqa: E402
from envs.scenarios import build_suite, make_env  # noqa: E402
from envs.test_env import make_robot  # noqa: E402

SUITE = build_suite()
IDX = {(s.family, s.name): k for k, s in enumerate(SUITE)}


def run(name, family, scenario, seed_i=1, hook=None):
    """One benchmark episode; returns (metrics, policy)."""
    k = IDX[(family, scenario)]
    sc = SUITE[k]
    cls, over, _ = POLICIES[name]
    cfg = dict(EVAL_CONFIG, **over)
    pol = cls(make_robot(cfg), cfg)
    if hook:
        hook(pol)
    env = make_env(cfg, sc)
    m = run_episode(env, pol, seed=EVAL_CONFIG['seed'] + 1000 * k + seed_i,
                    charge_c_rate=cfg['charge_c_rate'], options=sc.options())
    return m, pol, env


class LegacyReproduction(unittest.TestCase):
    """The legacy settings (table compute model, workload from the event count only) must
    reproduce logs/paper/benchmark_events exactly (seed_i = 1). Run in a subprocess, since the
    compute model is the RobotParams default (DARO_COMPUTE_MODEL=measured)."""

    REF = [('AS-MF', 'tight', 'soh1.00_c3_k1.1', -1.3280421184868125, 2002.0),
           ('QoS-EPD', 'mismatch', 'payload+50%_c3', -1.3319649221347016, 564.0),
           ('BA-EPD+SOH', 'degradation', 'c1_soh0.975', -0.006749068288735005, 1285.0),
           ('DA-Lag-RLS (w=16000)', 'combined', 'payload+50%_soh1.00_c1_k1.1', -0.9437884527125384, 1516.0),
           ('DA-Lag-RLS (w=16000)', 'degradation', 'c1_soh0.975', -0.007407952288954078, 1346.0)]

    def test_returns_match_paper_log(self):
        import json, os, subprocess
        code = ("import json, sys; sys.path.insert(0, %r)\n"
                "import evaluation\n"
                "from evaluation import EVAL_CONFIG\n"
                "from evaluation.benchmark import _episode\n"
                "from envs.scenarios import build_suite\n"
                "S = build_suite(); I = {(s.family, s.name): k for k, s in enumerate(S)}\n"
                "out = []\n"
                "for name, fam, scn in json.loads(sys.argv[1]):\n"
                "    r = _episode(name, S[I[(fam, scn)]], I[(fam, scn)], 1, EVAL_CONFIG['seed'],\n"
                "                 extra={'lag_workload': 'events'})\n"
                "    out.append([r['return'], r['mission_time_s']])\n"
                "print(json.dumps(out))\n") % str(ROOT)
        arg = json.dumps([[n, f, c] for n, f, c, _, _ in self.REF])
        res = subprocess.run([sys.executable, '-c', code, arg], capture_output=True, text=True,
                             env=dict(os.environ, DARO_COMPUTE_MODEL='measured'), check=True)
        got = json.loads(res.stdout.strip().splitlines()[-1])
        for (name, _, _, ret, t), (r, tt) in zip(self.REF, got):
            self.assertAlmostEqual(r, ret, places=9, msg=name)
            self.assertEqual(tt, t, msg=name)


class SeparatedMetrics(unittest.TestCase):
    def test_return_decomposition(self):
        """legacy R = 2 d / L + (2 | -10) - j_exec, for completed and failed missions."""
        for name, fam, scn in [('AS-MF', 'tight', 'soh1.00_c3_k1.1'),
                               ('BA-EPD', 'degradation', 'c1_soh0.800'),
                               ('DA-Lag-RLS (w=16000)', 'tight', 'soh0.80_c2_k0.9')]:
            m, _, env = run(name, fam, scn)
            frac = env.distance_m / env.robot.mission_distance_m
            term = 2.0 if m['completed'] else -10.0
            self.assertAlmostEqual(m['return'], 2.0 * frac + term - m['j_exec'], places=9)
            self.assertGreaterEqual(m['j_da'], m['j_exec'])
            self.assertEqual(m['reserve_viol'] > 0, m['reserve_short'] > 0)

    def test_fail_reason(self):
        m, _, _ = run('QoS-EPD', 'mismatch', 'payload+50%_c3')
        self.assertEqual(m['fail_reason'], 'none')


class AblationIsolation(unittest.TestCase):
    """Each ablation removes only its component; the others stay active."""

    FAM, SCN = 'combined', 'payload+50%_soh0.80_c2_k1'

    def _trace(self, name):
        log = {'mu': [], 'lam': [], 'soh': [], 'th': []}

        def hook(pol):
            orig = pol.optimise

            def opt(q, c):
                out = orig(q, c)
                log['mu'].append(getattr(pol, '_mu_E', 0.0) + getattr(pol, '_mu_t', 0.0))
                log['lam'].append(pol._lam)
                log['soh'].append(pol._soh)
                log['th'].append(tuple(pol.th))
                return out
            pol.optimise = opt
        m, pol, env = run(name, self.FAM, self.SCN, hook=hook)
        return log, pol, env

    def _active(self, log, pol, env, mu=True, lam=True, rls=True, soh=True):
        self.assertEqual(max(log['mu']) > 0, mu, 'degradation prices')
        if lam is not None:
            self.assertEqual(len(set(log['lam'])) > 1, lam, 'price optimisation')
        self.assertGreater(pol.diag['plans'], 0, 'planner runs')
        self.assertEqual(any(t != (1.0, 1.0, 1.0) for t in log['th']), rls, 'RLS')
        self.assertEqual(min(log['soh']) < 0.99, soh, 'SOH estimation')

    def test_daro_all_active(self):
        self._active(*self._trace('DA-Lag-RLS (w=16000)'))

    def test_fixed_lambda_keeps_others(self):
        log, pol, env = self._trace('DARO fixed lambda=0')
        self._active(log, pol, env, lam=False)
        self.assertEqual(set(log['lam']), {0.0})

    def test_wo_deg_prices(self):
        log, pol, env = self._trace('DARO w/o deg prices')
        self._active(log, pol, env, mu=False)
        self.assertTrue(pol.use_deg_plan)

    def test_wo_deg_planner(self):
        log, pol, env = self._trace('DARO w/o deg planner')
        self._active(log, pol, env)
        self.assertFalse(pol.use_deg_plan)
        self.assertEqual(pol._plan_deg_cost(1e4, 1e3), 0.0)

    def test_wo_rls(self):
        log, pol, env = self._trace('DARO w/o RLS')
        self._active(log, pol, env, rls=False, lam=None)   # lam may legitimately stay constant
        self.assertIsNone(pol.lam_fixed)

    def test_wo_soh(self):
        self._active(*self._trace('DARO w/o SOH est'), soh=False)

    def test_gt_soh_reads_truth(self):
        log, pol, env = self._trace('DARO GT-SOH')
        self.assertTrue(all(abs(s - env.battery.soh) < 1e-6 for s in log['soh'][1:]))

    def test_mode_switch_is_architecture_replacement(self):
        """'DARO w/o lambda' replaces the whole rule: degradation prices never enter."""
        log, pol, env = self._trace('DARO w/o lambda')
        self.assertEqual(max(log['mu']), 0.0)


class PlannerFeasibility(unittest.TestCase):
    def test_selected_lambda_feasible_after_relinearisation(self):
        """The executed schedule (with re-linearised prices) satisfies the cutoff constraint,
        except for budget-guard plans (P0-G5): those must be feasible at the optimistic SOH
        or within the first lag_budget_guard_n consecutive infeasible plans."""
        bad, guard_bad, n_guard = [], [], [0]

        def hook(pol):
            orig = pol._plan_cost

            def plan(q_ref, c_safe, c_fc, d):
                g0 = pol.diag['guard_plans']
                mode, x = orig(q_ref, c_safe, c_fc, d)
                if pol.diag['guard_plans'] > g0:
                    n_guard[0] += 1
                    if not (pol._infeas_n == 0 or pol._infeas_n < pol.budget_guard_n):
                        guard_bad.append((pol._k, x))
                elif mode == 'lag':
                    e = pol._schedule(c_fc, q_ref, x)[2]
                    if pol._eta * (1 + pol.last_safety) * e * d > pol._usable_energy_j(pol.soc_floor) + 1e-9:
                        bad.append((pol._k, x))
                return mode, x
            pol._plan_cost = plan
        for scn in ('soh0.80_c2_k0.9', 'soh1.00_c3_k0.9', 'soh0.80_c3_k0.9'):
            for i in range(3):
                run('DA-Lag-RLS (w=16000)', 'tight', scn, seed_i=i, hook=hook)
        self.assertEqual(bad, [])
        self.assertEqual(guard_bad, [])


class SohGrid(unittest.TestCase):
    def test_runs_and_plans(self):
        m, pol, _ = run('SOH-Grid', 'degradation', 'c1_soh1.000')
        self.assertEqual(m['completed'], 1.0)
        self.assertGreater(pol.diag['plans'], 0)


class Fallback(unittest.TestCase):
    def test_infeasible_plan_enters_budget_mode(self):
        """When no price is feasible the controller must not keep driving a plan that its
        own prediction says crosses the cutoff (legacy behaviour drove lam = 1e3)."""
        m, pol, _ = run('DA-Lag-RLS (w=16000)', 'tight', 'soh0.80_c2_k0.9', seed_i=0)
        if pol.diag.get('infeasible_plans', 0):
            self.assertGreater(pol.diag['budget_plans'], 0)


@unittest.skipUnless(__import__('os').environ.get('TASE_SLOW'), 'slow (35 km mission); set TASE_SLOW=1')
class AgedFullSoh(unittest.TestCase):
    """P0-G5 (OPEN): on an aged, fully charged pack the low-biased SOH estimate drives DARO into
    budget mode, which GT-SOH avoids. Marked expectedFailure until the estimator is fixed; when
    this test starts passing (unexpected success), the issue is resolved."""

    @unittest.expectedFailure
    def test_estimated_soh_does_not_trigger_budget_mode(self):
        from evaluation.robust_aged_full import suite, BASE_SEED
        S = suite()
        k = [s.name for s in S].index('soh0.80_c2_k1')
        cls, over, _ = POLICIES['DA-Lag-RLS (w=16000)']
        cfg = dict(EVAL_CONFIG, **over)
        pol = cls(make_robot(cfg), cfg)
        m = run_episode(make_env(cfg, S[k]), pol, seed=BASE_SEED + 1000 * k, charge_c_rate=cfg['charge_c_rate'],
                        options=S[k].options())
        self.assertEqual(pol.diag['budget_plans'], 0)
        self.assertLess(m['qos_viol_pct'], 5.0)


if __name__ == '__main__':
    unittest.main()
