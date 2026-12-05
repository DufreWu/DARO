"""SOH-Grid: SOH-aware constrained grid search for minimum mission time (T-ASE P0-H).

A strong alternative to DARO with the SAME information and estimators (on-line SOH/SOC
estimate, RLS power model with speed probing, loss factor eta, complexity change
detection, expected-QoS DVFS selection under the chance constraint). Only the mission-
level decision differs: instead of pricing energy with lam (and degradation), the
planner directly solves the time-minimal constant-speed problem every replan_s steps,

    v_plan = max { v in V : eta (1 + eps) e(v) d <= E_av(SOC_res) }            (reserve kept)
           else max { v : eta (1 + eps_last) e(v) d <= E_av(SOC_f) }           (reserve used)
           else BA-EPD budget mode (QoS relaxed; completion first),

where e(v) is the energy per metre of speed v with the DVFS level chosen by the same
expected-QoS rule (Pr[q < q_ref] <= rho). Per step it drives v_plan with the DVFS level
chosen at the current complexity estimate. No time/energy weights are used, so it is
also a check that DARO's gain is not an artefact of sharing the evaluation weights.
"""

from __future__ import annotations

import numpy as np

from envs.robot_env import non_motor_power, CPU_FREQ_GHZ, throughput_max_speed, \
    throughput_freq_required, quantize_freq

from .baselines import BatteryAwareEPD
from .lag_rls import LagRLSEPD


class SohBudgetGrid(LagRLSEPD):
    name = 'SOH-Grid'

    def _per_speed(self, c: float, q_ref: float):
        """(DVFS level per speed, energy per metre per speed, QoS-feasible mask)."""
        p = self.p
        qc, pv = self._qos_cost(c, q_ref)
        lv = CPU_FREQ_GHZ <= p.f_max + 1e-9
        e2 = (self._p_motor[:, None]
              + non_motor_power(self.v_grid[:, None], CPU_FREQ_GHZ[None, :], c, p)) / self.v_grid[:, None]
        L = max(self._L, 1.0)
        # energy + expected QoS penalty per metre at fixed speed (lam = 0 weights)
        cost = p.w_energy / L * e2 + p.w_qos / (L / p.v_ref_mps) * qc / self.v_grid[:, None]
        ok2 = (pv <= self.rho + 1e-9) & lv[None, :]
        idx = np.argmin(np.where(ok2, cost, np.inf), axis=1)
        feas = ok2.any(axis=1)
        rows = np.arange(len(self.v_grid))
        return CPU_FREQ_GHZ[idx], e2[rows, idx], feas

    def _plan_speed(self, q_ref, c_safe):
        c_fc = self._c_sum / self._c_n if self._c_n else (self.c_hat or 1.0)
        d = self._d_rem
        _, e, feas = self._per_speed(c_fc, q_ref)
        for floor, safety in ((self.soc_reserve, self.safety), (self.soc_floor, self.last_safety)):
            ok = feas & (self._eta * (1.0 + safety) * e * d <= self._usable_energy_j(floor))
            if ok.any():
                return 'speed', float(self.v_grid[np.flatnonzero(ok)[-1]])
        mode, action = BatteryAwareEPD._plan(self, q_ref, c_safe)
        return ('budget', action) if mode == 'budget' else ('speed', float(self.v_grid[0]))

    def optimise(self, q_ref: float, c: float):
        if self._k % self.replan_s == 0:
            self._mode, x = self._plan_speed(q_ref, c)
            self.diag['plans'] += 1
            if self._mode == 'budget':
                self._action = x
                self.diag['budget_plans'] += 1
            else:
                self._v_plan = x
        self._k += 1
        if self._mode == 'budget':
            self.diag['budget_steps'] += 1
            return self._action
        f_lv, _, feas = self._per_speed(self.c_hat or 1.0, q_ref)
        i = int(np.argmin(np.abs(self.v_grid - self._v_plan)))
        if not feas[i]:                       # QoS unreachable at v_plan now: fastest feasible below
            j = np.flatnonzero(feas[:i + 1])
            i = int(j[-1]) if j.size else 0
        v, f = float(self.v_grid[i]), float(f_lv[i])
        ph = (self._k - 1) // self.probe_s     # same speed probing as DARO (RLS identifiability)
        if self.use_probe and ph < len(self.probe) and self.probe[ph] != 1.0:
            p, cs = self.p, (self.c_hat or 1.0) * (1.0 + self.jitter)
            v = float(np.clip(v * self.probe[ph], p.v_min,
                              min(p.v_max, throughput_max_speed(p.f_max, q_ref * self.margin, cs))))
            f = quantize_freq(throughput_freq_required(v, q_ref * self.margin, cs))
        return v, f
