"""SOH-Greedy: SOH-aware greedy mission-time baseline (T-ASE revision, P0-2).

Same information, estimators and models as DARO (LagRLSEPD): on-line SOH/SOC estimate,
RLS power model with speed probing, loss factor eta, workload estimate with change
detection, the expected-QoS predictor and the speed x DVFS candidate grid. Only the
decision rule differs: no energy price, no degradation cost, no look-ahead. At every
control step it drives the fastest QoS-feasible configuration whose energy per metre fits
the remaining budget per metre at the current workload estimate,

    b_t = E_av(SOC_res) / (eta (1 + eps_r) d_rem)        (budget above the reserve)
    (v, f) = argmax v  s.t.  Pr[q < q_ref] <= rho,  e(v, f) <= b_t,
             ties: least energy per metre;

if nothing fits the budget, the QoS-feasible configuration with the least energy per metre
(best effort to keep the reserve); if no configuration is QoS-feasible, DARO's budget mode
(QoS relaxed, completion first).
"""

from __future__ import annotations

import numpy as np

from envs.robot_env import CPU_FREQ_GHZ, quantize_freq, throughput_freq_required, \
    throughput_max_speed

from .lag_rls import LagRLSEPD


class SohGreedy(LagRLSEPD):
    name = 'SOH-Greedy'

    def reset(self):
        super().reset()
        if hasattr(self, 'diag'):
            self.diag.update(fit_steps=0, min_energy_steps=0)

    def _candidates(self, c: float, q_ref: float):
        """Energy per metre e[v, f] and the QoS-feasibility mask over the candidate grid,
        with DARO's adaptive power model and expected-QoS predictor."""
        p = self.p
        _, pv = self._qos_cost(c, q_ref)
        lv = CPU_FREQ_GHZ <= p.f_max + 1e-9
        e2 = (self._p_motor[:, None]
              + self._p_nm(self.v_grid[:, None], CPU_FREQ_GHZ[None, :], c, p)) / self.v_grid[:, None]
        return e2, (pv <= self.rho + 1e-9) & lv[None, :]

    def _greedy(self, q_ref: float, c: float, c_safe: float):
        e2, ok = self._candidates(c, q_ref)
        d = max(self._d_rem, 1e-6)
        budget = self._usable_energy_j(self.soc_reserve) / (self._eta * (1.0 + self.safety) * d)
        fit = ok & (e2 <= budget)
        if fit.any():
            i = int(np.flatnonzero(fit.any(axis=1))[-1])           # fastest speed
            l = int(np.argmin(np.where(fit[i], e2[i], np.inf)))     # least energy at it
            self.diag['fit_steps'] += 1
            return 'greedy', (float(self.v_grid[i]), float(CPU_FREQ_GHZ[l]))
        if ok.any():                                               # least energy, QoS kept
            i, l = np.unravel_index(int(np.argmin(np.where(ok, e2, np.inf))), e2.shape)
            self.diag['min_energy_steps'] += 1
            return 'greedy', (float(self.v_grid[i]), float(CPU_FREQ_GHZ[l]))
        return self._budget_mode(q_ref, c_safe)

    def optimise(self, q_ref: float, c: float):
        self._mode, (v, f) = self._greedy(q_ref, self.c_hat or 1.0, c)
        self.diag['plans'] += 1
        self._k += 1
        if self._mode == 'budget':
            self.diag['budget_plans'] += 1
            self.diag['budget_steps'] += 1
            return v, f
        ph = (self._k - 1) // self.probe_s          # same speed probing as DARO (RLS)
        if self.use_probe and ph < len(self.probe) and self.probe[ph] != 1.0:
            p, cs = self.p, (self.c_hat or 1.0) * (1.0 + self.jitter)
            v = float(np.clip(v * self.probe[ph], p.v_min,
                              min(p.v_max, throughput_max_speed(p.f_max, q_ref * self.margin, cs))))
            f = quantize_freq(throughput_freq_required(v, q_ref * self.margin, cs))
        return v, f
