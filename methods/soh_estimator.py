"""On-line SOH estimation from BMS observations (shared by BA-EPD+SOH and Lag-RLS).

For each candidate SOH h (grid), SOC_true(h) = SOC0 - (SOC0 - SOC_bms) / h and the predicted
terminal voltage OCV(SOC_true(h), h) - I (R0(h) + R1(h) + R2(h)) (nominal ECM, steady RC branches);
h = argmin of the EMA of squared voltage residuals over near-steady steps.

Identifiability gate (T-ASE P0-G5, config soh_gate, default on): the fit uses the absolute
terminal voltage, so an unmodelled per-cell R0 / OCV deviation is absorbed as a SOH error of
about 0.1 * B / S, with S = |V_pred(h=1) - V_pred(h=0.9)| at the operating point and the a-priori
bias bound B = soh_r0_tol * R0_nom * I + soh_ocv_tol_v. Near full charge (flat OCV) S is small,
so the estimate is held at the prior (rated, 1.0) until this bound has stayed <= soh_gate_tol
for soh_gate_n steady steps; err_bound exposes the (EMA) bound for the planner.
"""

from __future__ import annotations

import numpy as np

from envs.robot_env import RobotParams, ECMParams, _voc


class SohEstimator:
    """On-line SOH estimate from BMS observations (battery_obs='bms').

    For each candidate SOH h (grid), SOC_true(h) = SOC0 - (SOC0 - SOC_bms) / h (the BMS
    counts charge against the rated capacity) and the predicted terminal voltage is
    OCV(SOC_true(h), h) - I (R0(h) + R1(h) + R2(h)) (nominal ECM, steady RC branches);
    h = argmin of the EMA of squared voltage residuals over near-steady steps."""

    H_GRID = np.linspace(0.70, 1.00, 31)

    def __init__(self, robot: RobotParams, config: dict):
        self.p = robot
        self.ecm = ECMParams.default(robot)
        self.res_ema = float(config.get('baseline_soh_ema', 0.02))
        self.settle_s = int(config.get('baseline_soh_settle_s', 30))
        self.di_max = float(config.get('baseline_soh_di_max', 0.05))   # [A] steady-step test
        # Initial estimate (default the rated SOH 1.0); a historical SOH from external battery-
        # health information can be given (methods/soh_budget.py). Held while the gate is closed.
        self.prior = float(config.get('soh_prior', 1.0))
        self.gate = bool(config.get('soh_gate', True))
        self.gate_tol = float(config.get('soh_gate_tol', 0.05))
        self.gate_n = int(config.get('soh_gate_n', 30))
        self.r0_tol = float(config.get('soh_r0_tol', 0.25))
        self.ocv_tol = float(config.get('soh_ocv_tol_v', 0.02))
        self._i1 = int(np.argmin(np.abs(self.H_GRID - 1.0)))
        self._i09 = int(np.argmin(np.abs(self.H_GRID - 0.9)))
        self.reset()

    def reset(self):
        self.soc0, self._i_prev, self._t, self._n = None, None, 0, 0
        self._score = np.zeros(len(self.H_GRID))
        self.soh = self.prior
        self.soc_bms = None
        self.released = not self.gate
        self._gate_ok = 0
        self.err_bound = 0.3            # SOH error bound (no information yet: the grid span)

    def update(self, obs):
        soc_bms, v_term, i = float(obs[2]), float(obs[5]), float(obs[7])
        self.soc_bms = soc_bms
        if self.soc0 is None:
            self.soc0 = soc_bms
        self._t += 1
        steady = self._i_prev is not None and abs(i - self._i_prev) < self.di_max
        self._i_prev = i
        if self._t < self.settle_s or not steady or i <= 0.05:
            return
        used = self.soc0 - soc_bms                       # charge used / rated capacity
        soc_h = np.clip(self.soc0 - used / self.H_GRID, 0.0, 1.0)
        pred = np.empty(len(self.H_GRID))
        for k, (h, s) in enumerate(zip(self.H_GRID, soc_h)):
            r0, r1, _, r2, _ = self.ecm.aged(s, h)
            pred[k] = _voc(s, h, self.p.V_nom) - i * (r0 + r1 + r2)
        err2 = (pred - v_term) ** 2
        self._score = err2 if self._n == 0 else (1 - self.res_ema) * self._score + self.res_ema * err2
        # Bias-induced SOH error bound at this operating point (see module docstring).
        r0_nom = self.ecm.aged(soc_h[self._i1], 1.0)[0]
        sens = abs(pred[self._i1] - pred[self._i09]) / (1.0 - self.H_GRID[self._i09])
        eb = min(0.3, (self.r0_tol * r0_nom * i + self.ocv_tol) / max(sens, 1e-6))
        self.err_bound = eb if self._n == 0 else (1 - self.res_ema) * self.err_bound + self.res_ema * eb
        self._n += 1
        if not self.released:
            self._gate_ok = self._gate_ok + 1 if eb <= self.gate_tol else 0
            self.released = self._gate_ok >= self.gate_n
        if self.released:
            self.soh = float(self.H_GRID[int(np.argmin(self._score))])

    def soh_upper(self) -> float:
        """Optimistic SOH (estimate + bias bound; the prior while the gate is closed)."""
        if not self.released:
            return self.soh
        return float(min(1.0, self.soh + self.err_bound))

    def corrected(self, obs) -> np.ndarray:
        """Observation with SOC replaced by SOC_true(SOH_hat) and SOH by SOH_hat."""
        o = np.array(obs, dtype=np.float32, copy=True)
        if self.soc0 is not None:
            o[2] = np.clip(self.soc0 - (self.soc0 - float(obs[2])) / self.soh, 0.0, 1.0)
        o[3] = self.soh
        return o
