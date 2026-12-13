"""Lag-RLS (proposed): battery-state-aware Lagrangian co-control of speed and CPU frequency.

Short-term state: the SOC budget is priced by a Lagrange multiplier (cost-based selection
with a terminal reserve penalty). Long-term state: SOH (capacity, R0, OCV shape) is unknown
under BMS observations and estimated on-line (soh_estimator.SohEstimator). Power models are
identified on-line by RLS. Ablation switches: lag_soh, lag_rls, lag_probe, lag_eta, lag_cd,
lag_lambda, lag_select.

Workload source (config lag_workload):
  'events'            c_hat from the event count (environment complexity only).
  'util' (default)    c_hat = c_env * kappa_hat: the event count gives the environment part
                      (leading indicator), the measured CPU utilization gives the compute cost
                      per event kappa (application load). kappa_obs = c_cpu / c_env with c_cpu
                      from inverting u = q_s N(v, c_cpu) / (C f) (QoS met), or the observed
                      throughput (QoS not met: u is then not monotone in c).

Compute-power model of the controller (config lag_pmodel):
  'table' (default)   robot_env.non_motor_power (measured table at the QoS frequency).
  'util'              P = P0 + K_U W + k_dyn (f/2)^3 with the busy load W = u f [GHz]
                      predicted at any (v, f) as W = q_s(v, f, c) N(v, c) / C, c = c_env kappa_hat
                      (robot_env.fit_compute_power; kappa_hat shared with the QoS model).
"""

from __future__ import annotations

import copy

import numpy as np

from envs.robot_env import (RobotParams, motor_power, non_motor_power, throughput_freq_required,
                            throughput_max_speed, _voc, quantize_freq,
                            motor_thermal_factor, compute_throughput, CPU_FREQ_GHZ,
                            THR_C_REF, _thr_raw, _thr_load, EVENT_CAP_PER_GHZ,
                            events_complexity, throughput_complexity, events_per_batch,
                            util_compute_power)

from .baselines import QoSAwareEPD, BatteryAwareEPD
from .soh_estimator import SohEstimator
from . import soh_budget

# QoS-cost tables shared by all instances (one per disturbance / estimate error / q_ref).
_QC_TABLES: dict = {}
_QC_NX = 5000          # grid points in x = v c (interpolation error of the QoS cost < 1e-5)


def _qc_table(jit: float, c_unc: float, q_ref: float, v_max: float, u_q, e_q):
    """(w, x grid, mean violation G(x, f), violation threshold T_f) for the QoS cost.

    The throughput depends on (v, c) only through the load s = v c / c_ref, so with the
    per-step factor w = u (1 + c_unc e) the QoS cost at (v, f, c) depends only on
    x = v c and f: the mean violation is tabulated on x and interpolated, and the
    violation probability is counted exactly: q < q_ref  <=>  x w > T_f.
    """
    key = (float(jit), float(c_unc), float(q_ref), float(v_max))
    if key not in _QC_TABLES:
        w = np.sort(((1.0 + jit * u_q)[:, None] * (1.0 + c_unc * e_q)[None, :]).ravel())
        xg = np.linspace(0.0, v_max * 10.0 * w[-1] * 1.01, _QC_NX)   # c is clipped to <= 10
        thr = compute_throughput(xg[:, None, None] * w[None, None, :],
                                 CPU_FREQ_GHZ[None, :, None], 1.0)
        g = np.clip(1.0 - thr / q_ref, 0.0, 1.0).mean(axis=2)
        t = np.array([0.0 if _thr_raw(0.0, f) < q_ref else float(_thr_load(f, q_ref)) * THR_C_REF
                      for f in CPU_FREQ_GHZ])
        _QC_TABLES[key] = (w, xg, g, t)
    return _QC_TABLES[key]


class LagRLSEPD(BatteryAwareEPD):
    """Lag-RLS: battery-state-aware Lagrangian co-control of speed and CPU frequency.

    Short-term battery state: the charge budget above the SOC reserve (SOC).
    Long-term battery state: SOH (capacity, R0, OCV shape), estimated on-line from BMS
    observations (SohEstimator) and used for the true SOC and the usable energy.

    Per step (1 s): v = argmin_v [(1 + lam) w_E/L P(v, f_q(v, c), c) + w_T/T_ref] / v at the
    current workload estimate c, f = f_q(v, c) (minimum QoS frequency). Every replan_s
    steps lam (energy price, LAMS grid) minimises the predicted remaining cost
        w_T (d / v) / T_ref + w_E eta e d / L + w_reserve * min(1, reserve shortfall)
    over the lams whose predicted energy eta (1 + last_safety) e(v*(lam)) d stays above the
    SOC cutoff (else BA-EPD's QoS-relaxing budget mode); the predicted end SOC uses the
    usable energy from (SOC, SOH), so the long-term state enters the price. lam is the
    co-state of the energy constraint with the terminal reserve penalty (Pontryagin /
    ECMS structure). lag_select='tier' (ablation): smallest lam fitting above the
    reserve, else above the cutoff.

    On-line models: recursive least squares on V * I = th0 (b0 + b1 v) + th1 b3 v^3 +
    th2 P_nonmotor,nom (payload / terrain / compute mismatch), with a short speed-probing
    phase (x1.0, x0.75, x1.15 for probe_s each) so the v^3 term is identifiable; loss
    factor eta = (cell energy implied by the SOC drop) / integrated V * I; workload level
    by segment mean with change detection (increases followed at once).

    QoS-aware DVFS (lag_qos='expected', default): instead of the fixed chance-constraint
    allowance, (v, f) are chosen jointly over the speed grid x DVFS levels by the per-metre
    cost incl. the expected QoS penalty of the reward, w_Q / T_ref E[1(viol) + viol] / v,
    under the known per-step complexity disturbance c_hat U(1 - j, 1 + j) and the workload-
    estimate error U(1 - lag_c_unc, 1 + lag_c_unc), subject to the
    violation probability <= qos_viol_target. A DVFS level that violates QoS now and then is
    used only where the energy it saves outweighs the expected penalty.
    lag_qos='allowance' (ablation): f = minimum level meeting QoS at c (1 + allowance).

    Ablation switches (config): lag_soh 'estimate' | 'obs' (use the observation as is:
    true SOH with battery_obs='true', SOH = 1 with 'bms'), lag_rls, lag_probe, lag_eta,
    lag_cd, lag_lambda (False: BA-EPD fast / optimal / budget modes on the same models;
    note this replaces the whole decision rule -- expected-QoS DVFS, loss factor in the
    budget and, for DARO, the degradation prices -- so it is an architecture replacement,
    not a single-component ablation), lag_select 'cost' | 'tier'.
    T-ASE P0 additions: lag_lambda_fixed = x (energy price held at x, i.e. no price
    optimisation; the planner still checks feasibility and falls back to budget mode),
    lag_soh 'truth' (privileged reference: the TRUE SOH, read from the simulator, replaces
    the estimate; SOC is still corrected from the BMS count). self.diag counts planner
    calls, budget-mode (QoS-relaxing) plans / steps and price changes per mission.
    """

    name = 'Lag-RLS'
    LAMS = (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0, 1e3)

    def __init__(self, robot: RobotParams, config: dict, n_grid: int = 161):
        self.soh_mode = str(config.get('lag_soh', 'estimate'))
        self.use_rls = bool(config.get('lag_rls', True))
        self.use_probe = bool(config.get('lag_probe', True)) and self.use_rls
        self.use_eta = bool(config.get('lag_eta', True))
        self.use_cd = bool(config.get('lag_cd', True))
        self.use_lambda = bool(config.get('lag_lambda', True))
        # lam selection: 'tier' = smallest lam fitting above the reserve, else above the
        # cutoff; 'cost' = minimum predicted remaining cost incl. the reserve penalty.
        self.select = str(config.get('lag_select', 'cost'))
        self.fallback = str(config.get('lag_fallback', 'eta'))
        # T-ASE P0-G5: budget mode only if infeasible also at the optimistic SOH (estimate +
        # its bias bound) for budget_guard_n consecutive plans; else the min-energy price.
        self.budget_guard = bool(config.get('lag_budget_guard', True))
        self.budget_guard_n = int(config.get('lag_budget_guard_n', 3))
        lf = config.get('lag_lambda_fixed', None)
        self.lam_fixed = None if lf is None else float(lf)
        self.qos_mode = str(config.get('lag_qos', 'expected'))
        self.jit_raw = float(config.get('test_complexity_jitter', 0.0))   # known disturbance
        self.rho = float(config.get('qos_viol_target', 0.0))
        self.c_unc = float(config.get('lag_c_unc', 0.03))    # relative error of the workload estimate
        # Extra sensor (variant): 'split' = motor and compute power measured separately
        # (two decoupled RLS fits instead of one on V * I). Read from the last step of the
        # env attached with attach_sensors() (as the event count), with relative noise.
        self.power_sensing = str(config.get('lag_power', 'total'))
        self.power_noise = float(config.get('meas_current_noise_frac', 0.01))
        self._qc_key, self._qc = None, None
        self._p_nom = copy.copy(robot)       # nominal plant (for the motor thermal factor)
        self._nom = {k: getattr(robot, k) for k in
                     ('motor_base_w', 'motor_linear_w_per_mps', 'motor_cubic_w_per_mps3')}
        self.p0 = float(config.get('baseline_rls_p0', 0.1))
        self.forget = float(config.get('baseline_rls_forget', 0.9995))
        self.th_clip = (0.3, 3.0)
        # T-ASE P0-G5 (RLS wind-up): with forgetting and near-collinear regressors at steady
        # speed, P grows without bound in the unexcited direction and theta drifts along it
        # into th_clip. trace(P) is capped at the prior's (never less certain than at start),
        # and a clipped coordinate is decoupled in P. lag_rls_antiwindup=False: legacy.
        self.rls_aw = bool(config.get('lag_rls_antiwindup', True))
        self.rls_trace_max = float(config.get('lag_rls_trace_max', 3.0 * self.p0))
        self.cd_rel = float(config.get('baseline_cd_rel', 0.25))
        self.cd_n = int(config.get('baseline_cd_n', 3))
        self.probe_s = int(config.get('baseline_probe_s', 30))
        self.probe = (1.0, 0.75, 1.15)
        self.workload = str(config.get('lag_workload', 'util'))
        if self.workload not in ('events', 'util'):
            raise ValueError(f"lag_workload must be 'events' or 'util', got {self.workload!r}")
        self.util_noise = float(config.get('util_noise', 0.02))
        self.kappa_rel = float(config.get('lag_kappa_rel', 0.10))   # change threshold of kappa
        self.pmodel = str(config.get('lag_pmodel', 'table'))
        if self.pmodel not in ('table', 'util'):
            raise ValueError(f"lag_pmodel must be 'table' or 'util', got {self.pmodel!r}")
        self.soh_est = SohEstimator(robot, config)
        # Historical SOH prior / uncertainty-aware energy budget (methods/soh_budget.py);
        # defaults keep the original point budget at the estimate.
        self.soh_prior, self.soh_prior_unc = soh_budget.config_prior(config)
        self.soh_budget = str(config.get('soh_budget', 'point'))
        if self.soh_budget not in ('point', 'robust'):
            raise ValueError(f"soh_budget must be 'point' or 'robust', got {self.soh_budget!r}")
        self.soc0_unc = float(config.get('soh_budget_soc0_unc', 0.0))
        super().__init__(copy.copy(robot), config, n_grid)   # own params: RLS updates them

    def reset(self):
        super().reset()
        if hasattr(self, 'soh_est'):        # parent __init__ calls reset() first
            self.soh_est.reset()
            self.th, self.P = np.ones(3), np.eye(3) * self.p0
            self._v_prev = None
            self._apply()
            self._lam, self._L = 0.0, float(self.p.mission_distance_m)
            self._level, self._seg, self._pend = None, [], []
            self._c_sum, self._c_n = 0.0, 0
            self._kappa, self._k_seg, self._k_pend = 1.0, [], []
            self._soc0, self._e_load, self._eta = None, 0.0, 1.0
            self._infeas_n, self._guard_hit = 0, False
            self.diag = dict(plans=0, budget_plans=0, budget_steps=0, lam_changes=0,
                             relin_fix=0, relin_budget=0, guard_plans=0)

    # --- extra sensors (variants) ---------------------------------------------
    @property
    def needs_sensors(self) -> bool:
        return (self.power_sensing == 'split' or self.soh_mode == 'truth' or self.workload == 'util'
                or super().needs_sensors)

    def _lams(self):
        """Candidate energy prices: the grid, or the fixed price (ablation)."""
        return self.LAMS if self.lam_fixed is None else (self.lam_fixed,)

    # --- on-line power model (RLS) ---------------------------------------
    def _apply(self):
        n, p = self._nom, self.p
        p.motor_base_w = self.th[0] * n['motor_base_w']
        p.motor_linear_w_per_mps = self.th[0] * n['motor_linear_w_per_mps']
        p.motor_cubic_w_per_mps3 = self.th[1] * n['motor_cubic_w_per_mps3']
        p.compute_scale = self.th[2]
        self._p_motor = motor_power(self.v_grid, 0.0, p)

    def _rls_step(self, phi, y):
        Pphi = self.P @ phi
        k = Pphi / (self.forget + phi @ Pphi)
        th = self.th + k * (y - phi @ self.th)
        self.th = np.clip(th, *self.th_clip)
        self.P = (self.P - np.outer(k, Pphi)) / self.forget
        if self.rls_aw:
            for j in np.flatnonzero(th != self.th):     # clipped: drop its cross-covariance
                d = self.P[j, j]
                self.P[j, :] = 0.0
                self.P[:, j] = 0.0
                self.P[j, j] = d
            tr = float(np.trace(self.P))
            if tr > self.rls_trace_max:
                self.P *= self.rls_trace_max / tr

    def _update_rls(self, obs):
        if not self.use_rls:
            return
        v, f = float(obs[0]), float(obs[1])
        steady = self._v_prev is not None and abs(v - self._v_prev) < 0.02
        self._v_prev = v
        split = self.power_sensing == 'split' and self._sensor_env is not None
        if split and v > 0.1:              # compute power: own scalar fit, any speed
            pc = self._sensor('compute_power_w', self.power_noise)
            if pc is not None and pc > 0:
                c = 1.0 if self.c_hat is None else float(self.c_hat)
                p1 = copy.copy(self.p)
                p1.compute_scale = 1.0
                self._rls_step(np.array([0.0, 0.0, float(self._p_nm(v, f, c, p1))]), pc)
        if v < 0.3 or not steady:          # the acceleration term is not modelled
            if split:
                self._apply()
            return
        n = self._nom
        c = 1.0 if self.c_hat is None else float(self.c_hat)
        p1 = copy.copy(self.p)
        p1.compute_scale = 1.0
        # Steady-state motor temperature loss at v (nominal plant); th then scales the
        # cold-fit coefficients and _apply() re-applies the factor via motor_power.
        k_th = float(motor_thermal_factor(v, self._p_nom))
        phi = np.array([k_th * (n['motor_base_w'] + n['motor_linear_w_per_mps'] * v),
                        k_th * n['motor_cubic_w_per_mps3'] * v ** 3,
                        float(self._p_nm(v, f, c, p1))])
        if split:                          # motor power: 2-parameter fit (P stays block-diagonal)
            y = self._sensor('motor_power_w', self.power_noise)
            if y is not None and y > 0:
                phi[2] = 0.0
                self._rls_step(phi, y)
            self._apply()
            return
        y = float(obs[5]) * float(obs[7])   # terminal voltage x current = load power
        if y <= 0:
            return
        self._rls_step(phi, y)
        self._apply()

    # --- cell-loss factor ---------------------------------------------------
    def _cell_energy(self, lo: float, hi: float) -> float:
        s = np.linspace(lo, hi, 25)
        ocv = np.array([_voc(x, self._soh) for x in s])
        return float(self.p.Q_n * self._soh * np.trapezoid(ocv, s))

    def _update_eta(self, obs):
        if not self.use_eta:
            return
        soc = float(obs[2])
        if self._soc0 is None:
            self._soc0 = soc
            return
        self._e_load += max(0.0, float(obs[5]) * float(obs[7])) * self.p.dt
        if self._e_load > 2e3 and self._soc0 - soc > 1e-3:
            self._eta = float(np.clip(self._cell_energy(soc, self._soc0) / self._e_load, 0.9, 1.3))

    # --- workload level -------------------------------------------------------
    def _update_complexity(self, v, f, thr):
        if not self.use_cd:
            QoSAwareEPD._update_complexity(self, v, f, thr)
        else:
            c = self._measure_complexity(v, f, thr)
            if c is None:
                return
            if self.workload == 'util':
                self._update_kappa(v, f, thr, c)
            if self._level is None:
                self._seg = [c]
            elif c > (1.0 + self.cd_rel) * self._level:      # increase: follow at once (QoS)
                self._seg, self._pend = [c], []
            elif c < (1.0 - self.cd_rel) * self._level:      # decrease: confirm first
                self._pend.append(c)
                if len(self._pend) >= self.cd_n:
                    self._seg, self._pend = list(self._pend), []
            else:
                self._pend = []
                self._seg.append(c)
                self._seg = self._seg[-120:]
            self._level = float(np.mean(self._seg))
            self.c_hat = self._level * (self._kappa if self.workload == 'util' else 1.0)
        if self.c_hat is not None:
            self._c_sum += self.c_hat
            self._c_n += 1

    # --- compute power model -------------------------------------------------------
    def _p_nm(self, v, f, c, p):
        """Non-motor power [W]: the table model, or the utilization model
        P0 + K_U W + k_dyn (f/2)^3 with W = min(q_ref, q(v, f, c)) N(v, c) / C <= f."""
        if self.pmodel != 'util':
            return non_motor_power(v, f, c, p)
        return util_compute_power(v, f, c, p)

    # --- application load from the CPU utilization -------------------------------
    def _c_cpu_measured(self, v, f, thr):
        """Compute workload c_cpu = c * kappa implied by the measured utilization (QoS met)
        or by the observed throughput (QoS not met). None if not identifiable."""
        if v <= 0.1 or f <= 0.0:
            return None
        q_ref = float(max(self.p.qos_ref))
        if thr < q_ref * (1.0 - 0.02):
            return throughput_complexity(v, f, thr)
        u = self._sensor('cpu_util', self.util_noise)
        if u is None or u <= 0.0:
            return None
        return events_complexity(v, u * EVENT_CAP_PER_GHZ * f / q_ref)   # N = u C f / q_ref

    def _update_kappa(self, v, f, thr, c_env):
        """Change-detected compute cost per event, kappa = c_cpu / c_env (same per-step c, so
        the complexity jitter cancels). Increases are followed at once (QoS), decreases after
        cd_n confirmations, otherwise averaged within the segment."""
        c_cpu = self._c_cpu_measured(v, f, thr)
        if c_cpu is None or c_env <= 0.0:
            return
        k = float(np.clip(c_cpu / c_env, 0.2, 5.0))
        if not self._k_seg:
            self._k_seg = [k]
        elif k > (1.0 + self.kappa_rel) * self._kappa:
            self._k_seg, self._k_pend = [k], []
        elif k < (1.0 - self.kappa_rel) * self._kappa:
            self._k_pend.append(k)
            if len(self._k_pend) >= self.cd_n:
                self._k_seg, self._k_pend = list(self._k_pend), []
        else:
            self._k_pend = []
            self._k_seg = (self._k_seg + [k])[-120:]
        self._kappa = float(np.mean(self._k_seg))

    # --- Lagrangian schedule ----------------------------------------------------
    U_Q = np.linspace(-1.0, 1.0, 41)          # quadrature of the uniform complexity disturbance
    E_Q = np.linspace(-1.0, 1.0, 7)           # quadrature of the workload-estimate error

    def _coefs(self, lam: float):
        """Per-metre price of energy [1/J] and per-second price of time of the schedule."""
        p = self.p
        L = max(self._L, 1.0)
        return (1.0 + lam) * p.w_energy / L, p.w_time / (L / p.v_ref_mps)

    def _qos_cost(self, c: float, q_ref: float):
        """Expected QoS penalty per second E[1(viol) + viol] and violation probability,
        per (speed, DVFS level), at workload c with the known disturbance and the
        estimate error c_unc (both uniform; tabulated by _qc_table, cached per c)."""
        key = (round(float(c), 4), float(q_ref))
        if key != self._qc_key:
            w, xg, g, t = _qc_table(self.jit_raw, self.c_unc, q_ref, self.v_grid[-1],
                                    self.U_Q, self.E_Q)
            x = self.v_grid * float(c)
            i = np.clip(np.searchsorted(xg, x) - 1, 0, len(xg) - 2)
            a = ((x - xg[i]) / (xg[i + 1] - xg[i]))[:, None]
            pv = (w.size - np.searchsorted(w, t[None, :] / x[:, None], side='right')) / w.size
            self._qc = (g[i] * (1.0 - a) + g[i + 1] * a + pv, pv)
            self._qc_key = key
        return self._qc

    def _schedule(self, c: float, q_ref: float, lam: float):
        """(v, f, energy per metre) of the Lagrangian rule at workload c."""
        p = self.p
        coef_e, coef_t = self._coefs(lam)
        if self.qos_mode == 'expected':
            qc, pv = self._qos_cost(c, q_ref)
            lv = CPU_FREQ_GHZ <= p.f_max + 1e-9
            e2 = (self._p_motor[:, None]
                  + self._p_nm(self.v_grid[:, None], CPU_FREQ_GHZ[None, :], c, p)) / self.v_grid[:, None]
            L = max(self._L, 1.0)
            coef_q = p.w_qos / (L / p.v_ref_mps)
            cost2 = coef_e * e2 + (coef_t + coef_q * qc) / self.v_grid[:, None]
            ok2 = (pv <= self.rho + 1e-9) & lv[None, :]
            if ok2.any():
                i, l = np.unravel_index(int(np.argmin(np.where(ok2, cost2, np.inf))), cost2.shape)
                return float(self.v_grid[i]), float(CPU_FREQ_GHZ[l]), float(e2[i, l])
        f_req = throughput_freq_required(self.v_grid, q_ref * self.margin, c * (1.0 + self.jitter))
        ok = f_req <= p.f_max + 1e-9
        f = quantize_freq(f_req)
        e = (self._p_motor + self._p_nm(self.v_grid, f, c, p)) / self.v_grid
        cost = coef_e * e + coef_t / self.v_grid
        if not ok.any():
            k = int(np.argmin(cost))
            return float(self.v_grid[k]), float(p.f_max), float(e[k])
        k = int(np.argmin(np.where(ok, cost, np.inf)))
        return float(self.v_grid[k]), float(f[k]), float(e[k])

    def _plan_lag(self, q_ref, c_safe):
        c_fc = self._c_sum / self._c_n if self._c_n else (self.c_hat or 1.0)
        d = self._d_rem
        if self.select == 'cost':
            return self._plan_cost(q_ref, c_safe, c_fc, d)
        for floor, safety in ((self.soc_reserve, self.safety), (self.soc_floor, self.last_safety)):
            e_av = self._usable_energy_j(floor)
            for lam in self._lams():
                if self._eta * (1.0 + safety) * self._schedule(c_fc, q_ref, lam)[2] * d <= e_av:
                    return 'lag', lam
        return self._fallback(q_ref, c_safe)

    def _usable_energy_j(self, floor: float) -> float:
        """Usable cell energy above floor: at the point estimate (original), or the minimum
        over the admissible SOH interval (soh_budget='robust', methods/soh_budget.py)."""
        if self.soh_budget == 'robust':
            e = soh_budget.robust_usable_energy(self, floor)
            if e is not None:
                return e
        return super()._usable_energy_j(floor)

    def _usable_energy_at(self, h: float, floor: float) -> float:
        """Cell energy above floor if the SOH were h (SOC re-derived from the BMS count)."""
        e = self.soh_est
        if e.soc0 is None or e.soc_bms is None:
            return self._usable_energy_j(floor)
        soc = float(np.clip(e.soc0 - (e.soc0 - e.soc_bms) / h, 0.0, 1.0))
        if soc <= floor:
            return 0.0
        s = np.linspace(floor, soc, 25)
        ocv = np.array([_voc(x, h) for x in s])
        return float(self.p.Q_n * h * np.trapezoid(ocv, s))

    def _fallback(self, q_ref, c_safe):
        """No price is predicted feasible. With the budget guard (default), budget mode is
        entered only if the min-energy price is infeasible also at the optimistic SOH and
        this persisted for budget_guard_n plans; otherwise the min-energy price is driven."""
        if not self.budget_guard or self.fallback == 'legacy':
            return self._budget_mode(q_ref, c_safe)
        self._guard_hit = True
        lam = self._lams()[-1]
        c_fc = self._c_sum / self._c_n if self._c_n else (self.c_hat or 1.0)
        need = self._eta * (1.0 + self.last_safety) * self._schedule(c_fc, q_ref, lam)[2] * self._d_rem
        h_hi = self.soh_est.soh_upper() if self.soh_mode == 'estimate' else self._soh
        if need <= self._usable_energy_at(h_hi, self.soc_floor):
            self._infeas_n = 0
        else:
            self._infeas_n += 1
            if self._infeas_n >= self.budget_guard_n or self._mode == 'budget':
                return self._budget_mode(q_ref, c_safe)
        self.diag['guard_plans'] += 1
        return 'lag', lam

    def _budget_mode(self, q_ref, c_safe):
        """No price is predicted feasible: budget mode (QoS relaxed; completion first).

        T-ASE P0-E fix: the legacy code delegated to BA-EPD's mode check, which ignores the
        loss factor eta, so it often returned 'optimal' and the controller drove lam = 1e3
        although its own (eta-scaled) prediction crossed the SOC cutoff, i.e. neither the
        constraint nor the stated budget-mode fallback held. The budget is now the same
        eta-scaled cell-energy budget as the planner's constraint; the QoS relaxation is
        counted in self.diag (budget_plans / budget_steps). config lag_fallback='legacy'
        restores the old behaviour for comparison.
        """
        self.diag['infeasible_plans'] = self.diag.get('infeasible_plans', 0) + 1
        if self.fallback == 'legacy':
            mode, action = BatteryAwareEPD._plan(self, q_ref, c_safe)
            return ('budget', action) if mode == 'budget' else ('lag', self._lams()[-1])
        p, d = self.p, self._d_rem
        k = self._eta * (1.0 + self.last_safety)
        budget = self._usable_energy_j(self.soc_floor) / max(k * d, 1e-9)
        best, best_key = None, None
        for f in self.F_GRID:
            e = (self._p_motor + self._p_nm(self.v_grid, f, c_safe, p)) / self.v_grid
            ratio = np.minimum(compute_throughput(self.v_grid, f, c_safe) / q_ref, 1.0)
            for i in np.flatnonzero(e <= budget):
                key = (ratio[i], -e[i])
                if best_key is None or key > best_key:
                    best_key, best = key, (float(self.v_grid[i]), float(f))
        if best is None:   # nothing fits: minimum energy, get as far as possible
            e = (self._p_motor + self._p_nm(self.v_grid, p.f_min, c_safe, p)) / self.v_grid
            best = (float(self.v_grid[int(np.argmin(e))]), float(p.f_min))
        return 'budget', best

    def _plan_cost(self, q_ref, c_safe, c_fc, d):
        """lam minimising the predicted remaining cost (time + energy + terminal reserve
        penalty) among the lams whose predicted energy stays above the SOC cutoff; the
        reserve is used only where the time saved outweighs its penalty."""
        p = self.p
        L = max(self._L, 1.0)
        T_ref = L / p.v_ref_mps
        e_res = self._usable_energy_j(self.soc_reserve)
        e_cut = self._usable_energy_j(self.soc_floor)
        # Energy per unit SOC just below the reserve (shortfall -> SOC).
        j_per_soc = p.Q_n * self._soh * _voc(self.soc_reserve, self._soh)
        best, best_cost = None, np.inf
        for lam in self._lams():
            v, _, e = self._schedule(c_fc, q_ref, lam)
            e_cell = self._eta * (1.0 + self.safety) * e * d
            if self._eta * (1.0 + self.last_safety) * e * d > e_cut:
                continue                                   # predicted failure
            short = max(0.0, e_cell - e_res) / j_per_soc / max(p.soc_reserve, 1e-6)
            cost = (p.w_time * (d / v) / T_ref + p.w_energy * self._eta * e * d / L
                    + p.w_reserve * min(1.0, short))
            if cost < best_cost:
                best, best_cost = lam, cost
        if best is not None:
            return 'lag', best
        return self._fallback(q_ref, c_safe)

    def optimise(self, q_ref: float, c: float):
        if not self.use_lambda:                       # ablation: BA-EPD modes on our models
            v, f = BatteryAwareEPD.optimise(self, q_ref, c)
        else:
            if self._k % self.replan_s == 0:
                prev = (self._mode, self._lam)
                self._guard_hit = False
                self._mode, x = self._plan_lag(q_ref, c)
                if not self._guard_hit:
                    self._infeas_n = 0
                self.diag['plans'] += 1
                if self._mode == 'budget':
                    self._action = x
                    self.diag['budget_plans'] += 1
                else:
                    self._lam = x
                self.diag['lam_changes'] += int(self.diag['plans'] > 1 and (self._mode, self._lam) != prev)
            self._k += 1
            if self._mode == 'budget':
                self.diag['budget_steps'] += 1
                return self._action
            v, f = self._schedule(self.c_hat or 1.0, q_ref, self._lam)[:2]
        ph = (self._k - 1) // self.probe_s
        if self.use_probe and ph < len(self.probe) and self.probe[ph] != 1.0 and self._mode != 'budget':
            p, c_safe = self.p, (self.c_hat or 1.0) * (1.0 + self.jitter)
            v = float(np.clip(v * self.probe[ph], p.v_min,
                              min(p.v_max, throughput_max_speed(p.f_max, q_ref * self.margin, c_safe))))
            f = quantize_freq(throughput_freq_required(v, q_ref * self.margin, c_safe))
        return v, f

    @property
    def soh_hat(self) -> float:
        return self.soh_est.soh

    def select_action(self, obs, deterministic=True):
        self._L = float(obs[-2])   # mission length (observation)
        if self.soh_mode == 'estimate':
            self.soh_est.update(obs)
            o = self.soh_est.corrected(obs)
        elif self.soh_mode == 'truth':      # privileged reference (simulator ground truth)
            if self._sensor_env is None:
                raise RuntimeError("lag_soh='truth' needs attach_sensors(env)")
            self.soh_est.update(obs)
            self.soh_est.soh = float(self._sensor_env.battery.soh)
            o = self.soh_est.corrected(obs)
        else:
            o = np.asarray(obs, dtype=np.float32)
        self._update_eta(o)
        self._update_rls(o)
        return BatteryAwareEPD.select_action(self, o, deterministic)
