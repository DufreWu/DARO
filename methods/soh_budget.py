"""Historical SOH prior and uncertainty-aware energy budgeting (switchable; defaults = original).

Motivation: with a physically consistent (rested) OCV the SOH is not identifiable within a
short mission (battery model validation report, removed; last in commit 7cfc64d0 as
ros2_isaacsim/cosim/BATTERY_MODEL_VALIDATION_REPORT.md); the on-line
estimator then keeps its prior, which was the rated SOH 1.0. Two configurable changes, the
rest of DARO (prices, RLS, planner, estimator algorithm) unchanged:

1. Historical SOH prior (config soh_prior, soh_prior_unc): external battery-health
   information (e.g. from previous missions / maintenance tests) initialises the estimate
   (SohEstimator starts from soh_prior instead of 1.0 and keeps it while its gate is closed)
   together with an uncertainty interval [soh_prior - soh_prior_unc, soh_prior + soh_prior_unc].
   The on-line estimator stays active as an optional refinement of the POINT estimate; its
   gate opening does NOT shrink the interval (the estimator's err_bound is not a guaranteed
   bound).

2. Uncertainty-aware energy budget (config soh_budget='robust'): every usable-energy figure
   of the planner (reserve and cutoff budgets) becomes

       E_budget(floor) = min_{h in H} E_avail(h, SOC(h)),
       SOC(h) = SOC0 - delta0 - (SOC0 - SOC_bms) / h,

   H = the prior interval on the estimator's SOH grid, extended by the current point
   estimate if the on-line estimator moved outside it (never shrunk). SOC(h) re-derives the
   SOC from the BMS coulomb count for each candidate h (the BMS counts against the rated
   capacity), so the SOC estimate's dependence on SOH is included; delta0 = soh_budget_soc0_unc
   is an optional initial-SOC uncertainty (worst case: the true initial SOC is lower).
   E_avail(h, s) = Q_n h * integral_floor^s OCV(x, h) dx (nominal OCV of the controller).

Defaults (soh_prior=1.0, soh_prior_unc=0, soh_budget='point') reproduce the original method.
No ground-truth input: soh_prior is supplied by the scenario as external information.
"""

from __future__ import annotations

import numpy as np

from envs.robot_env import _voc


def config_prior(config: dict) -> tuple[float, float]:
    """(prior SOH, half-width of its uncertainty interval) from the controller config."""
    return float(config.get('soh_prior', 1.0)), float(config.get('soh_prior_unc', 0.0))


def admissible_soh(est, prior: float, unc: float) -> np.ndarray:
    """Candidate SOH values of the robust budget (estimator grid points in the interval)."""
    grid = est.H_GRID
    lo, hi = max(grid[0], prior - unc), min(grid[-1], prior + unc)
    h = grid[(grid >= lo - 1e-9) & (grid <= hi + 1e-9)]
    if h.size == 0:
        h = np.array([float(np.clip(prior, grid[0], grid[-1]))])
    if est.released and not (lo - 1e-9 <= est.soh <= hi + 1e-9):
        h = np.append(h, est.soh)          # on-line estimate outside the interval: add it
    return h


def usable_energy_at(q_n: float, soc0: float, soc_bms: float, h: float, floor: float,
                     delta0: float = 0.0) -> float:
    """Cell energy above floor [J] if the SOH were h (SOC re-derived from the BMS count)."""
    soc = float(np.clip(soc0 - delta0 - (soc0 - soc_bms) / h, 0.0, 1.0))
    if soc <= floor:
        return 0.0
    s = np.linspace(floor, soc, 25)
    ocv = np.array([_voc(x, h) for x in s])
    return float(q_n * h * np.trapezoid(ocv, s))


def robust_usable_energy(policy, floor: float) -> float | None:
    """min over admissible SOH of the usable energy; None before the first observation."""
    est = policy.soh_est
    if est.soc0 is None or est.soc_bms is None:
        return None
    hs = admissible_soh(est, policy.soh_prior, policy.soh_prior_unc)
    return min(usable_energy_at(policy.p.Q_n, est.soc0, est.soc_bms, float(h), floor, policy.soc0_unc)
               for h in hs)
