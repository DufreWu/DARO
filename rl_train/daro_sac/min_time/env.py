"""MinTimeEnv: minimum-mission-time CMDP on top of envs.robot_env.RobotEnv.

State (normalised; obs='paper' = the first six, obs='ext' adds the last four)
    s_t = [SOC, SOH, V, I, v_t, d_remaining | f_CPU, min_i thr_i / QoS_i, L, m_E]
  f_CPU and the throughput ratio make the QoS constraint observable (the workload
  complexity is hidden; only the last throughput at the last (v, f) reveals it).
  m_E = E_avail(SOC -> SOC_min, SOH) / (d_remaining * e_ref) - 1 is the energy margin: the
  cell energy above SOC_min (OCV(SOC, SOH) integrated, actual capacity) over the energy of
  the rest of the mission at the minimum energy per metre e_ref. It is a fixed function of
  (SOC, SOH, d_remaining) that shortens the credit assignment of the terminal SOC constraint.

Action (policy output in [-1, 1]^2)
    a_t = [v_cmd, f_CPU]   v_cmd in [v_min, v_max] m/s, f_CPU on the 11 TX2 DVFS levels
  The plant has no GPU (the perception applications run on the TX2 CPU), so f_GPU is not
  an action here.

Reward (time): r_t = -(dt_t - delta_d_t / v_max) * reward_scale
  = -dt plus the potential Phi(s) = -d_remaining / v_max, so sum(r) = -(T - L / v_max):
  the return is maximal iff the mission time is minimal, but every step gets a dense signal.
  A mission that ends early (battery limit, SOC cut-off, timeout) gets
  -d_remaining / v_fail_mps * reward_scale, i.e. as if the rest took that long.

Costs (per step, true plant values; constraint k is E[cost_k] <= limit_k)
    qos : 1[min_i thr_i < QoS_i]                     (rate of QoS-violating steps)
    volt: 1[V_t < V_min]                             (rate of under-voltage steps)
    curr: 1[I_t > I_max]                             (rate of over-current steps)
    soc : 1[SOC_t < SOC_min], +1 at an unfinished end (SOC is non-increasing, so this is
          zero iff SOC_T >= SOC_min and the mission is completed)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

from . import REPO_ROOT  # noqa: F401  (sys.path)
from envs.robot_env import (RobotEnv, RobotParams, ECMParams, StressParams, N_FREQ_LEVELS,
                            CPU_FREQ_GHZ, tight_soc_init, _voc)

E_REF_J_PER_M = 5.23   # minimum energy per metre (RobotParams.w_energy calibration)
_SOC_GRID = np.linspace(0.0, 1.0, 201)
_SOH_GRID = np.linspace(0.7, 1.0, 31)
# cumulative cell energy from SOC 0 [J per unit Q_n], per SOH: Q_n * SOH * int_0^soc OCV
_ECUM = np.array([np.concatenate([[0.0], np.cumsum(0.5 * np.diff(_SOC_GRID) * (
    lambda o: o[1:] + o[:-1])(np.array([_voc(x, h) for x in _SOC_GRID])))]) * h for h in _SOH_GRID])


def usable_energy_j(soc: float, soh: float, soc_min: float, q_n_as: float) -> float:
    """Cell energy between soc and soc_min [J] at the given SOH (bilinear in the table)."""
    h = float(np.clip(soh, _SOH_GRID[0], _SOH_GRID[-1]))
    j = min(int((h - _SOH_GRID[0]) / (_SOH_GRID[1] - _SOH_GRID[0])), len(_SOH_GRID) - 2)
    w = (h - _SOH_GRID[j]) / (_SOH_GRID[1] - _SOH_GRID[0])
    e = lambda s: (1 - w) * np.interp(s, _SOC_GRID, _ECUM[j]) + w * np.interp(s, _SOC_GRID, _ECUM[j + 1])
    return float(q_n_as * (e(soc) - e(soc_min)))

COSTS = ('qos', 'volt', 'curr', 'soc')


@dataclass
class MinTimeConfig:
    # constraints
    v_min_volt: float = 12.7      # V_min [V] (3.175 V/cell); BMS cut-off is 12.0 V, see README
    i_max_amp: float = 2.0        # I_max [A] (~27 W); the pack is rated far higher, see README
    soc_min: float = 0.05         # SOC_min (= the 5 % reserve of the paper)
    # limits on the cost rates (dual ascent targets)
    limit_qos: float = 0.01       # share of steps below QoS
    limit_volt: float = 0.002     # share of steps below V_min
    limit_curr: float = 0.002     # share of steps above I_max
    limit_soc: float = 0.02       # share of missions ending below SOC_min or unfinished
    # reward
    reward_scale: float = 1.0
    v_fail_mps: float = 1.0       # failure penalty: the rest of the mission at this speed
    # state
    obs: str = 'ext'              # 'paper' (6 features) or 'ext' (10 features)
    battery_obs: str = 'true'     # 'true' SOH in the state, 'bms' (SOH = 1, BMS SOC)
    # plant
    v_min_mps: float = 1.0
    complexity_jitter: float = 0.1
    max_steps_margin: float = 1.2  # max_steps = margin * L / 1 m/s
    # curriculum
    soh_range: tuple = (0.80, 1.00)
    distances_m: tuple = (1000.0, 2000.0, 5000.0)
    distance_probs: tuple = (0.4, 0.35, 0.25)
    complexities: tuple = (1.0, 2.0, 3.0)
    p_tight: float = 0.5          # SOC0 = tight_soc_init(k), k ~ U(tight_k)
    tight_k: tuple = (0.95, 1.5)
    soc_range: tuple = (0.3, 1.0)  # otherwise SOC0 ~ U
    p_switch: float = 0.3         # complexity switching (random period)
    switch_periods_s: tuple = (30.0, 120.0)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'MinTimeConfig':
        fields = cls.__dataclass_fields__
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in fields})


class MinTimeEnv:
    """Gym-like env: reset(seed, options) -> (obs, info); step(a) -> (obs, r, cost, done, info)."""

    def __init__(self, cfg: Optional[MinTimeConfig] = None, mode: str = 'train'):
        self.cfg = cfg or MinTimeConfig()
        robot = RobotParams()
        robot.v_min = self.cfg.v_min_mps
        robot.battery_obs = self.cfg.battery_obs
        self.env = RobotEnv(robot=robot, ecm=ECMParams.default(robot), stress=StressParams(),
                            mode=mode, complexity_jitter=self.cfg.complexity_jitter)
        self.robot = robot
        self.obs_dim = 6 if self.cfg.obs == 'paper' else 10
        self.act_dim = 2
        self.n_costs = len(COSTS)
        self.rng = np.random.default_rng()

    # ---------------------------------------------------------------- episode options
    def sample_options(self, rng: np.random.Generator) -> dict:
        """Training curriculum: SOH, complexity (fixed or switching), distance, SOC0."""
        c = self.cfg
        soh = float(rng.uniform(*c.soh_range))
        cplx = float(rng.choice(c.complexities))
        L = float(rng.choice(c.distances_m, p=np.asarray(c.distance_probs) / sum(c.distance_probs)))
        if rng.random() < c.p_tight:
            soc0 = tight_soc_init({}, soh, cplx, L, float(rng.uniform(*c.tight_k)), soc_reserve=c.soc_min)
        else:
            soc0 = float(rng.uniform(*c.soc_range))
        opt = dict(soh_init=soh, soc_init=soc0, complexity=cplx, mission_distance_m=L,
                   complexity_switch_period_s=0.0)
        if rng.random() < c.p_switch:
            opt.update(complexity_switch_period_s=float(rng.choice(c.switch_periods_s)),
                       complexity_levels=list(c.complexities))
        return opt

    # ---------------------------------------------------------------- core API
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options is None:
            options = self.sample_options(self.rng)
        L = float(options.get('mission_distance_m', self.robot.mission_distance_m))
        self.robot.max_steps = int(math.ceil(self.cfg.max_steps_margin * L / 1.0))
        raw, info = self.env.reset(seed=None if seed is None else int(seed), options=options)
        self._raw = raw
        self.t_s = 0.0
        self.cost_sum = np.zeros(self.n_costs)
        self.steps = 0
        return self._obs(raw), dict(info, options=options)

    def _obs(self, raw: np.ndarray) -> np.ndarray:
        n = self.env.n_apps
        soc, soh, volt, cur, v, d_rem = raw[2], raw[3], raw[5], raw[7], raw[0], raw[6]
        x = [(soc - 0.5) / 0.5, (soh - 0.9) / 0.1, (volt - 14.0) / 1.0, (cur - 1.5) / 1.0,
             v / self.robot.v_max, d_rem / 1000.0]
        if self.cfg.obs == 'ext':
            thr = raw[8:8 + n]
            ref = np.asarray(self.robot.qos_ref)
            ratio = float(np.min(thr / ref))
            e_av = usable_energy_j(soc, soh, self.cfg.soc_min, self.robot.Q_n)
            m_e = e_av / max(d_rem * E_REF_J_PER_M, 1.0) - 1.0
            x += [raw[1] / 2.0, float(np.clip((ratio - 1.0) / 0.2, -5.0, 5.0)), raw[8 + 2 * n] / 1000.0,
                  float(np.clip(m_e, -1.0, 3.0))]
        return np.asarray(x, dtype=np.float32)

    def action_to_env(self, a: np.ndarray) -> np.ndarray:
        """[-1, 1]^2 -> [v (m/s), DVFS level index]."""
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        v = self.robot.v_min + 0.5 * (a[0] + 1.0) * (self.robot.v_max - self.robot.v_min)
        lvl = 0.5 * (a[1] + 1.0) * (N_FREQ_LEVELS - 1)
        return np.array([v, lvl])

    @property
    def raw_obs(self) -> np.ndarray:
        """Observation of the wrapped RobotEnv (input of the rule-based / Lagrangian controllers)."""
        return self._raw

    def step(self, a: np.ndarray):
        return self.step_env(self.action_to_env(a))

    def step_env(self, action_env):
        """Step with an RobotEnv action [v (m/s), DVFS level index]; same reward / costs."""
        cfg, p = self.cfg, self.robot
        raw, _, terminated, truncated, info = self.env.step(action_env)
        self._raw = raw
        self.steps += 1
        dt = float(info['dt_s'])
        self.t_s += dt
        r = -(dt - float(info['delta_distance_m']) / p.v_max)
        done = bool(terminated or truncated)
        completed = bool(info['completed'])
        soc = float(info['soc'])
        cost = np.array([
            float(info['qos_violation'] > 0.0),
            float(info['voltage_v'] < cfg.v_min_volt),
            float(info['current_a'] > cfg.i_max_amp),
            float(soc < cfg.soc_min),
        ])
        if done and not completed:
            d_rem = max(0.0, p.mission_distance_m - self.env.distance_m)
            r -= d_rem / cfg.v_fail_mps
            cost[3] += 1.0
        r *= cfg.reward_scale
        self.cost_sum += cost
        info = dict(info, cost=cost, mission_time_s=self.t_s)
        if done:
            info['episode'] = self.episode_summary(completed, soc)
        return self._obs(raw), float(r), cost, done, info

    def episode_summary(self, completed: bool, soc_end: float) -> dict:
        n = max(self.steps, 1)
        return dict(completed=float(completed), mission_time_s=self.t_s, steps=self.steps,
                    distance_m=self.env.distance_m, L=self.robot.mission_distance_m,
                    soh=self.env.soh_init, soc0=self.env.soc_init, soc_end=soc_end,
                    energy_kj=self.env.total_energy_j / 1e3,
                    rate_qos=self.cost_sum[0] / n, rate_volt=self.cost_sum[1] / n,
                    rate_curr=self.cost_sum[2] / n,
                    soc_viol=float(soc_end < self.cfg.soc_min or not completed))

    def limits(self) -> np.ndarray:
        c = self.cfg
        return np.array([c.limit_qos, c.limit_volt, c.limit_curr, c.limit_soc])

    def episode_constraint_values(self, ep: dict) -> np.ndarray:
        """Episode-level constraint statistics compared with limits() in the dual update."""
        return np.array([ep['rate_qos'], ep['rate_volt'], ep['rate_curr'], ep['soc_viol']])


def cpu_ghz(level: float) -> float:
    return float(CPU_FREQ_GHZ[int(np.clip(np.rint(level), 0, N_FREQ_LEVELS - 1))])
