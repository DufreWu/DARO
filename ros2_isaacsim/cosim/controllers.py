"""Controllers for the co-simulation.

A controller maps the observation (RobotEnv._get_obs() vector) to an action dict

    {"speed": m/s, "cpu_frequency": GHz}

The simulator applies the speed as the speed limit of the rover (the route
follower steers and may drive slower in sharp turns) and the frequency as a
virtual DVFS level of the modelled TX2 (lowest level >= the request).

Interface: reset(sensors) at the start of each episode, act(obs, t_s) every control
period, planner_tick(t_s) every planner period (no-op unless used).
"""

from __future__ import annotations

import time

import numpy as np

from .plant import DARO_ROOT  # noqa: F401  (puts the repository on sys.path)
from envs.robot_env import CPU_FREQ_GHZ, N_FREQ_LEVELS


class Controller:
    name = 'controller'

    def reset(self, sensors=None):
        pass

    def act(self, obs, t_s: float) -> dict:
        raise NotImplementedError

    def planner_tick(self, t_s: float):
        pass

    def describe(self) -> dict:
        return dict(type=type(self).__name__, name=self.name)


class FixedController(Controller):
    """Constant speed and CPU frequency."""

    def __init__(self, speed: float, cpu_frequency: float):
        self.speed, self.f = float(speed), float(cpu_frequency)
        self.name = f'fixed(v={self.speed:g},f={self.f:g})'

    def act(self, obs, t_s):
        return {'speed': self.speed, 'cpu_frequency': self.f}

    def describe(self):
        return dict(super().describe(), speed=self.speed, cpu_frequency=self.f)


class ScheduleController(Controller):
    """Piecewise-constant open-loop schedule [(t_from_s, speed, cpu_frequency), ...]
    in episode simulation time."""

    def __init__(self, schedule):
        self.schedule = sorted((float(t), float(v), float(f)) for t, v, f in schedule)
        if not self.schedule or self.schedule[0][0] > 0.0:
            raise ValueError('schedule must start at t = 0')
        self.name = 'schedule'

    def act(self, obs, t_s):
        v, f = self.schedule[0][1:]
        for t0, vv, ff in self.schedule:
            if t_s + 1e-9 >= t0:
                v, f = vv, ff
        return {'speed': v, 'cpu_frequency': f}

    def describe(self):
        return dict(super().describe(), schedule=self.schedule)


class PolicyController(Controller):
    """Adapter for the controllers of evaluation.benchmark.POLICIES (DARO and baselines).

    The policy sees the observation vector and, through attach_sensors(), the
    whitelisted SensorBus; it is never given the plant. Parameters are those of the
    evaluation (no tuning here).
    """

    def __init__(self, policy_name: str, cfg: dict, seed: int = 0):
        from evaluation.benchmark import POLICIES
        from envs.test_env import make_robot

        cls, over, _group = POLICIES[policy_name]
        if cls == 'oracle':
            raise ValueError('oracles read the true future workload; not supported')
        self.cfg = dict(cfg, **{k: v for k, v in over.items() if k != 'observe_c'})
        self.policy = cls(make_robot(self.cfg), self.cfg)
        self.name = policy_name
        self.seed = int(seed)
        self.decision_s = 0.0
        self.n_calls = 0

    def reset(self, sensors=None):
        if hasattr(self.policy, 'reset'):
            self.policy.reset()
        if getattr(self.policy, 'needs_sensors', False):
            if sensors is None:
                raise RuntimeError(f'{self.name} needs platform sensors')
            self.policy.attach_sensors(sensors, self.seed)
        self.decision_s, self.n_calls = 0.0, 0

    def act(self, obs, t_s):
        t0 = time.perf_counter()
        a = self.policy.select_action(obs, deterministic=True)
        self.decision_s += time.perf_counter() - t0
        self.n_calls += 1
        level = int(np.clip(np.rint(a[1]), 0, N_FREQ_LEVELS - 1))
        return {'speed': float(a[0]), 'cpu_frequency': float(CPU_FREQ_GHZ[level])}

    def describe(self):
        return dict(super().describe(), policy=self.name)


def make_controller(spec: dict, plant_cfg: dict, seed: int) -> Controller:
    kind = spec.get('type', 'fixed')
    if kind == 'fixed':
        return FixedController(spec.get('speed', 2.0), spec.get('cpu_frequency_ghz', float(CPU_FREQ_GHZ[-1])))
    if kind == 'schedule':
        return ScheduleController(spec['schedule'])
    if kind == 'policy':
        return PolicyController(spec['policy'], plant_cfg, seed)
    raise ValueError(f'unknown controller type {kind!r}')
