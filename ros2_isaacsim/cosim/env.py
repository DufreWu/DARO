"""DaroCoSimEnv: Gymnasium-style interface of the mechanical-computing-battery co-simulation.

    env = DaroCoSimEnv(backend, plant_cfg, clock)
    obs, info = env.reset(seed=42, scenario={...})
    obs, reward, terminated, truncated, info = env.step({"speed": 3.0, "cpu_frequency": 2.0352})

One step = one control period (clock.control_dt of simulation time). The backend
(Isaac Sim + EVIS, or the synthetic backend for offline tests) advances frame by
frame with the speed command; the plant then integrates the measured period.

obs   : RobotEnv observation vector (what a controller may use; BMS SOC, SOH unknown
        with battery_obs='bms', sensor noise per the plant configuration).
info  : ground truth and diagnostics for logging/evaluation only. Never pass it to a
        controller; controllers get platform sensors through env.sensors (SensorBus).
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from .clock import SimClock, check_batches
from .plant import CoSimPlant, PeriodMeasurement, SensorBus


class DaroCoSimEnv:
    def __init__(self, backend, plant_cfg: dict, clock: SimClock, privileged_sensors: bool = False,
                 plant_model: Optional[dict] = None):
        self.backend = backend
        self.plant_cfg = dict(plant_cfg)
        self.plant_model = dict(plant_model or {})     # plant-only variants (plant_variants.py)
        self.clock = clock
        self.privileged = bool(privileged_sensors)
        self.plant: Optional[CoSimPlant] = None
        self.sensors: Optional[SensorBus] = None
        self.k = 0
        self.max_time_s = float('inf')
        self.finished = True
        self.v_cmd = 0.0
        self.last_batches = []

    # ------------------------------------------------------------------------------
    def reset(self, seed: int, scenario: dict):
        """scenario: soc_init, soh_init, mission_distance_m, [max_time_s], [plant] (model
        mismatch overrides of envs.robot_env.PLANT_KEYS)."""
        self.plant = CoSimPlant(self.plant_cfg, float(scenario.get('soc_init', 1.0)),
                                float(scenario.get('soh_init', 1.0)),
                                float(scenario.get('mission_distance_m', 500.0)),
                                scenario.get('plant'),
                                dict(self.plant_model, **(scenario.get('plant_model') or {})))
        obs, info = self.plant.reset(seed)
        self.sensors = SensorBus(self.plant, privileged=self.privileged)
        self.max_time_s = float(scenario.get('max_time_s', float('inf')))
        self.k = 0
        self.v_cmd = 0.0
        self.finished = False
        self.t0 = self.backend.begin_episode(self.plant.motor_power_sample)
        info.update(t0_sim_abs=self.t0, **self.plant.ground_truth())
        return obs, info

    def step(self, action: dict):
        if self.finished:
            raise RuntimeError('episode finished; call reset()')
        v_cmd = float(action['speed'])
        f_cmd = float(action['cpu_frequency'])
        if not (math.isfinite(v_cmd) and math.isfinite(f_cmd)):
            raise ValueError(f'non-finite action {action}')
        v_cmd = max(0.0, v_cmd)
        self.v_cmd = v_cmd
        wall0 = time.monotonic()
        t_start = self.k * self.clock.control_dt
        m: PeriodMeasurement = self.backend.run_period(v_cmd, self.clock.control_frames, t_start)
        bc = check_batches(m.batches, self.t0 + t_start, self.t0 + t_start + m.dt, self.clock.batch_dt)
        m.extra.update(batch_n=bc['n'], batch_missing=bc['missing'], batch_dup=bc['duplicates'],
                       batch_outside=bc['outside'], batch_ok=bc['ok'],
                       wall_period_s=time.monotonic() - wall0,
                       planner_tick=bool(self.k % self.clock.planner_every == 0))
        obs, reward, term, trunc, info = self.plant.step(m, f_cmd)
        self.last_batches = m.batches
        self.sensors.push(info)
        self.k += 1
        t_ep = self.k * self.clock.control_dt
        if not (term or trunc) and t_ep >= self.max_time_s - 1e-9:
            trunc = True
            info['truncated'] = True
            info['termination'] = 'max_time'
        info.update(t_episode_s=t_ep, cpu_ghz_cmd=f_cmd)
        if term or trunc:
            self.finished = True
            self.backend.end_episode()
        return obs, reward, term, trunc, info


class SyntheticBackend:
    """Offline stand-in for Isaac Sim + EVIS (tests, no GPU): straight-line kinematics with
    the same acceleration/deceleration limits as daro_sim.py, and an event stream whose
    rate follows the event table N(v, c) (Poisson counts, uniform timestamps per frame),
    batched by timestamp with the same Batcher as EVIS.

    wall_delay_s adds a random wall-clock sleep per frame (timing-independence tests).
    """

    def __init__(self, clock: SimClock, complexity: float = 2.0, seed: int = 0,
                 a_max: float = 0.75, d_max: float = 1.5, wall_delay_s: float = 0.0,
                 event_scale: float = 1.0):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pc'))
        from daro_hil.events import Batcher
        from daro_hil.odometry import OdomAccumulator
        from envs.robot_env import events_per_batch

        self._Batcher, self._Odom, self._epb = Batcher, OdomAccumulator, events_per_batch
        self.clock, self.c = clock, float(complexity)
        self.rng = np.random.default_rng(seed)
        self.delay_rng = np.random.default_rng(seed + 10_007)   # wall-clock delays only
        self.a_max, self.d_max = float(a_max), float(d_max)
        self.wall_delay_s = float(wall_delay_s)
        self.event_scale = float(event_scale)
        self.frame = 0
        self.x = self.v = 0.0
        self.batches = []
        self.batcher = None
        self.odom = None
        self.power_fn = None
        self.frames_log = []

    def meta(self):
        return dict(backend='synthetic', complexity=self.c, event_scale=self.event_scale)

    def begin_episode(self, power_fn):
        """Stop, then start the batch grid and the odometry at the current frame."""
        from .plant import EVENT_DTYPE
        while self.v > 1e-6:
            self._step_frame(0.0, record=False)
        t0 = self.clock.frame_time(self.frame)
        self.batcher = self._Batcher(self.clock.batch_dt, EVENT_DTYPE)
        self.batcher.t_start = t0
        self.batches = []
        self.power_fn = power_fn
        self.odom = self._Odom()
        self.odom.update(t0, self.x, 0.0, self.v, 0.0, power_fn)
        self.odom.reset_period()
        return t0

    def _step_frame(self, v_cmd: float, record: bool = True):
        dt = self.clock.frame_dt
        if self.wall_delay_s > 0:
            time.sleep(float(self.delay_rng.uniform(0.0, self.wall_delay_s)))
        dv = v_cmd - self.v
        lim = (self.a_max if abs(v_cmd) > abs(self.v) else self.d_max) * dt
        self.v += float(np.clip(dv, -lim, lim))
        self.x += self.v * dt
        self.frame += 1
        t = self.clock.frame_time(self.frame)
        if not record:
            return t
        rate = self.event_scale * self._epb(self.v, self.c) / self.clock.batch_dt
        n = int(self.rng.poisson(rate * dt))
        ts = np.sort(t - self.rng.uniform(0.0, dt, n))
        ps = np.where(self.rng.random(n) < 0.5, 1, -1).astype(np.int8)
        z = np.zeros(n, np.uint16)
        for t_start, ev in self.batcher.push(ts, z, z, ps, t):
            n_on = int(np.count_nonzero(ev['p'] > 0))
            self.batches.append(dict(t_start=t_start, t_end=t_start + self.clock.batch_dt,
                                     n_events=int(ev.size), n_on=n_on, n_off=int(ev.size) - n_on,
                                     proc_ms=0.0))
        self.odom.update(t, self.x, 0.0, self.v, 0.0, self.power_fn)
        return t

    def run_period(self, v_cmd: float, n_frames: int, t_start_ep: float) -> PeriodMeasurement:
        o = self.odom
        for _ in range(n_frames):
            t = self._step_frame(v_cmd)
        done = [b for b in self.batches if b['t_end'] <= t + 1e-9]
        self.batches = [b for b in self.batches if b['t_end'] > t + 1e-9]
        dt = o.time
        m = PeriodMeasurement(t_start=t_start_ep, dt=dt, distance_m=o.dist, speed_mean=o.dist / dt,
                              accel=(o.v - o.v_start) / dt, motor_w=o.e_motor / dt,
                              motor_cold_w=o.e_motor_cold / dt, v_cmd=v_cmd, batches=done,
                              extra=dict(x=self.x, y=0.0, speed_end=self.v, frame_abs=self.frame))
        o.reset_period()
        return m

    def end_episode(self):
        pass

    def close(self):
        pass
