"""Deterministic simulation clock of the co-simulation.

Everything is counted in physics/render frames of the simulator (integer), never in
wall-clock time: frame k of an episode is at simulation time t = k / sim_hz.

    physics + rendering + EVIS   every frame        (sim_hz, default 60 Hz)
    event batch                  every batch_dt      (40 ms; by event timestamp, the
                                                      frame grid is not a multiple)
    controller update            every control_dt    (1 s = control_frames frames)
    mission-level planner tick   every planner_dt    (10 s, a multiple of control_dt)

The wall-clock time only enters the logs (real-time factor).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SimClock:
    sim_hz: float = 60.0
    control_dt: float = 1.0
    planner_dt: float = 10.0
    batch_dt: float = 0.04

    def __post_init__(self):
        cf = self.control_dt * self.sim_hz
        if abs(cf - round(cf)) > 1e-9 or round(cf) < 1:
            raise ValueError(f'control_dt * sim_hz = {cf} must be a positive integer')
        pf = self.planner_dt / self.control_dt
        if abs(pf - round(pf)) > 1e-9 or round(pf) < 1:
            raise ValueError(f'planner_dt / control_dt = {pf} must be a positive integer')
        nb = self.control_dt / self.batch_dt
        if abs(nb - round(nb)) > 1e-9:
            raise ValueError(f'control_dt / batch_dt = {nb} must be an integer')

    @property
    def frame_dt(self) -> float:
        return 1.0 / self.sim_hz

    @property
    def control_frames(self) -> int:
        return int(round(self.control_dt * self.sim_hz))

    @property
    def planner_every(self) -> int:
        """Planner tick every this many control steps."""
        return int(round(self.planner_dt / self.control_dt))

    @property
    def batches_per_control(self) -> int:
        return int(round(self.control_dt / self.batch_dt))

    def frame_time(self, frame: int) -> float:
        return frame / self.sim_hz


def check_batches(batches: list, t_start: float, t_end: float, batch_dt: float) -> dict:
    """Completeness of the event batches of one control period [t_start, t_end).

    Returns n (count), expected, gaps/duplicates/out-of-window counts and ok.
    """
    expected = int(round((t_end - t_start) / batch_dt))
    starts = sorted(float(b['t_start']) for b in batches)
    grid = [t_start + k * batch_dt for k in range(expected)]
    tol = 1e-6
    matched = sum(1 for g in grid if any(abs(s - g) < tol for s in starts))
    dup = len(starts) - len({round(s / tol) for s in starts})
    outside = sum(1 for s in starts if s < t_start - tol or s + batch_dt > t_end + tol)
    ok = matched == expected and dup == 0 and outside == 0 and len(starts) == expected
    return dict(n=len(starts), expected=expected, missing=expected - matched,
                duplicates=dup, outside=outside, ok=bool(ok))
