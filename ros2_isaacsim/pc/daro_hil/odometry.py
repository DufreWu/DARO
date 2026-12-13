"""Per-control-period odometry integration (simulation time), shared by the ROS mission
node (pc/mission_node.py) and the in-process co-simulation (cosim/).

Distance is the integrated displacement of the measured position, speed the measured
planar speed, acceleration a first-order-filtered derivative of the speed; the motor
power model is evaluated on every sample and integrated (energy), so the period mean
is the time average of P_motor(v(t), a(t)), not P_motor of the mean speed.
"""

from __future__ import annotations

import math


class OdomAccumulator:
    """Integrates the odometry of one control period (simulation time)."""

    def __init__(self, accel_tau_s: float = 0.2):
        self.tau = accel_tau_s
        self.t = None
        self.pos = None
        self.v = 0.0
        self.a = 0.0
        self.reset_period()

    def reset_period(self):
        self.dist = 0.0
        self.e_motor = 0.0
        self.e_motor_cold = 0.0
        self.time = 0.0
        self.v_start = self.v

    def update(self, t: float, x: float, y: float, vx: float, vy: float, power_fn):
        v = math.hypot(vx, vy)
        if self.t is None:
            self.t, self.pos, self.v = t, (x, y), v
            return
        dt = t - self.t
        if dt <= 0.0:
            return
        if self.pos is not None:
            self.dist += math.hypot(x - self.pos[0], y - self.pos[1])
        a_raw = (v - self.v) / dt
        alpha = dt / (self.tau + dt)
        self.a += alpha * (a_raw - self.a)
        cold, hot = power_fn(v, self.a)
        self.e_motor += hot * dt
        self.e_motor_cold += cold * dt
        self.time += dt
        self.t, self.pos, self.v = t, (x, y), v
