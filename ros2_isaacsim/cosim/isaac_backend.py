"""Isaac Sim 6 + EVIS backend of the co-simulation (same process as the plant/controller).

Import only after simulator/daro_sim.py has been imported (it starts SimulationApp
and parses its own arguments from sys.argv; run_cosim.py does this). The scene,
the Leatherback, the route follower (pure pursuit) and the speed/steering slew
limits are those of daro_sim.py; the speed command of the controller is the speed
limit of the route follower (as in daro_sim.py --control-mode hybrid).

Time: frame k of the backend is at simulation time k / sim_hz (one
simulation_app.update() = one physics step = one render = one EVIS frame). The
timeline time is read every frame and its step is logged (frame_dt_err_max).
Nothing here depends on the wall clock except optional pacing / injected delays.
"""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import numpy as np

from .plant import PeriodMeasurement

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'pc'))
from daro_hil.odometry import OdomAccumulator  # noqa: E402


class IsaacBackend:
    def __init__(self, ds, clock, route_speed_cap: float = 6.0, ros: bool = False,
                 realtime: bool = False, wall_delay_s: float = 0.0, frame_logger=None,
                 frames_every: int = 6, delay_seed: int = 0):
        import omni.timeline
        from evis_camera import EvisEventCamera

        self.ds, self.A, self.clock = ds, ds.ARGS, clock
        A = self.A
        if abs(float(A.sim_hz) - clock.sim_hz) > 1e-9:
            raise ValueError('daro_sim --sim-hz and the co-simulation clock differ')
        self.dt = clock.frame_dt
        self.A.max_speed = float(route_speed_cap)    # route follower's own cap (turns); the
        # controller's speed command is applied as a limit below it
        self.realtime, self.wall_delay_s = bool(realtime), float(wall_delay_s)
        self.delay_rng = np.random.default_rng(delay_seed)
        self.frame_logger, self.frames_every = frame_logger, max(1, int(frames_every))

        rng = random.Random(A.seed)
        if A.scene == 'grid':
            objects = ds.zoned_grid_objects(A, A.seed)
        else:
            objects = ds.sample_obstacles(A, ds.choose_obstacle_count(A, rng), rng)
        self.n_objects = len(objects)
        ds.stage_utils.set_stage_up_axis('Z')
        ds.stage_utils.set_stage_units(meters_per_unit=1.0)
        self.dyn = ds.spawn_grid_world(A, objects)
        self.robot, _z = ds.load_leatherback()
        ds.paint_robot(A.robot_color)
        if A.event_camera != 'evis':
            raise ValueError('the co-simulation needs --event-camera evis')
        self.evis = EvisEventCamera(A, str(A.camera_prim), self.dt)
        self.evis.listeners.append(self._on_batch)
        ds.SimulationManager.setup_simulation(dt=self.dt, device=A.device)
        ds.RenderingManager.set_dt(self.dt)
        self.steer_idx = self.robot.get_dof_indices(ds.STEERING_JOINTS)
        self.wheel_idx = self.robot.get_dof_indices(ds.WHEEL_JOINTS)
        self.ack = ds.AckermannController(wheel_base=float(A.wheel_base), track_width=float(A.track_width),
                                          front_wheel_radius=float(A.wheel_radius),
                                          back_wheel_radius=float(A.wheel_radius))
        self.timeline = omni.timeline.get_timeline_interface()
        self.ros = None
        if ros:
            self.ros = ds.PcRosInterface(A)
            self.evis.attach_ros(self.ros.node, A)
        ds.app_utils.play()
        for k in range(max(1, int(A.settling_frames))):
            ds.simulation_app.update()
            if ds.get_valid_robot_pose(self.robot) is None:
                raise RuntimeError(f'Leatherback pose invalid during settling frame {k}')
        self.frame = 0
        self.cmd_speed = self.cmd_steer = 0.0
        self.prev_pos = self.prev_heading = None
        self.wp = 1
        self.pending = []
        self.speed = 0.0
        self.tl_prev = None
        self.wall0 = time.monotonic()
        self.frame_dt_err_max = 0.0
        self.odom = None
        self.power_fn = None
        self._reset_period_stats()

    def meta(self):
        A = self.A
        return dict(backend='isaac', complexity=A.complexity, scene=A.scene, seed=A.seed,
                    route_shape=A.route_shape, route_scale=A.route_scale, n_objects=self.n_objects,
                    n_dynamic=len(self.dyn), sim_hz=A.sim_hz, route_speed_cap=A.max_speed,
                    max_acceleration=A.max_acceleration, max_deceleration=A.max_deceleration,
                    evis=self.evis.meta, ros=self.ros is not None, realtime=self.realtime,
                    wall_delay_s=self.wall_delay_s, headless=bool(A.headless))

    # -- per frame -------------------------------------------------------------------
    def _on_batch(self, rec):
        self.pending.append(dict(rec, speed_mps=self.speed, frame_abs=self.frame))

    def _reset_period_stats(self):
        self.ps = dict(n=0, v_min=float('inf'), v_max=0.0, yaw_rate_sum=0.0, steer_sum=0.0,
                       wheel_sum=0.0, wheel_n=0, a_abs_max=0.0)

    def _frame(self, v_limit: float):
        ds, A, dt = self.ds, self.A, self.dt
        if self.wall_delay_s > 0:
            time.sleep(float(self.delay_rng.uniform(0.0, self.wall_delay_s)))
        t = self.frame * dt
        ds.update_dynamic_scene_objects(self.dyn, t)
        ds.simulation_app.update()
        tl = float(self.timeline.get_current_time())
        if self.tl_prev is not None:
            self.frame_dt_err_max = max(self.frame_dt_err_max, abs((tl - self.tl_prev) - dt))
        self.tl_prev = tl
        pose = ds.get_valid_robot_pose(self.robot)
        if pose is None:
            raise RuntimeError('Leatherback pose is non-finite')
        pos, quat = pose
        x, y = float(pos[0]), float(pos[1])
        heading = ds.quaternion_wxyz_to_yaw(quat)
        if self.prev_pos is None:
            vx = vy = yaw_rate = 0.0
        else:
            vx, vy = (x - self.prev_pos[0]) / dt, (y - self.prev_pos[1]) / dt
            yaw_rate = ds.wrap_to_pi(heading - self.prev_heading) / dt
        self.prev_pos, self.prev_heading = (x, y), heading
        speed_prev, self.speed = self.speed, math.hypot(vx, vy)

        target = ds.ROUTE_WAYPOINTS[self.wp]
        if math.hypot(target[0] - x, target[1] - y) < A.goal_tolerance:
            self.wp = (self.wp + 1) % len(ds.ROUTE_WAYPOINTS)
            target = ds.ROUTE_WAYPOINTS[self.wp]
        desired_speed, desired_steer, _nearest = ds.autonomous_command(
            x, y, heading, target, [], A, current_speed=self.cmd_speed)
        desired_speed = max(0.0, min(desired_speed, float(v_limit), float(A.max_speed)))
        desired_steer = max(-A.max_steer, min(A.max_steer, desired_steer))
        rate = A.max_acceleration if abs(desired_speed) > abs(self.cmd_speed) else A.max_deceleration
        self.cmd_speed += float(np.clip(desired_speed - self.cmd_speed, -rate * dt, rate * dt))
        tau = max(0.0, float(A.steer_time_constant))
        alpha = 1.0 if tau == 0.0 else dt / (tau + dt)
        filtered = self.cmd_steer + alpha * (desired_steer - self.cmd_steer)
        ms = max(0.0, float(A.max_steer_rate)) * dt
        self.cmd_steer += float(np.clip(filtered - self.cmd_steer, -ms, ms))
        jp, jv = self.ack.forward([self.cmd_steer, 0.0, self.cmd_speed, 0.0, dt])
        if jp is not None:
            self.robot.set_dof_position_targets(jp, dof_indices=self.steer_idx)
        if jv is not None:
            self.robot.set_dof_velocity_targets(jv, dof_indices=self.wheel_idx)
        try:
            eff = self.robot.get_dof_efforts(dof_indices=self.wheel_idx).numpy()[0]
            spd = self.robot.get_dof_velocities(dof_indices=self.wheel_idx).numpy()[0]
            wheel_w = float(np.sum(eff * spd))
        except Exception:  # noqa: BLE001
            wheel_w = float('nan')

        self.evis.step(self.frame, t, self.speed)
        if self.ros is not None:
            self.ros.spin_once()
            self.ros.publish_state(t, A, pos, quat, np.array([vx, vy, 0.0]), np.array([0.0, 0.0, yaw_rate]))

        ps = self.ps
        ps['n'] += 1
        ps['v_min'] = min(ps['v_min'], self.speed)
        ps['v_max'] = max(ps['v_max'], self.speed)
        ps['yaw_rate_sum'] += yaw_rate
        ps['steer_sum'] += self.cmd_steer
        ps['a_abs_max'] = max(ps['a_abs_max'], abs(self.speed - speed_prev) / dt)
        if math.isfinite(wheel_w):
            ps['wheel_sum'] += wheel_w
            ps['wheel_n'] += 1
        if self.frame_logger is not None and self.frame % self.frames_every == 0:
            self.frame_logger(dict(t_sim=t, wall_s=time.monotonic() - self.wall0, x=x, y=y,
                                   yaw=heading, speed=self.speed, v_limit=v_limit,
                                   cmd_speed=self.cmd_speed, steer=self.cmd_steer, yaw_rate=yaw_rate,
                                   wheel_mech_w=wheel_w, timeline_t=tl))
        self.frame += 1
        if self.realtime:
            delay = self.wall0 + self.frame * dt - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        return t, x, y, vx, vy

    # -- episodes ---------------------------------------------------------------------
    def begin_episode(self, power_fn, min_frames: int = 30, timeout_frames: int = 3600):
        """Bring the rover to rest (not part of the episode), then start the batch grid and
        the odometry at the current frame. The rover is not teleported (daro_sim.py: the
        constrained suspension must not be teleported after playback starts)."""
        n = 0
        while True:
            t, x, y, vx, vy = self._frame(0.0)
            n += 1
            if self.evis.started and self.speed < 0.02 and self.cmd_speed == 0.0 and n >= min_frames:
                break
            if n > timeout_frames:
                raise RuntimeError('rover did not come to rest / EVIS not ready')
        self.evis.realign(t)
        self.pending = []
        self.power_fn = power_fn
        self.odom = OdomAccumulator()
        self.odom.update(t, x, y, vx, vy, power_fn)
        self.odom.reset_period()
        self._reset_period_stats()
        return t

    def run_period(self, v_cmd: float, n_frames: int, t_start_ep: float) -> PeriodMeasurement:
        o = self.odom
        for _ in range(n_frames):
            t, x, y, vx, vy = self._frame(v_cmd)
            o.update(t, x, y, vx, vy, self.power_fn)
        done = [b for b in self.pending if b['t_end'] <= t + 1e-9]
        self.pending = [b for b in self.pending if b['t_end'] > t + 1e-9]
        dt = o.time
        ps = self.ps
        extra = dict(x=x, y=y, speed_end=self.speed, speed_min=ps['v_min'], speed_max=ps['v_max'],
                     accel_abs_max=ps['a_abs_max'], yaw_rate_mean=ps['yaw_rate_sum'] / max(ps['n'], 1),
                     steer_mean=ps['steer_sum'] / max(ps['n'], 1),
                     wheel_mech_w=ps['wheel_sum'] / ps['wheel_n'] if ps['wheel_n'] else float('nan'),
                     frame_abs=self.frame, t_sim_abs=t, frame_dt_err_max=self.frame_dt_err_max,
                     route_progress=float(self.ds.route_progress(x, y)))
        m = PeriodMeasurement(t_start=t_start_ep, dt=dt, distance_m=o.dist, speed_mean=o.dist / dt,
                              accel=(o.v - o.v_start) / dt, motor_w=o.e_motor / dt,
                              motor_cold_w=o.e_motor_cold / dt, v_cmd=v_cmd, batches=done, extra=extra)
        o.reset_period()
        self._reset_period_stats()
        return m

    def end_episode(self):
        pass

    def close(self):
        self.evis.close()
        if self.ros is not None:
            self.ros.close()
        self.ds.app_utils.stop()
