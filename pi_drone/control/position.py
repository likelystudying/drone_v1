"""Position and velocity controllers (outer loops).

Position error -> velocity setpoint (P) -> acceleration setpoint (PID) ->
attitude and collective thrust, using the classical small-tilt-free mapping
from a desired acceleration vector to roll, pitch and thrust.
"""

from __future__ import annotations

import math

import numpy as np

from pi_drone.config import ControlConfig
from pi_drone.control.pid import PID, PIDGains
from pi_drone.mathutil import GRAVITY, clamp, clamp_norm
from pi_drone.types import AttitudeTarget, NavState, Setpoint


class PositionController:
    def __init__(self, config: ControlConfig, mass_kg: float, max_thrust_n: float) -> None:
        self.config = config
        self.mass = mass_kg
        self.max_thrust = max_thrust_n
        xy = PIDGains(config.vel_kp_xy, config.vel_ki_xy, config.vel_kd_xy)
        self.vel_pid = [
            PID(xy, output_limit=config.max_accel_xy, integral_limit=10.0, derivative_alpha=0.3),
            PID(xy, output_limit=config.max_accel_xy, integral_limit=10.0, derivative_alpha=0.3),
            PID(PIDGains(config.vel_kp_z, config.vel_ki_z, 0.0), output_limit=GRAVITY * 0.8, integral_limit=4.0),
        ]
        self.last_velocity_sp = np.zeros(3)
        self.last_accel_sp = np.zeros(3)

    def reset(self) -> None:
        for pid in self.vel_pid:
            pid.reset()
        self.last_velocity_sp = np.zeros(3)
        self.last_accel_sp = np.zeros(3)

    def velocity_setpoint(self, setpoint: Setpoint, nav: NavState) -> np.ndarray:
        c = self.config
        ff = np.asarray(setpoint.velocity, dtype=float) if setpoint.velocity is not None else np.zeros(3)
        if setpoint.position is None:
            vel = ff.copy()
        else:
            error = np.asarray(setpoint.position, dtype=float) - nav.pose.position()
            vel = ff + np.array([c.pos_kp_xy * error[0], c.pos_kp_xy * error[1], c.pos_kp_z * error[2]])
        vel[0:2] = clamp_norm(vel[0:2], c.max_speed_xy)
        vel[2] = clamp(vel[2], -c.max_speed_up, c.max_speed_down)
        return vel

    def compute(self, setpoint: Setpoint, nav: NavState, yaw_sp: float, dt: float) -> AttitudeTarget:
        c = self.config
        vel_sp = self.velocity_setpoint(setpoint, nav)
        vel = nav.velocity.as_array()
        accel = np.array([pid.update(float(sp), float(v), dt) for pid, sp, v in zip(self.vel_pid, vel_sp, vel)])
        accel[0:2] = clamp_norm(accel[0:2], c.max_accel_xy)
        self.last_velocity_sp = vel_sp
        self.last_accel_sp = accel
        return self.accel_to_attitude(accel, yaw_sp)

    def accel_to_attitude(self, accel: np.ndarray, yaw: float) -> AttitudeTarget:
        """Map a desired NED acceleration and heading to roll, pitch and thrust."""
        c = self.config
        lift = GRAVITY - float(accel[2])
        lift = max(lift, 0.15 * GRAVITY)
        a_fwd = math.cos(yaw) * accel[0] + math.sin(yaw) * accel[1]
        a_right = -math.sin(yaw) * accel[0] + math.cos(yaw) * accel[1]
        pitch = math.atan2(-a_fwd, lift)
        roll = math.atan2(a_right * math.cos(pitch), lift)
        tilt = math.acos(clamp(math.cos(roll) * math.cos(pitch), -1.0, 1.0))
        if tilt > c.max_tilt_rad:
            scale = c.max_tilt_rad / tilt
            roll *= scale
            pitch *= scale
        thrust = self.mass * lift / max(math.cos(roll) * math.cos(pitch), 0.3)
        return AttitudeTarget(roll, pitch, yaw, clamp(thrust, 0.0, self.max_thrust))
