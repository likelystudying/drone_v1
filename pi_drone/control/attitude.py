"""Attitude and body-rate controllers (inner loops)."""

from __future__ import annotations

import numpy as np

from pi_drone.config import AirframeConfig, ControlConfig
from pi_drone.control.pid import PID, PIDGains
from pi_drone.mathutil import clamp, wrap_angle
from pi_drone.types import AttitudeTarget, NavState


class AttitudeController:
    """Proportional angle loop producing body-rate setpoints.

    Euler errors are mapped to body rates through the inverse kinematic
    relation so that yaw corrections do not disturb roll and pitch at tilt.
    """

    def __init__(self, config: ControlConfig) -> None:
        self.config = config

    def compute(self, target: AttitudeTarget, nav: NavState) -> np.ndarray:
        c = self.config
        pose = nav.pose
        e_roll = target.roll - pose.roll
        e_pitch = target.pitch - pose.pitch
        e_yaw = wrap_angle(target.yaw - pose.yaw)
        roll_dot = c.att_kp_rp * e_roll
        pitch_dot = c.att_kp_rp * e_pitch
        yaw_dot = c.att_kp_yaw * e_yaw + target.yaw_rate_ff
        sr, cr = np.sin(pose.roll), np.cos(pose.roll)
        sp, cp = np.sin(pose.pitch), np.cos(pose.pitch)
        p = roll_dot - sp * yaw_dot
        q = cr * pitch_dot + sr * cp * yaw_dot
        r = -sr * pitch_dot + cr * cp * yaw_dot
        return np.array([
            clamp(p, -c.max_rate_rp, c.max_rate_rp),
            clamp(q, -c.max_rate_rp, c.max_rate_rp),
            clamp(r, -c.max_rate_yaw, c.max_rate_yaw),
        ])


class RateController:
    """PID on body rates; output is a torque (N m) scaled by the inertia."""

    def __init__(self, config: ControlConfig, airframe: AirframeConfig) -> None:
        self.inertia = np.asarray(airframe.inertia, dtype=float)
        rp = PIDGains(config.rate_kp_rp, config.rate_ki_rp, config.rate_kd_rp)
        yaw = PIDGains(config.rate_kp_yaw, config.rate_ki_yaw, 0.0)
        self.pids = [
            PID(rp, output_limit=60.0, integral_limit=0.5, derivative_alpha=0.5),
            PID(rp, output_limit=60.0, integral_limit=0.5, derivative_alpha=0.5),
            PID(yaw, output_limit=15.0, integral_limit=0.5),
        ]

    def reset(self) -> None:
        for pid in self.pids:
            pid.reset()

    def compute(self, rate_sp: np.ndarray, rates: np.ndarray, dt: float) -> np.ndarray:
        angular_accel = np.array([pid.update(float(sp), float(m), dt) for pid, sp, m in zip(self.pids, rate_sp, rates)])
        return self.inertia * angular_accel
