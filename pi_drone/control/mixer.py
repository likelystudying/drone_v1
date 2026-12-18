"""Motor mixer: maps collective thrust and body torques to motor throttles.

The allocation matrix ``B`` maps per-motor thrust to
``[total thrust, roll torque, pitch torque, yaw torque]``.  The mixer solves
``B t = w`` with a pseudo-inverse and, when a motor saturates, gives up yaw
authority first, then collective thrust, so attitude control is preserved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pi_drone.config import MotorConfig


@dataclass
class MixerOutput:
    thrusts: np.ndarray
    throttles: list[float]
    saturated: bool
    yaw_reduced: bool


def allocation_matrix(motors: list[MotorConfig]) -> np.ndarray:
    rows = np.zeros((4, len(motors)))
    for i, m in enumerate(motors):
        x, y, _ = m.position
        rows[0, i] = 1.0
        rows[1, i] = -y
        rows[2, i] = x
        rows[3, i] = m.spin * m.torque_coefficient
    return rows


class Mixer:
    def __init__(self, motors: list[MotorConfig], idle_throttle: float = 0.0) -> None:
        self.motors = list(motors)
        self.matrix = allocation_matrix(self.motors)
        self.pinv = np.linalg.pinv(self.matrix)
        self.max_thrust = np.array([m.max_thrust_n for m in self.motors])
        self.idle_throttle = idle_throttle
        self.thrust_scale = 1.0
        self.disabled: set[int] = set()

    def set_voltage(self, voltage: float, full_voltage: float) -> None:
        """Battery compensation: thrust at a given throttle drops with (V / V_full)^2."""
        if voltage <= 0 or full_voltage <= 0:
            self.thrust_scale = 1.0
            return
        self.thrust_scale = min(1.0, (voltage / full_voltage) ** 2)

    def disable_motor(self, index: int) -> None:
        """Remove a failed motor and recompute the allocation."""
        if not 0 <= index < len(self.motors):
            raise IndexError(index)
        self.disabled.add(index)
        matrix = self.matrix.copy()
        for i in self.disabled:
            matrix[:, i] = 0.0
        self.pinv = np.linalg.pinv(matrix)

    def _solve(self, collective: float, torque: np.ndarray) -> np.ndarray:
        return self.pinv @ np.array([collective, torque[0], torque[1], torque[2]])

    def mix(self, collective_n: float, torque: np.ndarray) -> MixerOutput:
        torque = np.asarray(torque, dtype=float)
        limit = self.max_thrust * self.thrust_scale
        thrusts = self._solve(collective_n, torque)
        yaw_reduced = False
        if np.any(thrusts > limit) or np.any(thrusts < 0.0):
            no_yaw = self._solve(collective_n, np.array([torque[0], torque[1], 0.0]))
            yaw_only = thrusts - no_yaw
            scale = self._feasible_scale(no_yaw, yaw_only, limit)
            thrusts = no_yaw + scale * yaw_only
            yaw_reduced = scale < 1.0
        if np.any(thrusts > limit) or np.any(thrusts < 0.0):
            thrusts = self._shift_collective(thrusts, limit)
        saturated = bool(np.any(thrusts > limit + 1e-9) or np.any(thrusts < -1e-9))
        thrusts = np.clip(thrusts, 0.0, limit)
        for i in self.disabled:
            thrusts[i] = 0.0
        return MixerOutput(thrusts, self.to_throttles(thrusts), saturated, yaw_reduced)

    @staticmethod
    def _feasible_scale(base: np.ndarray, delta: np.ndarray, limit: np.ndarray) -> float:
        scale = 1.0
        for b, d, hi in zip(base, delta, limit):
            if d > 1e-12 and b + d > hi:
                scale = min(scale, max(0.0, (hi - b) / d))
            elif d < -1e-12 and b + d < 0.0:
                scale = min(scale, max(0.0, -b / d))
        return scale

    @staticmethod
    def _shift_collective(thrusts: np.ndarray, limit: np.ndarray) -> np.ndarray:
        over = float(np.max(thrusts - limit))
        under = float(np.max(-thrusts))
        if over > 0 and under <= 0:
            return thrusts - min(over, float(np.min(thrusts)))
        if under > 0 and over <= 0:
            return thrusts + min(under, float(np.min(limit - thrusts)))
        return thrusts

    def to_throttles(self, thrusts: np.ndarray) -> list[float]:
        out = []
        for i, (t, t_max) in enumerate(zip(thrusts, self.max_thrust)):
            if i in self.disabled:
                out.append(0.0)
                continue
            throttle = math.sqrt(max(0.0, t) / (t_max * self.thrust_scale))
            out.append(min(1.0, max(self.idle_throttle, throttle)))
        return out

    def wrench(self, thrusts: np.ndarray) -> np.ndarray:
        return self.matrix @ thrusts
