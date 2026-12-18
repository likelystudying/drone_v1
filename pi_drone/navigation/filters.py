"""Classical state estimation filters."""

from __future__ import annotations

import math

import numpy as np

from pi_drone.mathutil import quat_from_euler, quat_integrate, quat_to_euler, quat_to_rot, wrap_angle


class MahonyFilter:
    """Nonlinear complementary attitude filter (Mahony et al., 2008).

    Gyro rates are integrated and corrected towards the gravity direction from
    the accelerometer and towards magnetic north from the magnetometer.  The
    integral term estimates gyro bias.
    """

    def __init__(self, kp: float = 0.3, ki: float = 0.02, kp_mag: float = 0.3, declination: float = 0.0, accel_gate: float = 0.05) -> None:
        self.kp = kp
        self.ki = ki
        self.kp_mag = kp_mag
        self.declination = declination
        self.accel_gate = accel_gate
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.bias = np.zeros(3)
        self.initialized = False
        self.accel_rejected = 0

    def initialize(self, accel: np.ndarray, mag: np.ndarray | None = None) -> None:
        """Level the filter from a static accelerometer sample and set heading from the magnetometer."""
        ax, ay, az = -accel / max(np.linalg.norm(accel), 1e-9)
        roll = math.atan2(ay, az)
        pitch = math.atan2(-ax, math.hypot(ay, az))
        yaw = 0.0
        if mag is not None:
            yaw = self._mag_heading(mag, roll, pitch)
        self.q = quat_from_euler(roll, pitch, yaw)
        self.bias = np.zeros(3)
        self.initialized = True

    def _mag_heading(self, mag: np.ndarray, roll: float, pitch: float) -> float:
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        mx = mag[0] * cp + mag[1] * sr * sp + mag[2] * cr * sp
        my = mag[1] * cr - mag[2] * sr
        return wrap_angle(math.atan2(-my, mx) + self.declination)

    def update(self, gyro: np.ndarray, accel: np.ndarray | None, mag: np.ndarray | None, dt: float, linear_accel: np.ndarray | None = None) -> np.ndarray:
        """Advance the filter.

        ``linear_accel`` is the vehicle's kinematic acceleration in the world
        frame (e.g. from differentiated GPS velocity); removing it from the
        accelerometer leaves gravity alone while the vehicle manoeuvres.
        """
        if dt <= 0:
            return self.q
        rotation = quat_to_rot(self.q)
        error = np.zeros(3)
        if accel is not None:
            if linear_accel is not None:
                accel = accel - rotation.T @ linear_accel
            norm = float(np.linalg.norm(accel))
            if abs(norm - 9.80665) < self.accel_gate * 9.80665:
                measured_down = -accel / norm
                estimated_down = rotation.T @ np.array([0.0, 0.0, 1.0])
                error += np.cross(measured_down, estimated_down)
            else:
                self.accel_rejected += 1
        if mag is not None and np.linalg.norm(mag) > 1e-6:
            field_world = rotation @ mag
            heading_error = wrap_angle(self.declination - math.atan2(field_world[1], field_world[0]))
            error_yaw = rotation.T @ np.array([0.0, 0.0, heading_error])
        else:
            error_yaw = np.zeros(3)
        self.bias -= self.ki * error * dt
        omega = gyro - self.bias + self.kp * error + self.kp_mag * error_yaw
        self.q = quat_integrate(self.q, omega, dt)
        return self.q

    def euler(self) -> tuple[float, float, float]:
        return quat_to_euler(self.q)

    def rotation(self) -> np.ndarray:
        return quat_to_rot(self.q)


class KinematicKalman:
    """Single-axis Kalman filter with state [position, velocity, accel bias].

    Acceleration is the control input; position and velocity measurements
    correct the state.  Process noise follows a white-acceleration model.
    """

    def __init__(self, accel_noise: float = 0.5, bias_noise: float = 0.01, position: float = 0.0) -> None:
        self.x = np.array([position, 0.0, 0.0])
        self.P = np.diag([1.0, 1.0, 0.1])
        self.accel_noise = accel_noise
        self.bias_noise = bias_noise
        self.innovations: list[float] = []

    def reset(self, position: float = 0.0, velocity: float = 0.0) -> None:
        self.x = np.array([position, velocity, self.x[2]])
        self.P = np.diag([1.0, 1.0, max(self.P[2, 2], 0.01)])

    def predict(self, accel: float, dt: float) -> None:
        if dt <= 0:
            return
        F = np.array([[1.0, dt, -0.5 * dt * dt], [0.0, 1.0, -dt], [0.0, 0.0, 1.0]])
        B = np.array([0.5 * dt * dt, dt, 0.0])
        self.x = F @ self.x + B * accel
        g = np.array([0.5 * dt * dt, dt, 0.0])
        Q = np.outer(g, g) * self.accel_noise**2
        Q[2, 2] += (self.bias_noise**2) * dt
        self.P = F @ self.P @ F.T + Q

    def _update(self, H: np.ndarray, z: float, r: float, gate: float | None) -> bool:
        y = z - float(H @ self.x)
        S = float(H @ self.P @ H) + r
        if gate is not None and y * y / S > gate * gate:
            return False
        K = self.P @ H / S
        self.x = self.x + K * y
        I_KH = np.eye(3) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * r
        self.innovations.append(y)
        if len(self.innovations) > 200:
            del self.innovations[:100]
        return True

    def update_position(self, z: float, std: float, gate: float | None = None) -> bool:
        return self._update(np.array([1.0, 0.0, 0.0]), z, std * std, gate)

    def update_velocity(self, v: float, std: float, gate: float | None = None) -> bool:
        return self._update(np.array([0.0, 1.0, 0.0]), v, std * std, gate)

    @property
    def position(self) -> float:
        return float(self.x[0])

    @property
    def velocity(self) -> float:
        return float(self.x[1])

    @property
    def bias(self) -> float:
        return float(self.x[2])

    @property
    def position_std(self) -> float:
        return math.sqrt(max(float(self.P[0, 0]), 0.0))


class AlphaBetaFilter:
    """Fixed-gain position/velocity tracker, used for the rangefinder."""

    def __init__(self, alpha: float = 0.5, beta: float = 0.1) -> None:
        if not 0 < alpha <= 1 or not 0 <= beta <= 2:
            raise ValueError("alpha must be in (0, 1], beta in [0, 2]")
        self.alpha = alpha
        self.beta = beta
        self.x: float | None = None
        self.v = 0.0

    def update(self, measurement: float, dt: float) -> float:
        if self.x is None or dt <= 0:
            self.x = measurement
            return measurement
        predicted = self.x + self.v * dt
        residual = measurement - predicted
        self.x = predicted + self.alpha * residual
        self.v += self.beta * residual / dt
        return self.x

    def reset(self) -> None:
        self.x = None
        self.v = 0.0
