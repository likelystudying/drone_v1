"""Rotation, quaternion and geodetic helpers.

Quaternions are ``[w, x, y, z]`` and rotate body vectors into the world frame.
Euler angles are ZYX (yaw, pitch, roll) aerospace convention.
"""

from __future__ import annotations

import math

import numpy as np

GRAVITY = 9.80665
EARTH_RADIUS_M = 6_378_137.0


def clamp(value: float, low: float, high: float) -> float:
    if low > high:
        raise ValueError("low must not exceed high")
    return max(low, min(high, value))


def wrap_angle(angle: float) -> float:
    """Wrap to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > limit > 0.0:
        return vector * (limit / norm)
    return vector


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def euler_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    q = q / norm
    return q if q[0] >= 0.0 else -q


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return quat_normalize(np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]))


def quat_to_euler(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(clamp(2 * (w * y - z * x), -1.0, 1.0))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_derivative(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """dq/dt for body angular rate ``omega``."""
    return 0.5 * quat_multiply(q, np.array([0.0, omega[0], omega[1], omega[2]]))


def quat_integrate(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """Exact integration assuming constant body rate over ``dt``."""
    angle = float(np.linalg.norm(omega)) * dt
    if angle < 1e-12:
        return q.copy()
    axis = omega / np.linalg.norm(omega)
    half = angle / 2
    dq = np.array([math.cos(half), *(axis * math.sin(half))])
    return quat_normalize(quat_multiply(q, dq))


def tilt_angle(roll: float, pitch: float) -> float:
    """Angle between body z and world z."""
    return math.acos(clamp(math.cos(roll) * math.cos(pitch), -1.0, 1.0))


def ned_to_geodetic(north: float, east: float, down: float, home: tuple[float, float, float]) -> tuple[float, float, float]:
    """Flat-earth conversion, adequate within a few kilometres of home."""
    lat0, lon0, alt0 = home
    lat = lat0 + math.degrees(north / EARTH_RADIUS_M)
    lon = lon0 + math.degrees(east / (EARTH_RADIUS_M * math.cos(math.radians(lat0))))
    return lat, lon, alt0 - down


def geodetic_to_ned(lat: float, lon: float, alt: float, home: tuple[float, float, float]) -> tuple[float, float, float]:
    lat0, lon0, alt0 = home
    north = math.radians(lat - lat0) * EARTH_RADIUS_M
    east = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    return north, east, alt0 - alt


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def isa_pressure(altitude_m: float, sea_level_pa: float = 101_325.0) -> float:
    """International Standard Atmosphere pressure, troposphere only."""
    return sea_level_pa * (1.0 - 2.25577e-5 * altitude_m) ** 5.25588


def isa_altitude(pressure_pa: float, sea_level_pa: float = 101_325.0) -> float:
    return (1.0 - (pressure_pa / sea_level_pa) ** (1.0 / 5.25588)) / 2.25577e-5


def isa_density(altitude_m: float) -> float:
    return 1.225 * (1.0 - 2.25577e-5 * altitude_m) ** 4.25588


def isa_temperature_c(altitude_m: float) -> float:
    return 15.0 - 0.0065 * altitude_m


class LowPass:
    """First-order low-pass filter parameterised by cutoff frequency."""

    def __init__(self, cutoff_hz: float, value: float | None = None) -> None:
        if cutoff_hz <= 0:
            raise ValueError("cutoff_hz must be positive")
        self.cutoff_hz = cutoff_hz
        self.value = value

    def update(self, sample: float, dt: float) -> float:
        if self.value is None or dt <= 0:
            self.value = sample
            return sample
        rc = 1.0 / (2.0 * math.pi * self.cutoff_hz)
        alpha = dt / (rc + dt)
        self.value += alpha * (sample - self.value)
        return self.value

    def reset(self, value: float | None = None) -> None:
        self.value = value
