"""Navigation estimators: interface, INS/GPS/baro fusion and ground truth."""

from __future__ import annotations

import abc
import math
from typing import TYPE_CHECKING

import numpy as np

from pi_drone.config import DroneConfig
from pi_drone.mathutil import GRAVITY, geodetic_to_ned
from pi_drone.navigation.filters import AlphaBetaFilter, KinematicKalman, MahonyFilter
from pi_drone.types import BodyRates, NavState, Pose, SensorSnapshot, Velocity

if TYPE_CHECKING:
    from pi_drone.sim.world import World


class Estimator(abc.ABC):
    """Turns raw sensor snapshots into a navigation solution."""

    name = "estimator"

    @abc.abstractmethod
    def update(self, sensors: SensorSnapshot, dt: float) -> NavState: ...

    def reset(self) -> None:
        """Forget state, e.g. before arming."""

    def set_home(self, lat: float, lon: float, alt: float) -> None:
        """Define the geodetic origin of the local NED frame."""


class InsEstimator(Estimator):
    """Loosely coupled inertial navigation.

    * attitude: Mahony complementary filter on gyro, accel and magnetometer
    * position/velocity: one ``KinematicKalman`` per NED axis driven by
      gravity-compensated acceleration, corrected by GPS (horizontal, plus a
      weak vertical update) and the barometer (vertical)
    * height above ground: rangefinder through an alpha-beta tracker
    """

    name = "ins"

    def __init__(self, config: DroneConfig) -> None:
        self.config = config
        env = config.environment
        field = env.magnetic_field_ut
        self.attitude = MahonyFilter(declination=math.atan2(field[1], field[0]))
        self.axes = [KinematicKalman(0.6), KinematicKalman(0.6), KinematicKalman(0.8)]
        self.range_filter = AlphaBetaFilter(0.6, 0.1)
        self.home: tuple[float, float, float] | None = None
        self.baro_offset: float | None = None
        self.last_gps_time: float | None = None
        self.gps_timeout = config.safety.gps_timeout_s
        self.gps_rejections = 0
        self.last = NavState(0.0, Pose(), Velocity())
        self.linear_accel = np.zeros(3)
        self._last_gps_velocity: tuple[float, np.ndarray] | None = None

    def reset(self) -> None:
        self.attitude.initialized = False
        for axis in self.axes:
            axis.reset()
        self.range_filter.reset()
        self.baro_offset = None

    def set_home(self, lat: float, lon: float, alt: float) -> None:
        self.home = (lat, lon, alt)

    def _world_accel(self, accel_body: np.ndarray) -> np.ndarray:
        return self.attitude.rotation() @ accel_body + np.array([0.0, 0.0, GRAVITY])

    def update(self, sensors: SensorSnapshot, dt: float) -> NavState:
        t = sensors.timestamp
        imu = sensors.imu
        mag = sensors.mag.field_ut if sensors.mag else None
        if imu is None:
            self.last = NavState(t, self.last.pose, self.last.velocity, self.last.rates, self.last.altitude_agl, self.last.position_valid, False)
            return self.last
        if not self.attitude.initialized:
            self.attitude.initialize(imu.accel, mag)
        if self._last_gps_velocity is not None and t - self._last_gps_velocity[0] > 0.5:
            self.linear_accel = np.zeros(3)  # stale: never compensate with old data
            self._last_gps_velocity = None
        self.attitude.update(imu.gyro, imu.accel, mag, dt, self.linear_accel)
        accel = self._world_accel(imu.accel)
        for axis, a in zip(self.axes, accel):
            axis.predict(float(a), dt)
        if sensors.baro is not None:
            if self.baro_offset is None:
                self.baro_offset = sensors.baro.altitude_m + self.axes[2].position
            self.axes[2].update_position(-(sensors.baro.altitude_m - self.baro_offset), 0.15, gate=5.0)
        self._fuse_gps(sensors)
        if self.last_gps_time is not None and t - self.last_gps_time > self.gps_timeout:
            self._fuse_drag(imu.accel)
        agl = None
        if sensors.rangefinder is not None and sensors.rangefinder.range_m is not None:
            roll, pitch, _ = self.attitude.euler()
            vertical = sensors.rangefinder.range_m * math.cos(roll) * math.cos(pitch)
            agl = self.range_filter.update(vertical, dt)
        else:
            self.range_filter.reset()
        roll, pitch, yaw = self.attitude.euler()
        n, e, d = (axis.position for axis in self.axes)
        rates = imu.gyro - self.attitude.bias
        position_valid = self.last_gps_time is not None and t - self.last_gps_time < self.gps_timeout
        self.last = NavState(
            t,
            Pose(n, e, d, roll, pitch, yaw),
            Velocity(*(axis.velocity for axis in self.axes)),
            BodyRates(*(float(r) for r in rates)),
            agl,
            position_valid,
            True,
        )
        return self.last

    def _fuse_gps(self, sensors: SensorSnapshot) -> None:
        gps = sensors.gps
        if gps is None or not gps.usable:
            return
        if self.home is None:
            self.home = (gps.latitude, gps.longitude, gps.altitude_m)
        n, e, d = geodetic_to_ned(gps.latitude, gps.longitude, gps.altitude_m, self.home)
        std = max(0.5, 0.6 * gps.hdop)
        accepted = self.axes[0].update_position(n, std, gate=6.0) & self.axes[1].update_position(e, std, gate=6.0)
        if not accepted:
            self.gps_rejections += 1
            if self.gps_rejections < 10:
                return
            self.axes[0].reset(n, self.axes[0].velocity)
            self.axes[1].reset(e, self.axes[1].velocity)
        self.gps_rejections = 0
        self.axes[2].update_position(d, 3.0, gate=5.0)
        if gps.speed_mps is not None and gps.course_rad is not None:
            vn, ve = gps.speed_mps * math.cos(gps.course_rad), gps.speed_mps * math.sin(gps.course_rad)
            self.axes[0].update_velocity(vn, 0.2)
            self.axes[1].update_velocity(ve, 0.2)
            self._track_acceleration(sensors.timestamp, np.array([vn, ve, self.axes[2].velocity]))
        self.last_gps_time = sensors.timestamp


    def _fuse_drag(self, accel_body: np.ndarray) -> None:
        """Velocity from rotor/body drag while GPS is unavailable.

        On a multirotor the accelerometer's body x/y readings are dominated by
        aerodynamic drag, which is roughly proportional to air-relative
        velocity.  Inverting the linear drag model bounds velocity drift; it
        measures air speed, so a steady wind shows up as a velocity error.
        """
        drag = np.asarray(self.config.airframe.linear_drag, dtype=float)
        mass = self.config.airframe.mass_kg
        v_body = np.array([-mass * accel_body[0] / drag[0], -mass * accel_body[1] / drag[1], 0.0])
        _, _, yaw = self.attitude.euler()
        c, s = math.cos(yaw), math.sin(yaw)
        self.axes[0].update_velocity(c * v_body[0] - s * v_body[1], 1.5)
        self.axes[1].update_velocity(s * v_body[0] + c * v_body[1], 1.5)

    def _track_acceleration(self, t: float, velocity: np.ndarray) -> None:
        """Differentiate GPS velocity for the attitude filter's acceleration compensation."""
        if self._last_gps_velocity is not None:
            t0, v0 = self._last_gps_velocity
            if t > t0:
                raw = (velocity - v0) / (t - t0)
                self.linear_accel = 0.5 * self.linear_accel + 0.5 * raw
        self._last_gps_velocity = (t, velocity)


class TruthEstimator(Estimator):
    """Reads the simulator state directly; for controller development and tests."""

    name = "truth"

    def __init__(self, world: "World") -> None:
        self.world = world

    def update(self, sensors: SensorSnapshot, dt: float) -> NavState:
        w = self.world
        rates = BodyRates(*(float(r) for r in w.state.omega))
        agl = w.height_agl()
        return NavState(w.time, w.true_pose(), w.true_velocity(), rates, agl)
