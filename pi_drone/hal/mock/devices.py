"""Simulated devices that sample the ground-truth ``World``."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from pi_drone.config import SensorNoiseConfig
from pi_drone.hal import nmea
from pi_drone.hal.interfaces import (
    Barometer,
    BatteryMonitor,
    DeviceError,
    GpsReceiver,
    Imu,
    Magnetometer,
    Motor,
    Rangefinder,
    RcReceiver,
)
from pi_drone.hal.mock.faults import FaultInjector
from pi_drone.mathutil import clamp, isa_altitude, ned_to_geodetic
if TYPE_CHECKING:
    from pi_drone.sim.world import World

from pi_drone.types import BaroReading, BatteryReading, GpsFix, GpsReading, ImuReading, MagReading, RangeReading, RcReading


class _Faulty:
    """Mixin providing common fault behaviour for mock sensors."""

    world: World
    faults: FaultInjector
    rng: np.random.Generator
    name: str

    def _check_dropout(self) -> None:
        t = self.world.time
        if self.faults.has(self.name, "dropout", t) or self.faults.has(self.name, "dead", t):
            raise DeviceError(f"{self.name}: no response")

    def _extra_noise(self, shape: int | None = None) -> np.ndarray | float:
        std = self.faults.magnitude(self.name, "noise", self.world.time)
        if std <= 0:
            return np.zeros(shape) if shape else 0.0
        return self.rng.normal(0.0, std, shape) if shape else float(self.rng.normal(0.0, std))

    def _bias(self) -> float:
        return self.faults.magnitude(self.name, "bias", self.world.time)

    def _stuck(self) -> bool:
        return self.faults.has(self.name, "stuck", self.world.time)


class MockMotor(Motor):
    """ESC on a PCA9685 channel; the world reads the pulse width back."""

    def __init__(self, name: str, channel: int, world: World) -> None:
        super().__init__(name)
        self.channel = channel
        self.world = world
        self._throttle = 0.0

    def _open(self) -> None:
        self.world.pwm.enable()
        self.world.pwm.set_pulse_us(self.channel, self.world.esc.arm_us)

    def set_throttle(self, throttle: float) -> None:
        self.require_ready()
        self._throttle = clamp(throttle, 0.0, 1.0)
        self.world.pwm.set_pulse_us(self.channel, self.world.esc.to_pulse(self._throttle))

    @property
    def throttle(self) -> float:
        return self._throttle

    @property
    def rpm_feedback(self) -> float:
        """ESC telemetry: normalized speed of the matching simulated motor."""
        for motor in self.world.motors:
            if motor.config.channel == self.channel:
                return motor.speed
        return 0.0


class MockImu(Imu, _Faulty):
    def __init__(self, name: str, world: World, noise: SensorNoiseConfig, rng: np.random.Generator, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self.world = world
        self.noise = noise
        self.rng = rng
        self.faults = faults or FaultInjector()
        self.gyro_bias = np.zeros(3)
        self._last: ImuReading | None = None
        self._last_time = 0.0

    def read(self) -> ImuReading:
        self.require_ready()
        self._check_dropout()
        if self._stuck() and self._last is not None:
            return self._last
        t = self.world.time
        dt = max(t - self._last_time, 0.0)
        self._last_time = t
        self.gyro_bias += self.rng.normal(0.0, self.noise.gyro_bias_walk * math.sqrt(dt) if dt > 0 else 0.0, 3)
        accel = self.world.specific_force_body() + self.rng.normal(0.0, self.noise.accel_std, 3) + self._extra_noise(3)
        gyro = self.world.state.omega + self.gyro_bias + self.rng.normal(0.0, self.noise.gyro_std, 3) + self._bias()
        reading = ImuReading(t, accel, gyro, 25.0 + 0.002 * t)
        self._last = reading
        self.read_count += 1
        return reading


class MockMagnetometer(Magnetometer, _Faulty):
    def __init__(self, name: str, world: World, noise: SensorNoiseConfig, rng: np.random.Generator, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self.world = world
        self.noise = noise
        self.rng = rng
        self.faults = faults or FaultInjector()
        self.hard_iron = np.zeros(3)

    def read(self) -> MagReading:
        self.require_ready()
        self._check_dropout()
        body = self.world.state.rotation().T @ self.world.environment.magnetic_field()
        body = body + self.hard_iron + self.rng.normal(0.0, self.noise.mag_std_ut, 3) + self._bias()
        self.read_count += 1
        return MagReading(self.world.time, body)


class MockBarometer(Barometer, _Faulty):
    """BMP388-style pressure sensor reporting pressure altitude."""

    def __init__(self, name: str, world: World, noise: SensorNoiseConfig, rng: np.random.Generator, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self.world = world
        self.noise = noise
        self.rng = rng
        self.faults = faults or FaultInjector()
        self._last: BaroReading | None = None

    def read(self) -> BaroReading:
        self.require_ready()
        self._check_dropout()
        if self._stuck() and self._last is not None:
            return self._last
        env = self.world.environment
        z = float(self.world.state.position[2])
        drift = self.noise.baro_drift_pa_per_s * self.world.time
        pressure = env.pressure(z) + drift + self.rng.normal(0.0, self.noise.baro_std_pa) + self._bias() + float(self._extra_noise())
        altitude = isa_altitude(pressure, env.config.sea_level_pressure_pa)
        reading = BaroReading(self.world.time, pressure, altitude, env.temperature_c(z))
        self._last = reading
        self.read_count += 1
        return reading


class MockGps(GpsReceiver, _Faulty):
    """u-blox style receiver that emits NMEA at ``gps_rate_hz``.

    Position error is a first-order Gauss-Markov process, so consecutive
    fixes are correlated like a real receiver.
    """

    def __init__(self, name: str, world: World, noise: SensorNoiseConfig, rng: np.random.Generator, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self.world = world
        self.noise = noise
        self.rng = rng
        self.faults = faults or FaultInjector()
        self.period = 1.0 / noise.gps_rate_hz
        self._next_fix = 0.0
        self._error = np.zeros(3)
        self.satellites = 14
        self.sentences: list[str] = []

    def _update_error(self, dt: float) -> None:
        tau = max(self.noise.gps_drift_tau_s, 1e-3)
        decay = math.exp(-dt / tau)
        std = np.array([self.noise.gps_horizontal_std_m, self.noise.gps_horizontal_std_m, self.noise.gps_vertical_std_m])
        self._error = decay * self._error + std * math.sqrt(1 - decay * decay) * self.rng.standard_normal(3)

    def emit(self) -> list[str]:
        """Produce the NMEA sentences for the current true state."""
        w = self.world
        t = w.time
        n, e, d = (float(v) for v in w.state.position + self._error)
        n += self.faults.magnitude(self.name, "jump", t)
        lat, lon, alt = ned_to_geodetic(n, e, d, w.environment.home)
        vn, ve = float(w.state.velocity[0]), float(w.state.velocity[1])
        fix = nmea.GpsFix.FIX_3D if self.satellites >= 4 else nmea.GpsFix.NONE
        hdop = 0.8 if self.satellites >= 10 else 2.5
        return [
            nmea.encode_gga(t, lat, lon, alt, fix, self.satellites, hdop),
            nmea.encode_rmc(t, lat, lon, math.hypot(vn, ve), math.atan2(ve, vn), fix is not nmea.GpsFix.NONE),
        ]

    def read(self) -> GpsReading | None:
        self.require_ready()
        self._check_dropout()
        t = self.world.time
        if t + 1e-9 < self._next_fix:
            return None
        self._next_fix = t + self.period
        self._update_error(self.period)
        sentences = self.emit()
        self.sentences = sentences
        reading = parse_sentences(sentences, t)
        self.read_count += 1
        return reading


def parse_sentences(sentences: list[str], timestamp: float) -> GpsReading | None:
    gga: nmea.GgaFix | None = None
    rmc: nmea.RmcFix | None = None
    for sentence in sentences:
        parsed = nmea.parse(sentence)
        if isinstance(parsed, nmea.GgaFix):
            gga = parsed
        else:
            rmc = parsed
    if gga is None:
        return None
    if gga.quality == 0:
        return GpsReading(timestamp, math.nan, math.nan, math.nan, GpsFix.NONE, gga.satellites, gga.hdop)
    speed = rmc.speed_mps if rmc and rmc.valid else None
    course = rmc.course_rad if rmc and rmc.valid else None
    return GpsReading(timestamp, gga.latitude, gga.longitude, gga.altitude_m, GpsFix.FIX_3D, gga.satellites, gga.hdop, speed, course)


class MockBatteryMonitor(BatteryMonitor, _Faulty):
    """INA226-style power monitor on the battery lead."""

    def __init__(self, name: str, world: World, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self.world = world
        self.faults = faults or FaultInjector()
        self.rng = np.random.default_rng(0)

    def read(self) -> BatteryReading:
        self.require_ready()
        self._check_dropout()
        b = self.world.battery
        self.read_count += 1
        return BatteryReading(self.world.time, b.voltage + self._bias(), b.current, b.soc, b.consumed_mah)


class MockRangefinder(Rangefinder, _Faulty):
    """Downward lidar (TFmini-style).  Returns None out of range or when tilted too far."""

    MAX_TILT = math.radians(35.0)

    def __init__(self, name: str, world: World, noise: SensorNoiseConfig, rng: np.random.Generator, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self.world = world
        self.noise = noise
        self.rng = rng
        self.faults = faults or FaultInjector()

    def read(self) -> RangeReading:
        self.require_ready()
        self._check_dropout()
        t = self.world.time
        tilt = self.world.tilt()
        self.read_count += 1
        if tilt > self.MAX_TILT:
            return RangeReading(t, None, 0.0)
        slant = self.world.height_agl() / max(math.cos(tilt), 1e-3)
        if slant > self.noise.range_max_m:
            return RangeReading(t, None, 0.0)
        measured = max(0.0, slant + self.rng.normal(0.0, self.noise.range_std_m) + self._bias())
        return RangeReading(t, measured, 1.0)


class MockRcReceiver(RcReceiver, _Faulty):
    """SBUS receiver.  Sticks are set by the test or scenario; ``dropout`` loses the link."""

    CHANNELS = 8

    def __init__(self, name: str, world: World, faults: FaultInjector | None = None) -> None:
        super().__init__(name)
        self.world = world
        self.faults = faults or FaultInjector()
        self.sticks = [0.0] * self.CHANNELS
        self.rng = np.random.default_rng(0)

    def set_sticks(self, roll: float = 0.0, pitch: float = 0.0, throttle: float = 0.0, yaw: float = 0.0) -> None:
        self.sticks[0:4] = [clamp(v, -1.0, 1.0) for v in (roll, pitch, throttle, yaw)]

    def set_channel(self, index: int, value: float) -> None:
        self.sticks[index] = clamp(value, -1.0, 1.0)

    def read(self) -> RcReading:
        self.require_ready()
        t = self.world.time
        self.read_count += 1
        if self.faults.has(self.name, "dropout", t) or self.faults.has(self.name, "dead", t):
            return RcReading(t, tuple([0.0] * self.CHANNELS), link_ok=False, rssi=0.0)
        return RcReading(t, tuple(self.sticks), True, 0.95)
