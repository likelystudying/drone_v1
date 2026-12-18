"""Shared data types passed between subsystems.

Frames: world is local NED (x north, y east, z down) with the origin at the
home position on the ground; body is FRD (x forward, y right, z down).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

import numpy as np


class FlightMode(enum.Enum):
    BOOT = "boot"
    IDLE = "idle"
    ARMED = "armed"
    MISSION = "mission"
    MANUAL = "manual"
    HOLD = "hold"
    RTL = "rtl"
    LAND = "land"
    ABORT = "abort"
    SHUTDOWN = "shutdown"


class Severity(enum.IntEnum):
    INFO = 0
    WARNING = 1
    CRITICAL = 2
    FATAL = 3


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0

    @property
    def altitude(self) -> float:
        return -self.z

    def position(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z])

    def attitude(self) -> np.ndarray:
        return np.array([self.roll, self.pitch, self.yaw])

    def copy(self) -> "Pose":
        return Pose(self.x, self.y, self.z, self.roll, self.pitch, self.yaw)


@dataclass
class Velocity:
    """Linear velocity in the world NED frame (m/s)."""

    vn: float = 0.0
    ve: float = 0.0
    vd: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.vn, self.ve, self.vd])

    @property
    def horizontal_speed(self) -> float:
        return float(np.hypot(self.vn, self.ve))


@dataclass
class BodyRates:
    p: float = 0.0
    q: float = 0.0
    r: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.p, self.q, self.r])


@dataclass
class ImuReading:
    timestamp: float
    accel: np.ndarray
    gyro: np.ndarray
    temperature: float = 25.0


@dataclass
class MagReading:
    timestamp: float
    field_ut: np.ndarray


@dataclass
class BaroReading:
    timestamp: float
    pressure_pa: float
    altitude_m: float
    temperature: float = 15.0


class GpsFix(enum.IntEnum):
    NONE = 0
    FIX_2D = 2
    FIX_3D = 3


@dataclass
class GpsReading:
    timestamp: float
    latitude: float
    longitude: float
    altitude_m: float
    fix: GpsFix = GpsFix.FIX_3D
    satellites: int = 10
    hdop: float = 0.9
    speed_mps: float | None = None
    course_rad: float | None = None

    @property
    def usable(self) -> bool:
        return self.fix >= GpsFix.FIX_3D and self.satellites >= 6


@dataclass
class BatteryReading:
    timestamp: float
    voltage: float
    current: float
    state_of_charge: float
    consumed_mah: float = 0.0


@dataclass
class RangeReading:
    timestamp: float
    range_m: float | None
    signal_quality: float = 1.0


@dataclass
class RcReading:
    timestamp: float
    channels: tuple[float, ...]
    link_ok: bool = True
    rssi: float = 1.0

    def channel(self, index: int, default: float = 0.0) -> float:
        return self.channels[index] if 0 <= index < len(self.channels) else default


@dataclass
class SensorSnapshot:
    """Everything the vehicle measured on a single tick."""

    timestamp: float
    imu: ImuReading | None = None
    mag: MagReading | None = None
    baro: BaroReading | None = None
    gps: GpsReading | None = None
    battery: BatteryReading | None = None
    rangefinder: RangeReading | None = None
    rc: RcReading | None = None
    extras: dict[str, Any] = field(default_factory=dict)


@dataclass
class NavState:
    timestamp: float
    pose: Pose
    velocity: Velocity
    rates: BodyRates = field(default_factory=BodyRates)
    altitude_agl: float | None = None
    position_valid: bool = True
    attitude_valid: bool = True

    @property
    def altitude(self) -> float:
        return -self.pose.z


@dataclass
class Setpoint:
    """Motion request produced by autonomy and consumed by the position controller.

    ``position`` is NED (z negative above home).  When ``position`` is None the
    controller tracks ``velocity`` alone; when both are set velocity acts as
    feed-forward.  ``yaw`` holds a heading, ``yaw_rate`` spins at a fixed rate.
    """

    position: tuple[float, float, float] | None = None
    velocity: tuple[float, float, float] | None = None
    yaw: float | None = None
    yaw_rate: float | None = None
    idle: bool = False

    @classmethod
    def hold_at(cls, x: float, y: float, z: float, yaw: float | None = None) -> "Setpoint":
        return cls(position=(x, y, z), yaw=yaw)

    @classmethod
    def idle_motors(cls) -> "Setpoint":
        return cls(idle=True)


@dataclass
class AttitudeTarget:
    roll: float
    pitch: float
    yaw: float
    thrust_n: float
    yaw_rate_ff: float = 0.0


@dataclass
class Event:
    timestamp: float
    source: str
    message: str
    severity: Severity = Severity.INFO
    data: dict[str, Any] = field(default_factory=dict)
