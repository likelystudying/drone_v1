"""Vehicle configuration loaded from JSON with typed defaults."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


@dataclass
class MotorConfig:
    """One motor/propeller pair.

    ``position`` is in the body frame (m).  ``spin`` is +1 for a propeller
    turning counter-clockwise seen from above, -1 for clockwise.
    """

    name: str
    channel: int
    position: tuple[float, float, float]
    spin: int
    max_thrust_n: float = 8.0
    time_constant_s: float = 0.03
    torque_coefficient: float = 0.016


@dataclass
class AirframeConfig:
    mass_kg: float = 1.2
    inertia: tuple[float, float, float] = (0.011, 0.011, 0.021)
    linear_drag: tuple[float, float, float] = (0.25, 0.25, 0.35)
    quadratic_drag: tuple[float, float, float] = (0.05, 0.05, 0.08)
    angular_damping: tuple[float, float, float] = (0.002, 0.002, 0.004)
    max_crash_speed_mps: float = 3.0


@dataclass
class BatteryConfig:
    cells: int = 4
    capacity_mah: float = 5000.0
    cell_full_v: float = 4.2
    cell_empty_v: float = 3.3
    internal_resistance_ohm: float = 0.025
    idle_current_a: float = 0.6
    motor_current_coeff: float = 0.7


@dataclass
class ControlConfig:
    rate_hz: float = 100.0
    pos_kp_xy: float = 1.0
    pos_kp_z: float = 1.2
    vel_kp_xy: float = 2.0
    vel_ki_xy: float = 0.3
    vel_kd_xy: float = 0.05
    vel_kp_z: float = 3.0
    vel_ki_z: float = 1.0
    att_kp_rp: float = 5.0
    att_kp_yaw: float = 2.5
    rate_kp_rp: float = 18.0
    rate_ki_rp: float = 2.0
    rate_kd_rp: float = 0.2
    rate_kp_yaw: float = 8.0
    rate_ki_yaw: float = 1.0
    max_speed_xy: float = 8.0
    max_speed_up: float = 3.0
    max_speed_down: float = 1.5
    max_accel_xy: float = 4.0
    max_tilt_rad: float = 0.6
    max_rate_rp: float = 3.5
    max_rate_yaw: float = 1.5
    idle_throttle: float = 0.08


@dataclass
class SafetyConfig:
    max_altitude_m: float = 120.0
    geofence_radius_m: float = 300.0
    battery_rtl_soc: float = 0.25
    battery_land_soc: float = 0.12
    gps_timeout_s: float = 2.0
    rc_timeout_s: float = 1.0
    rc_required: bool = False
    watchdog_timeout_s: float = 0.5
    max_mission_time_s: float = 1200.0
    kill_tilt_rad: float = 1.2
    rtl_altitude_m: float = 15.0
    auto_disarm_s: float = 2.0
    land_speed_mps: float = 0.7


@dataclass
class EnvironmentConfig:
    home_lat: float = 47.3977
    home_lon: float = 8.5456
    home_alt_m: float = 488.0
    wind_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gust_std_mps: float = 0.0
    gust_time_constant_s: float = 2.0
    magnetic_field_ut: tuple[float, float, float] = (21.5, 1.5, 43.0)
    sea_level_pressure_pa: float = 101_325.0
    seed: int | None = 1


@dataclass
class SensorNoiseConfig:
    accel_std: float = 0.05
    gyro_std: float = 0.003
    gyro_bias_walk: float = 2e-5
    mag_std_ut: float = 0.3
    baro_std_pa: float = 1.2
    baro_drift_pa_per_s: float = 0.0
    gps_horizontal_std_m: float = 0.4
    gps_vertical_std_m: float = 0.8
    gps_drift_tau_s: float = 30.0
    gps_rate_hz: float = 5.0
    range_std_m: float = 0.02
    range_max_m: float = 12.0


def default_motors() -> list[MotorConfig]:
    """Quad X layout, PX4 motor numbering."""
    arm = 0.16 / math.sqrt(2.0)
    return [
        MotorConfig("front_right", 0, (arm, arm, 0.0), 1),
        MotorConfig("rear_left", 1, (-arm, -arm, 0.0), 1),
        MotorConfig("front_left", 2, (arm, -arm, 0.0), -1),
        MotorConfig("rear_right", 3, (-arm, arm, 0.0), -1),
    ]


@dataclass
class DroneConfig:
    name: str = "pi-drone"
    airframe: AirframeConfig = field(default_factory=AirframeConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    noise: SensorNoiseConfig = field(default_factory=SensorNoiseConfig)
    motors: list[MotorConfig] = field(default_factory=default_motors)
    sim_dt: float = 0.005

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @property
    def hover_thrust_n(self) -> float:
        return self.airframe.mass_kg * 9.80665

    @property
    def max_total_thrust_n(self) -> float:
        return sum(m.max_thrust_n for m in self.motors)


class ConfigError(ValueError):
    pass


_NESTED: dict[tuple[str, str], type] = {
    ("DroneConfig", "airframe"): AirframeConfig,
    ("DroneConfig", "battery"): BatteryConfig,
    ("DroneConfig", "control"): ControlConfig,
    ("DroneConfig", "safety"): SafetyConfig,
    ("DroneConfig", "environment"): EnvironmentConfig,
    ("DroneConfig", "noise"): SensorNoiseConfig,
}


def _coerce(cls: type, data: Any) -> Any:
    if not is_dataclass(cls):
        return data
    if not isinstance(data, dict):
        raise ConfigError(f"expected mapping for {cls.__name__}, got {type(data).__name__}")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        target = _NESTED.get((cls.__name__, name))
        if target is not None:
            kwargs[name] = _coerce(target, value)
        elif name == "motors":
            kwargs[name] = [_coerce(MotorConfig, item) for item in value]
        elif isinstance(value, list):
            kwargs[name] = tuple(value)
        else:
            kwargs[name] = value
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ConfigError(str(exc)) from exc


def validate(config: DroneConfig) -> list[str]:
    problems: list[str] = []
    if config.sim_dt <= 0:
        problems.append("sim_dt must be positive")
    if config.control.rate_hz <= 0:
        problems.append("control.rate_hz must be positive")
    if config.sim_dt > 0 and config.control.rate_hz > 1.0 / config.sim_dt + 1e-9:
        problems.append("control.rate_hz cannot exceed physics rate")
    if config.airframe.mass_kg <= 0:
        problems.append("airframe.mass_kg must be positive")
    if any(i <= 0 for i in config.airframe.inertia):
        problems.append("airframe.inertia must be positive")
    if len(config.motors) < 4:
        problems.append("at least four motors are required")
    channels = [m.channel for m in config.motors]
    if len(channels) != len(set(channels)):
        problems.append("motor channels must be unique")
    names = [m.name for m in config.motors]
    if len(names) != len(set(names)):
        problems.append("motor names must be unique")
    if any(m.spin not in (-1, 1) for m in config.motors):
        problems.append("motor spin must be +1 or -1")
    if config.motors and sum(m.spin for m in config.motors) != 0:
        problems.append("motor spins must cancel (equal CW and CCW)")
    if config.motors and config.max_total_thrust_n < 1.4 * config.hover_thrust_n:
        problems.append("thrust-to-weight ratio below 1.4")
    s = config.safety
    if not 0 < s.battery_land_soc < s.battery_rtl_soc < 1:
        problems.append("battery thresholds must satisfy 0 < land < rtl < 1")
    if s.rtl_altitude_m > s.max_altitude_m:
        problems.append("rtl_altitude_m exceeds max_altitude_m")
    if not 0 < config.control.max_tilt_rad < s.kill_tilt_rad:
        problems.append("max_tilt_rad must be positive and below kill_tilt_rad")
    return problems


def from_dict(data: dict[str, Any]) -> DroneConfig:
    config = _coerce(DroneConfig, data)
    problems = validate(config)
    if problems:
        raise ConfigError("; ".join(problems))
    return config


def load(path: str | Path) -> DroneConfig:
    return from_dict(json.loads(Path(path).read_text()))
