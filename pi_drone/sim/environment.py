"""Atmosphere, wind and terrain around the flying site."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from pi_drone.config import EnvironmentConfig
from pi_drone.mathutil import isa_density, isa_pressure, isa_temperature_c


@dataclass
class Hill:
    """Gaussian bump: ``height * exp(-r^2 / (2 sigma^2))``."""

    north: float
    east: float
    height_m: float
    sigma_m: float

    def height_at(self, x: float, y: float) -> float:
        r2 = (x - self.north) ** 2 + (y - self.east) ** 2
        return self.height_m * math.exp(-r2 / (2.0 * self.sigma_m**2))


@dataclass
class Terrain:
    """Ground height above home (m) as a function of NED position."""

    base_height_m: float = 0.0
    slope: tuple[float, float] = (0.0, 0.0)
    hills: list[Hill] = field(default_factory=list)

    def height(self, x: float, y: float) -> float:
        h = self.base_height_m + self.slope[0] * x + self.slope[1] * y
        return h + sum(hill.height_at(x, y) for hill in self.hills)

    def ground_z(self, x: float, y: float) -> float:
        """Ground position on the NED z axis (negative above home)."""
        return -self.height(x, y)


class Environment:
    def __init__(self, config: EnvironmentConfig | None = None, terrain: Terrain | None = None) -> None:
        self.config = config or EnvironmentConfig()
        self.terrain = terrain or Terrain()
        self.rng = np.random.default_rng(self.config.seed)
        self._gust = np.zeros(3)
        self.time = 0.0
        self.wind_override: np.ndarray | None = None

    @property
    def home(self) -> tuple[float, float, float]:
        c = self.config
        return c.home_lat, c.home_lon, c.home_alt_m

    def step(self, dt: float) -> None:
        """Advance gusts as a first-order Gauss-Markov process per axis."""
        self.time += dt
        std = self.config.gust_std_mps
        if std <= 0.0:
            return
        tau = max(self.config.gust_time_constant_s, 1e-3)
        decay = math.exp(-dt / tau)
        drive = std * math.sqrt(1.0 - decay * decay)
        self._gust = decay * self._gust + drive * self.rng.standard_normal(3) * np.array([1.0, 1.0, 0.3])

    def wind(self, position: np.ndarray | None = None) -> np.ndarray:
        if self.wind_override is not None:
            return self.wind_override.copy()
        return np.asarray(self.config.wind_ned, dtype=float) + self._gust

    def set_wind(self, ned: tuple[float, float, float] | None) -> None:
        self.wind_override = None if ned is None else np.asarray(ned, dtype=float)

    def altitude_msl(self, z: float) -> float:
        return self.config.home_alt_m - z

    def pressure(self, z: float) -> float:
        return isa_pressure(self.altitude_msl(z), self.config.sea_level_pressure_pa)

    def air_density(self, z: float) -> float:
        return isa_density(self.altitude_msl(z))

    def temperature_c(self, z: float) -> float:
        return isa_temperature_c(self.altitude_msl(z))

    def magnetic_field(self) -> np.ndarray:
        return np.asarray(self.config.magnetic_field_ut, dtype=float)

    def magnetic_declination(self) -> float:
        field = self.magnetic_field()
        return math.atan2(field[1], field[0])
