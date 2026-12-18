"""Motor and battery physics."""

from __future__ import annotations

import math

from pi_drone.config import BatteryConfig, MotorConfig
from pi_drone.mathutil import clamp


class MotorModel:
    """Brushless motor with first-order speed response.

    Speed is normalized to [0, 1] of the no-load maximum; thrust scales with
    speed squared and with the square of the supply voltage ratio.
    """

    def __init__(self, config: MotorConfig, nominal_voltage: float) -> None:
        self.config = config
        self.nominal_voltage = nominal_voltage
        self.speed = 0.0
        self.throttle = 0.0
        self.efficiency = 1.0
        self.failed = False

    def step(self, throttle: float, voltage: float, dt: float) -> None:
        self.throttle = clamp(throttle, 0.0, 1.0)
        target = 0.0 if self.failed else self.throttle * clamp(voltage / self.nominal_voltage, 0.0, 1.2)
        alpha = 1.0 - math.exp(-dt / self.config.time_constant_s)
        self.speed += alpha * (target - self.speed)

    @property
    def thrust(self) -> float:
        if self.failed:
            return 0.0
        return self.config.max_thrust_n * self.efficiency * self.speed**2

    @property
    def torque(self) -> float:
        """Reaction torque about body z (N m)."""
        return self.config.spin * self.config.torque_coefficient * self.thrust

    def current(self, coeff: float) -> float:
        """Electrical current drawn, from momentum theory (P ~ T^1.5)."""
        return coeff * self.thrust**1.5 if self.thrust > 0 else 0.0

    def reset(self) -> None:
        self.speed = 0.0
        self.throttle = 0.0


def open_circuit_voltage(cell_soc: float, full: float, empty: float) -> float:
    """Approximate LiPo discharge curve: steep at both ends, flat in the middle."""
    soc = clamp(cell_soc, 0.0, 1.0)
    shape = 0.15 * math.tanh(25.0 * (soc - 0.04)) + 0.65 * soc + 0.2 * soc**4
    return empty + (full - empty) * clamp(shape / 1.0, 0.0, 1.0)


class BatteryModel:
    def __init__(self, config: BatteryConfig, initial_soc: float = 1.0) -> None:
        if not 0.0 <= initial_soc <= 1.0:
            raise ValueError("initial_soc must be in [0, 1]")
        self.config = config
        self.soc = initial_soc
        self.current = 0.0
        self.consumed_mah = 0.0

    @property
    def open_circuit(self) -> float:
        c = self.config
        return c.cells * open_circuit_voltage(self.soc, c.cell_full_v, c.cell_empty_v)

    @property
    def voltage(self) -> float:
        return max(0.0, self.open_circuit - self.current * self.config.internal_resistance_ohm)

    @property
    def full_voltage(self) -> float:
        return self.config.cells * self.config.cell_full_v

    def step(self, current_a: float, dt: float) -> None:
        self.current = max(0.0, current_a)
        used_mah = self.current * dt / 3.6
        self.consumed_mah += used_mah
        self.soc = max(0.0, self.soc - used_mah / self.config.capacity_mah)

    @property
    def depleted(self) -> bool:
        return self.soc <= 0.0
