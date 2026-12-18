"""PID controller with anti-windup, derivative filtering and output limits."""

from __future__ import annotations

from dataclasses import dataclass, field

from pi_drone.mathutil import clamp, wrap_angle


@dataclass
class PIDGains:
    kp: float = 0.0
    ki: float = 0.0
    kd: float = 0.0

    def scaled(self, factor: float) -> "PIDGains":
        return PIDGains(self.kp * factor, self.ki * factor, self.kd * factor)


@dataclass
class PID:
    gains: PIDGains
    output_limit: float = float("inf")
    integral_limit: float = float("inf")
    derivative_alpha: float = 1.0
    angular: bool = False
    integral: float = field(default=0.0, init=False)
    _prev_error: float | None = field(default=None, init=False)
    _prev_measurement: float | None = field(default=None, init=False)
    _d_filtered: float = field(default=0.0, init=False)
    last_output: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.output_limit <= 0:
            raise ValueError("output_limit must be positive")
        if not 0.0 < self.derivative_alpha <= 1.0:
            raise ValueError("derivative_alpha must be in (0, 1]")

    def reset(self) -> None:
        self.integral = 0.0
        self._prev_error = None
        self._prev_measurement = None
        self._d_filtered = 0.0
        self.last_output = 0.0

    def error(self, setpoint: float, measurement: float) -> float:
        diff = setpoint - measurement
        return wrap_angle(diff) if self.angular else diff

    def update(self, setpoint: float, measurement: float, dt: float, measurement_rate: float | None = None) -> float:
        if dt <= 0:
            return self.last_output
        err = self.error(setpoint, measurement)
        p = self.gains.kp * err
        if measurement_rate is not None:
            raw_d = -measurement_rate
        elif self._prev_measurement is None:
            raw_d = 0.0
        else:
            delta = measurement - self._prev_measurement
            if self.angular:
                delta = wrap_angle(delta)
            raw_d = -delta / dt
        self._d_filtered = self.derivative_alpha * raw_d + (1.0 - self.derivative_alpha) * self._d_filtered
        d = self.gains.kd * self._d_filtered
        candidate_integral = clamp(self.integral + err * dt, -self.integral_limit, self.integral_limit)
        i = self.gains.ki * candidate_integral
        unsat = p + i + d
        out = clamp(unsat, -self.output_limit, self.output_limit)
        saturated = out != unsat
        if not saturated or (unsat > 0) != (err > 0):
            self.integral = candidate_integral
        self._prev_error = err
        self._prev_measurement = measurement
        self.last_output = out
        return out
