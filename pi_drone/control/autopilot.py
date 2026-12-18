"""Cascaded flight controller: position -> velocity -> attitude -> rate -> mixer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pi_drone.config import DroneConfig
from pi_drone.control.attitude import AttitudeController, RateController
from pi_drone.control.mixer import Mixer, MixerOutput
from pi_drone.control.position import PositionController
from pi_drone.mathutil import wrap_angle
from pi_drone.types import AttitudeTarget, NavState, Setpoint


@dataclass
class ControlOutput:
    attitude: AttitudeTarget
    rate_setpoint: np.ndarray
    torque: np.ndarray
    mixer: MixerOutput

    @property
    def throttles(self) -> list[float]:
        return self.mixer.throttles


class Autopilot:
    def __init__(self, config: DroneConfig) -> None:
        self.config = config
        c = config.control
        self.position = PositionController(c, config.airframe.mass_kg, config.max_total_thrust_n)
        self.attitude = AttitudeController(c)
        self.rate = RateController(c, config.airframe)
        self.mixer = Mixer(config.motors, c.idle_throttle)
        self.yaw_hold: float | None = None
        self.last: ControlOutput | None = None

    def reset(self) -> None:
        self.position.reset()
        self.rate.reset()
        self.yaw_hold = None

    def _yaw_target(self, setpoint: Setpoint, nav: NavState, dt: float) -> tuple[float, float]:
        if setpoint.yaw is not None:
            self.yaw_hold = setpoint.yaw
            return setpoint.yaw, 0.0
        if self.yaw_hold is None:
            self.yaw_hold = nav.pose.yaw
        if setpoint.yaw_rate is not None:
            self.yaw_hold = wrap_angle(self.yaw_hold + setpoint.yaw_rate * dt)
            return self.yaw_hold, setpoint.yaw_rate
        return self.yaw_hold, 0.0

    def idle(self) -> ControlOutput:
        """Spin motors at idle on the ground without closing any loop."""
        self.reset()
        n = len(self.mixer.motors)
        mixer = MixerOutput(np.zeros(n), [self.mixer.idle_throttle] * n, False, False)
        output = ControlOutput(AttitudeTarget(0.0, 0.0, 0.0, 0.0), np.zeros(3), np.zeros(3), mixer)
        self.last = output
        return output

    def compute(self, setpoint: Setpoint, nav: NavState, dt: float) -> ControlOutput:
        if setpoint.idle:
            return self.idle()
        yaw, yaw_rate_ff = self._yaw_target(setpoint, nav, dt)
        target = self.position.compute(setpoint, nav, yaw, dt)
        target.yaw_rate_ff = yaw_rate_ff
        return self.compute_attitude(target, nav, dt)

    def compute_attitude(self, target: AttitudeTarget, nav: NavState, dt: float) -> ControlOutput:
        rate_sp = self.attitude.compute(target, nav)
        torque = self.rate.compute(rate_sp, nav.rates.as_array(), dt)
        mixed = self.mixer.mix(target.thrust_n, torque)
        output = ControlOutput(target, rate_sp, torque, mixed)
        self.last = output
        return output
