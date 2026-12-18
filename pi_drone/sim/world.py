"""Ground-truth world: vehicle physics, motors, battery, environment and ground contact."""

from __future__ import annotations

import math

import numpy as np

from pi_drone.config import DroneConfig
from pi_drone.hal.mock.bus import EscProfile, MockPwmController
from pi_drone.hal.mock.faults import FaultInjector
from pi_drone.mathutil import GRAVITY, quat_from_euler, quat_to_euler
from pi_drone.sim.dynamics import QuadrotorDynamics, RigidBodyState
from pi_drone.sim.environment import Environment
from pi_drone.sim.power import BatteryModel, MotorModel
from pi_drone.types import Pose, Velocity


class World:
    def __init__(self, config: DroneConfig | None = None, environment: Environment | None = None, faults: FaultInjector | None = None, initial_soc: float = 1.0) -> None:
        self.config = config or DroneConfig()
        self.environment = environment or Environment(self.config.environment)
        self.faults = faults or FaultInjector()
        self.dynamics = QuadrotorDynamics(self.config.airframe, self.config.motors)
        self.battery = BatteryModel(self.config.battery, initial_soc)
        self.motors = [MotorModel(m, self.battery.full_voltage) for m in self.config.motors]
        self.pwm = MockPwmController()
        self.esc = EscProfile()
        self.time = 0.0
        self.state = RigidBodyState()
        self.state.position[2] = self.environment.terrain.ground_z(0.0, 0.0)
        self.accel = np.zeros(3)
        self.on_ground = True
        self.crashed = False
        self.max_impact_speed = 0.0
        self.external_force = np.zeros(3)
        self._sea_level_density = 1.225

    def now(self) -> float:
        return self.time

    def place(self, x: float = 0.0, y: float = 0.0, altitude: float | None = None, yaw: float = 0.0) -> None:
        """Teleport the vehicle (test helper).  ``altitude`` is above home."""
        ground_z = self.environment.terrain.ground_z(x, y)
        z = ground_z if altitude is None else -altitude
        self.state = RigidBodyState(np.array([x, y, z]), np.zeros(3), quat_from_euler(0.0, 0.0, yaw), np.zeros(3))
        self.on_ground = z >= ground_z - 1e-6

    def _motor_throttles(self) -> list[float]:
        if not self.pwm.enabled:
            return [0.0] * len(self.motors)
        return [self.esc.to_throttle(self.pwm.pulse_us(m.config.channel)) for m in self.motors]

    def _apply_motor_faults(self) -> None:
        for motor in self.motors:
            name = motor.config.name
            motor.failed = self.faults.has(name, "dead", self.time)
            loss = self.faults.magnitude(name, "degraded", self.time)
            motor.efficiency = max(0.0, 1.0 - loss)

    def step(self, dt: float) -> None:
        self.environment.step(dt)
        self._apply_motor_faults()
        voltage = self.battery.voltage
        for motor, throttle in zip(self.motors, self._motor_throttles()):
            motor.step(throttle, voltage, dt)
        thrusts = np.array([m.thrust for m in self.motors])
        torques = np.array([m.torque for m in self.motors])
        current = self.config.battery.idle_current_a + sum(m.current(self.config.battery.motor_current_coeff) for m in self.motors)
        self.battery.step(current, dt)
        wind = self.environment.wind(self.state.position)
        density_ratio = self.environment.air_density(float(self.state.position[2])) / self._sea_level_density
        if self.on_ground and float(np.sum(thrusts)) < self.dynamics.mass * GRAVITY:
            self.accel = np.zeros(3)
            self.state.velocity[:] = 0.0
            self.state.omega[:] = 0.0
        else:
            self.state, self.accel = self.dynamics.step(self.state, thrusts, torques, wind, dt, density_ratio)
            self.on_ground = False
        self._ground_contact()
        self.time += dt

    def _ground_contact(self) -> None:
        x, y, z = self.state.position
        ground_z = self.environment.terrain.ground_z(float(x), float(y))
        if z < ground_z:
            return
        impact = float(self.state.velocity[2])
        if impact > 0.0:
            self.max_impact_speed = max(self.max_impact_speed, impact)
            if impact > self.config.airframe.max_crash_speed_mps:
                self.crashed = True
        _, _, yaw = quat_to_euler(self.state.quaternion)
        self.state.position[2] = ground_z
        self.state.velocity[:] = 0.0
        self.state.omega[:] = 0.0
        self.state.quaternion = quat_from_euler(0.0, 0.0, yaw)
        self.accel = np.zeros(3)
        self.on_ground = True

    def specific_force_body(self) -> np.ndarray:
        """What an ideal accelerometer measures: R^T (a - g)."""
        gravity = np.array([0.0, 0.0, GRAVITY])
        return self.state.rotation().T @ (self.accel - gravity)

    def true_pose(self) -> Pose:
        roll, pitch, yaw = self.state.euler()
        x, y, z = (float(v) for v in self.state.position)
        return Pose(x, y, z, roll, pitch, yaw)

    def true_velocity(self) -> Velocity:
        vn, ve, vd = (float(v) for v in self.state.velocity)
        return Velocity(vn, ve, vd)

    def height_agl(self) -> float:
        x, y, z = (float(v) for v in self.state.position)
        return self.environment.terrain.ground_z(x, y) - z

    def tilt(self) -> float:
        roll, pitch, _ = self.state.euler()
        return math.acos(max(-1.0, min(1.0, math.cos(roll) * math.cos(pitch))))

    def total_thrust(self) -> float:
        return float(sum(m.thrust for m in self.motors))
