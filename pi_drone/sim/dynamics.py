"""Six degree-of-freedom quadrotor rigid-body dynamics.

State: position p and velocity v in world NED, attitude quaternion q
(body -> world) and body angular rate w.  Forces: gravity, rotor thrust along
-z body, aerodynamic drag on the air-relative velocity.  Torques: rotor thrust
moments, rotor reaction torques, gyroscopic coupling and rotational damping.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pi_drone.config import AirframeConfig, MotorConfig
from pi_drone.mathutil import GRAVITY, quat_derivative, quat_normalize, quat_to_euler, quat_to_rot


@dataclass
class RigidBodyState:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    quaternion: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    omega: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def to_vector(self) -> np.ndarray:
        return np.concatenate([self.position, self.velocity, self.quaternion, self.omega])

    @classmethod
    def from_vector(cls, x: np.ndarray) -> "RigidBodyState":
        return cls(x[0:3].copy(), x[3:6].copy(), quat_normalize(x[6:10]), x[10:13].copy())

    def euler(self) -> tuple[float, float, float]:
        return quat_to_euler(self.quaternion)

    def rotation(self) -> np.ndarray:
        return quat_to_rot(self.quaternion)

    def copy(self) -> "RigidBodyState":
        return RigidBodyState(self.position.copy(), self.velocity.copy(), self.quaternion.copy(), self.omega.copy())


class QuadrotorDynamics:
    def __init__(self, airframe: AirframeConfig, motors: list[MotorConfig]) -> None:
        self.airframe = airframe
        self.mass = airframe.mass_kg
        self.inertia = np.diag(airframe.inertia)
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.linear_drag = np.asarray(airframe.linear_drag, dtype=float)
        self.quadratic_drag = np.asarray(airframe.quadratic_drag, dtype=float)
        self.angular_damping = np.asarray(airframe.angular_damping, dtype=float)
        self.motor_positions = np.array([m.position for m in motors], dtype=float)
        self.gravity = np.array([0.0, 0.0, GRAVITY])

    def body_wrench(self, thrusts: np.ndarray, torques: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Total rotor force and moment in the body frame."""
        force = np.array([0.0, 0.0, -float(np.sum(thrusts))])
        moment = np.zeros(3)
        for r, t in zip(self.motor_positions, thrusts):
            moment += np.cross(r, np.array([0.0, 0.0, -t]))
        moment[2] += float(np.sum(torques))
        return force, moment

    def drag_body(self, velocity_world: np.ndarray, wind: np.ndarray, rotation: np.ndarray, density_ratio: float = 1.0) -> np.ndarray:
        air_body = rotation.T @ (velocity_world - wind)
        drag = -(self.linear_drag * air_body + self.quadratic_drag * np.abs(air_body) * air_body)
        return density_ratio * drag

    def derivative(self, x: np.ndarray, thrusts: np.ndarray, torques: np.ndarray, wind: np.ndarray, density_ratio: float = 1.0, external_force: np.ndarray | None = None) -> np.ndarray:
        q = x[6:10]
        w = x[10:13]
        rotation = quat_to_rot(q)
        force_b, moment_b = self.body_wrench(thrusts, torques)
        force_b = force_b + self.drag_body(x[3:6], wind, rotation, density_ratio)
        accel = rotation @ force_b / self.mass + self.gravity
        if external_force is not None:
            accel = accel + external_force / self.mass
        moment_b = moment_b - self.angular_damping * w
        w_dot = self.inertia_inv @ (moment_b - np.cross(w, self.inertia @ w))
        dx = np.empty(13)
        dx[0:3] = x[3:6]
        dx[3:6] = accel
        dx[6:10] = quat_derivative(q, w)
        dx[10:13] = w_dot
        return dx

    def step(self, state: RigidBodyState, thrusts: np.ndarray, torques: np.ndarray, wind: np.ndarray, dt: float, density_ratio: float = 1.0) -> tuple[RigidBodyState, np.ndarray]:
        """Advance one RK4 step.  Returns the new state and the world acceleration."""
        x = state.to_vector()
        k1 = self.derivative(x, thrusts, torques, wind, density_ratio)
        k2 = self.derivative(x + 0.5 * dt * k1, thrusts, torques, wind, density_ratio)
        k3 = self.derivative(x + 0.5 * dt * k2, thrusts, torques, wind, density_ratio)
        k4 = self.derivative(x + dt * k3, thrusts, torques, wind, density_ratio)
        x_next = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        accel = (k1[3:6] + 2 * k2[3:6] + 2 * k3[3:6] + k4[3:6]) / 6.0
        return RigidBodyState.from_vector(x_next), accel

    def hover_thrust_per_motor(self) -> float:
        return self.mass * GRAVITY / len(self.motor_positions)
