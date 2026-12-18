from __future__ import annotations

import pytest

from pi_drone.config import DroneConfig
from pi_drone.runtime.simulation import Simulation
from pi_drone.sim.world import World
from pi_drone.types import BodyRates, NavState, Pose, SensorSnapshot, Velocity


@pytest.fixture
def config() -> DroneConfig:
    return DroneConfig()


@pytest.fixture
def world(config: DroneConfig) -> World:
    w = World(config)
    w.pwm.enable()
    return w


@pytest.fixture
def sim(config: DroneConfig) -> Simulation:
    simulation = Simulation(config=config)
    simulation.boot()
    return simulation


def make_nav(x: float = 0.0, y: float = 0.0, altitude: float = 0.0, yaw: float = 0.0, vn: float = 0.0, ve: float = 0.0, vd: float = 0.0, t: float = 0.0, roll: float = 0.0, pitch: float = 0.0, agl: float | None = None, position_valid: bool = True) -> NavState:
    return NavState(t, Pose(x, y, -altitude, roll, pitch, yaw), Velocity(vn, ve, vd), BodyRates(), agl, position_valid)


def make_snapshot(t: float = 0.0, **kwargs: object) -> SensorSnapshot:
    return SensorSnapshot(t, **kwargs)  # type: ignore[arg-type]


def set_throttle(world: World, throttle: float) -> None:
    for motor in world.config.motors:
        world.pwm.set_pulse_us(motor.channel, world.esc.to_pulse(throttle))
