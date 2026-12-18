import math

import numpy as np
import pytest

from pi_drone.config import BatteryConfig, DroneConfig, EnvironmentConfig
from pi_drone.mathutil import GRAVITY, quat_from_euler
from pi_drone.sim.dynamics import QuadrotorDynamics, RigidBodyState
from pi_drone.sim.environment import Environment, Hill, Terrain
from pi_drone.sim.power import BatteryModel, MotorModel, open_circuit_voltage
from pi_drone.sim.world import World

from .conftest import set_throttle


@pytest.fixture
def dynamics(config):
    return QuadrotorDynamics(config.airframe, config.motors)


def test_free_fall(dynamics):
    state = RigidBodyState(position=np.array([0.0, 0.0, -100.0]))
    zeros = np.zeros(4)
    for _ in range(100):
        state, accel = dynamics.step(state, zeros, zeros, np.zeros(3), 0.01)
    # drag slows the fall below the vacuum value g * t
    assert accel[2] < GRAVITY
    assert 0.6 * GRAVITY < state.velocity[2] < GRAVITY


def test_hover_thrust_balances_gravity(dynamics):
    hover = np.full(4, dynamics.hover_thrust_per_motor())
    state = RigidBodyState()
    state, accel = dynamics.step(state, hover, np.zeros(4), np.zeros(3), 0.01)
    assert np.allclose(accel, 0.0, atol=1e-9)


def test_differential_thrust_produces_expected_torques(dynamics, config):
    t = np.zeros(4)
    t[[0, 3]] = 1.0  # right-side motors
    _, moment = dynamics.body_wrench(t, np.zeros(4))
    assert moment[0] < 0  # right side up -> roll left (negative)
    t = np.zeros(4)
    t[[0, 2]] = 1.0  # front motors
    _, moment = dynamics.body_wrench(t, np.zeros(4))
    assert moment[1] > 0  # nose up
    _, moment = dynamics.body_wrench(np.zeros(4), np.array([0.1, 0.1, 0.0, 0.0]))
    assert moment[2] == pytest.approx(0.2)


def test_drag_opposes_air_relative_motion(dynamics):
    rotation = np.eye(3)
    drag = dynamics.drag_body(np.array([5.0, 0.0, 0.0]), np.zeros(3), rotation)
    assert drag[0] < 0
    assert np.allclose(dynamics.drag_body(np.array([3.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0]), rotation), 0.0)


def test_state_vector_round_trip():
    state = RigidBodyState(np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2, 0.3]), quat_from_euler(0.1, 0.2, 0.3), np.array([0.01, 0.02, 0.03]))
    restored = RigidBodyState.from_vector(state.to_vector())
    assert np.allclose(restored.to_vector(), state.to_vector())
    assert restored.euler() == pytest.approx((0.1, 0.2, 0.3))


def test_motor_first_order_response(config):
    motor = MotorModel(config.motors[0], 16.8)
    tau = config.motors[0].time_constant_s
    steps = int(round(tau / 0.001))
    for _ in range(steps):
        motor.step(1.0, 16.8, 0.001)
    assert motor.speed == pytest.approx(1 - math.exp(-1), abs=0.01)
    for _ in range(1000):
        motor.step(0.5, 16.8, 0.001)
    assert motor.thrust == pytest.approx(config.motors[0].max_thrust_n * 0.25, rel=1e-3)
    assert motor.torque == pytest.approx(motor.config.spin * motor.config.torque_coefficient * motor.thrust)
    motor.failed = True
    assert motor.thrust == 0.0 and motor.current(1.0) == 0.0


def test_motor_speed_drops_with_voltage(config):
    full, sagged = MotorModel(config.motors[0], 16.8), MotorModel(config.motors[0], 16.8)
    for _ in range(500):
        full.step(0.6, 16.8, 0.001)
        sagged.step(0.6, 14.0, 0.001)
    assert sagged.thrust < full.thrust


def test_ocv_curve_monotonic():
    values = [open_circuit_voltage(s / 20, 4.2, 3.3) for s in range(21)]
    assert values[0] == pytest.approx(3.3, abs=1e-6) and values[-1] == pytest.approx(4.2)
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_battery_discharge():
    battery = BatteryModel(BatteryConfig(capacity_mah=1000.0))
    battery.step(10.0, 36.0)  # 100 mAh
    assert battery.consumed_mah == pytest.approx(100.0)
    assert battery.soc == pytest.approx(0.9)
    assert battery.voltage < battery.open_circuit
    battery.step(1000.0, 3600.0)
    assert battery.depleted and battery.soc == 0.0
    with pytest.raises(ValueError):
        BatteryModel(BatteryConfig(), 1.5)


def test_terrain_and_hills():
    terrain = Terrain(base_height_m=1.0, slope=(0.1, 0.0), hills=[Hill(50.0, 0.0, 10.0, 5.0)])
    assert terrain.height(0.0, 0.0) == pytest.approx(1.0)
    assert terrain.height(50.0, 0.0) == pytest.approx(1.0 + 5.0 + 10.0)
    assert terrain.ground_z(0.0, 0.0) == -1.0


def test_environment_wind_and_gusts():
    calm = Environment(EnvironmentConfig(wind_ned=(3.0, 0.0, 0.0)))
    assert np.allclose(calm.wind(), [3.0, 0.0, 0.0])
    gusty = Environment(EnvironmentConfig(gust_std_mps=2.0, seed=3))
    samples = []
    for _ in range(20000):
        gusty.step(0.05)
        samples.append(gusty.wind()[0])
    assert np.std(samples) == pytest.approx(2.0, rel=0.3)
    gusty.set_wind((0.0, 5.0, 0.0))
    assert np.allclose(gusty.wind(), [0.0, 5.0, 0.0])
    gusty.set_wind(None)
    assert gusty.wind_override is None


def test_environment_atmosphere():
    env = Environment()
    assert env.pressure(-100.0) < env.pressure(0.0)
    assert env.air_density(-1000.0) < env.air_density(0.0)
    assert env.altitude_msl(-10.0) == pytest.approx(env.config.home_alt_m + 10.0)


def test_world_sits_on_ground_without_thrust(world):
    for _ in range(200):
        world.step(0.005)
    assert world.on_ground
    assert world.true_pose().altitude == pytest.approx(0.0)
    assert np.allclose(world.specific_force_body(), [0.0, 0.0, -GRAVITY])


def test_world_climbs_with_full_throttle(world):
    set_throttle(world, 0.9)
    for _ in range(400):
        world.step(0.005)
    assert not world.on_ground
    assert world.true_pose().altitude > 2.0
    assert world.battery.current > 20.0
    assert world.height_agl() == pytest.approx(world.true_pose().altitude)


def test_world_crash_detection(world):
    world.place(altitude=20.0)
    world.on_ground = False
    for _ in range(1000):
        world.step(0.005)
    assert world.on_ground and world.crashed
    assert world.max_impact_speed > world.config.airframe.max_crash_speed_mps


def test_world_dead_motor_fault(config):
    w = World(config)
    w.pwm.enable()
    w.faults.add("front_left", "dead", 0.0)
    set_throttle(w, 0.8)
    for _ in range(100):
        w.step(0.005)
    assert w.motors[2].thrust == 0.0
    assert w.motors[0].thrust > 0.0


def test_world_disabled_pwm_means_no_thrust(config):
    w = World(config)
    for _ in range(50):
        w.step(0.005)
    assert w.total_thrust() == 0.0


def test_world_place_on_terrain():
    env = Environment(terrain=Terrain(base_height_m=3.0))
    w = World(DroneConfig(), env)
    assert w.true_pose().altitude == pytest.approx(3.0)
    w.place(10.0, 5.0, yaw=1.0)
    assert w.on_ground and w.true_pose().yaw == pytest.approx(1.0)
    assert w.tilt() == pytest.approx(0.0)
