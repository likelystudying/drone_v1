import math

import numpy as np
import pytest

from pi_drone.config import ControlConfig, DroneConfig
from pi_drone.control.attitude import AttitudeController, RateController
from pi_drone.control.autopilot import Autopilot
from pi_drone.control.land_detector import LandDetector
from pi_drone.control.mixer import Mixer, allocation_matrix
from pi_drone.control.pid import PID, PIDGains
from pi_drone.control.position import PositionController
from pi_drone.mathutil import GRAVITY
from pi_drone.sim.world import World
from pi_drone.types import AttitudeTarget, BodyRates, NavState, Setpoint

from .conftest import make_nav


def test_pid_proportional_and_limits():
    pid = PID(PIDGains(2.0), output_limit=5.0)
    assert pid.update(1.0, 0.0, 0.1) == pytest.approx(2.0)
    assert pid.update(10.0, 0.0, 0.1) == 5.0
    assert pid.update(1.0, 0.0, 0.0) == 5.0  # dt <= 0 keeps last output
    with pytest.raises(ValueError):
        PID(PIDGains(1.0), output_limit=0.0)
    with pytest.raises(ValueError):
        PID(PIDGains(1.0), derivative_alpha=0.0)


def test_pid_integral_anti_windup():
    pid = PID(PIDGains(0.0, 1.0), output_limit=1.0)
    for _ in range(100):
        pid.update(5.0, 0.0, 0.1)
    assert pid.integral <= 1.0 + 1e-9
    pid.reset()
    assert pid.integral == 0.0 and pid.last_output == 0.0


def test_pid_derivative_on_measurement_and_angular():
    pid = PID(PIDGains(0.0, 0.0, 1.0))
    pid.update(0.0, 0.0, 0.1)
    assert pid.update(0.0, 1.0, 0.1) == pytest.approx(-10.0)
    assert pid.update(0.0, 0.0, 0.1, measurement_rate=2.0) == pytest.approx(-2.0)
    angular = PID(PIDGains(1.0), angular=True)
    assert angular.update(math.pi - 0.1, -math.pi + 0.1, 0.1) == pytest.approx(-0.2)
    assert PIDGains(1, 2, 3).scaled(2) == PIDGains(2, 4, 6)


def test_allocation_matrix_quad_x(config):
    B = allocation_matrix(config.motors)
    assert B.shape == (4, 4)
    assert np.allclose(B[0], 1.0)
    assert np.linalg.matrix_rank(B) == 4


@pytest.fixture
def mixer(config):
    return Mixer(config.motors)


def test_mixer_hover_is_symmetric(mixer, config):
    out = mixer.mix(config.hover_thrust_n, np.zeros(3))
    assert np.allclose(out.thrusts, config.hover_thrust_n / 4)
    assert len(set(round(t, 9) for t in out.throttles)) == 1
    assert not out.saturated and not out.yaw_reduced


def test_mixer_reproduces_requested_wrench(mixer, config):
    torque = np.array([0.1, -0.05, 0.02])
    out = mixer.mix(config.hover_thrust_n, torque)
    assert np.allclose(mixer.wrench(out.thrusts), [config.hover_thrust_n, *torque], atol=1e-9)


def test_mixer_sacrifices_yaw_before_roll(mixer, config):
    torque = np.array([0.4, 0.0, 0.5])
    out = mixer.mix(config.hover_thrust_n, torque)
    achieved = mixer.wrench(out.thrusts)
    assert out.yaw_reduced
    assert achieved[1] == pytest.approx(0.4, rel=1e-6)
    assert abs(achieved[3]) < 0.5
    assert np.all(out.thrusts >= 0)


def test_mixer_shifts_collective_when_saturated(mixer, config):
    out = mixer.mix(config.max_total_thrust_n * 0.98, np.array([0.3, 0.0, 0.0]))
    assert np.all(out.thrusts <= mixer.max_thrust + 1e-9)
    assert mixer.wrench(out.thrusts)[1] == pytest.approx(0.3, rel=1e-6)


def test_mixer_idle_and_voltage_compensation(config):
    mixer = Mixer(config.motors, idle_throttle=0.1)
    assert mixer.mix(0.0, np.zeros(3)).throttles == [0.1] * 4
    hover = mixer.mix(config.hover_thrust_n, np.zeros(3)).throttles[0]
    mixer.set_voltage(14.8, 16.8)
    assert mixer.thrust_scale == pytest.approx((14.8 / 16.8) ** 2)
    assert mixer.mix(config.hover_thrust_n, np.zeros(3)).throttles[0] > hover
    mixer.set_voltage(0.0, 16.8)
    assert mixer.thrust_scale == 1.0


def test_mixer_disable_motor(mixer, config):
    mixer.disable_motor(2)
    out = mixer.mix(config.hover_thrust_n, np.zeros(3))
    assert out.thrusts[2] == 0.0 and out.throttles[2] == 0.0
    with pytest.raises(IndexError):
        mixer.disable_motor(9)


def test_attitude_controller_signs_and_limits():
    cfg = ControlConfig()
    ctrl = AttitudeController(cfg)
    rates = ctrl.compute(AttitudeTarget(0.1, -0.1, 0.2, 0.0), make_nav())
    assert rates[0] > 0 and rates[1] < 0 and rates[2] > 0
    rates = ctrl.compute(AttitudeTarget(3.0, 0.0, 0.0, 0.0), make_nav())
    assert rates[0] == cfg.max_rate_rp
    rates = ctrl.compute(AttitudeTarget(0.0, 0.0, math.pi - 0.05, 0.0), make_nav(yaw=-math.pi + 0.05))
    assert rates[2] < 0  # shortest way round


def test_rate_controller_scales_by_inertia(config):
    ctrl = RateController(config.control, config.airframe)
    torque = ctrl.compute(np.array([1.0, 0.0, 0.0]), np.zeros(3), 0.01)
    assert torque[0] > 0 and torque[1] == 0.0
    assert torque[0] == pytest.approx(config.airframe.inertia[0] * (config.control.rate_kp_rp + config.control.rate_ki_rp * 0.01), rel=1e-6)
    ctrl.reset()


def test_position_controller_accel_to_attitude(config):
    pc = PositionController(config.control, config.airframe.mass_kg, config.max_total_thrust_n)
    level = pc.accel_to_attitude(np.zeros(3), 0.0)
    assert level.roll == level.pitch == 0.0
    assert level.thrust_n == pytest.approx(config.hover_thrust_n)
    forward = pc.accel_to_attitude(np.array([2.0, 0.0, 0.0]), 0.0)
    assert forward.pitch < 0 and forward.roll == pytest.approx(0.0)
    east_facing_north = pc.accel_to_attitude(np.array([0.0, 2.0, 0.0]), 0.0)
    assert east_facing_north.roll > 0
    rotated = pc.accel_to_attitude(np.array([2.0, 0.0, 0.0]), math.pi / 2)
    assert rotated.roll < 0 and abs(rotated.pitch) < 1e-9
    extreme = pc.accel_to_attitude(np.array([50.0, 0.0, 0.0]), 0.0)
    assert abs(extreme.pitch) == pytest.approx(config.control.max_tilt_rad)


def test_position_controller_velocity_setpoint_limits(config):
    pc = PositionController(config.control, config.airframe.mass_kg, config.max_total_thrust_n)
    vel = pc.velocity_setpoint(Setpoint(position=(1000.0, 0.0, -1000.0)), make_nav())
    assert vel[0] == pytest.approx(config.control.max_speed_xy)
    assert vel[2] == pytest.approx(-config.control.max_speed_up)
    vel = pc.velocity_setpoint(Setpoint(velocity=(1.0, 2.0, 0.5)), make_nav())
    assert np.allclose(vel, [1.0, 2.0, 0.5])


def test_land_detector_sequence():
    det = LandDetector(hover_thrust_n=10.0, hold_time_s=0.5)
    det.update(0.0, 0.0, 5.0, 10.0)
    assert not det.landed
    det.update(0.1, 0.1, 0.1, 3.0)
    assert not det.landed
    det.update(0.7, 0.1, 0.1, 3.0)
    assert det.landed
    det.update(0.8, -1.0, 0.1, 12.0)
    assert not det.landed
    det.reset(True)
    assert det.landed


def _truth_nav(world: World) -> NavState:
    rates = BodyRates(*(float(r) for r in world.state.omega))
    return NavState(world.time, world.true_pose(), world.true_velocity(), rates, world.height_agl())


def fly(world: World, autopilot: Autopilot, setpoint: Setpoint, seconds: float) -> None:
    for k in range(int(seconds / world.config.sim_dt)):
        if k % 2 == 0:
            out = autopilot.compute(setpoint, _truth_nav(world), 0.01)
            for motor, throttle in zip(world.config.motors, out.throttles):
                world.pwm.set_pulse_us(motor.channel, world.esc.to_pulse(throttle))
        world.step(world.config.sim_dt)


def test_closed_loop_takeoff_and_hover(world):
    ap = Autopilot(world.config)
    fly(world, ap, Setpoint(position=(0.0, 0.0, -5.0), yaw=0.0), 6.0)
    pose = world.true_pose()
    assert pose.altitude == pytest.approx(5.0, abs=0.15)
    assert math.hypot(pose.x, pose.y) < 0.1
    assert abs(world.true_velocity().vd) < 0.1


def test_closed_loop_translate_and_yaw(world):
    ap = Autopilot(world.config)
    fly(world, ap, Setpoint(position=(0.0, 0.0, -5.0)), 4.0)
    fly(world, ap, Setpoint(position=(10.0, -5.0, -6.0), yaw=1.0), 10.0)
    pose = world.true_pose()
    assert (pose.x, pose.y, pose.altitude) == pytest.approx((10.0, -5.0, 6.0), abs=0.3)
    assert pose.yaw == pytest.approx(1.0, abs=0.03)


def test_closed_loop_rejects_wind(config):
    config.environment.wind_ned = (5.0, 0.0, 0.0)
    world = World(config)
    world.pwm.enable()
    ap = Autopilot(config)
    fly(world, ap, Setpoint(position=(0.0, 0.0, -5.0), yaw=0.0), 12.0)
    pose = world.true_pose()
    assert math.hypot(pose.x, pose.y) < 0.3
    assert pose.pitch > 0.0  # wind blows north, so the vehicle leans south (nose up)


def test_yaw_rate_setpoint_integrates(world):
    ap = Autopilot(world.config)
    fly(world, ap, Setpoint(position=(0.0, 0.0, -3.0), yaw=0.0), 3.0)
    fly(world, ap, Setpoint(position=(0.0, 0.0, -3.0), yaw_rate=0.5), 2.0)
    assert world.true_pose().yaw == pytest.approx(1.0, abs=0.15)


def test_idle_setpoint_spins_at_idle(config):
    ap = Autopilot(config)
    out = ap.compute(Setpoint.idle_motors(), _truth_nav(World(config)), 0.01)
    assert out.throttles == [config.control.idle_throttle] * 4
    assert out.attitude.thrust_n == 0.0


def test_land_detector_no_motion_criterion():
    det = LandDetector(hover_thrust_n=10.0, hold_time_s=0.5, still_time_s=1.0)
    det.reset(False)
    for k in range(5):
        det.update(k * 0.2, 0.0, 0.05, 9.5)  # resting on the ground, integrator still winding down
    assert not det.landed
    det.update(1.2, 0.0, 0.05, 9.5)
    assert det.landed
