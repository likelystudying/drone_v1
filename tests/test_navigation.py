import math

import numpy as np
import pytest

from pi_drone.mathutil import GRAVITY, ned_to_geodetic, quat_from_euler, quat_to_rot
from pi_drone.navigation.estimator import InsEstimator, TruthEstimator
from pi_drone.navigation.filters import AlphaBetaFilter, KinematicKalman, MahonyFilter
from pi_drone.types import BaroReading, GpsReading, ImuReading, MagReading, RangeReading, SensorSnapshot

FIELD = np.array([21.5, 1.5, 43.0])
DECL = math.atan2(FIELD[1], FIELD[0])


def body_measurements(roll: float, pitch: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
    R = quat_to_rot(quat_from_euler(roll, pitch, yaw))
    accel = R.T @ np.array([0.0, 0.0, -GRAVITY])
    mag = R.T @ FIELD
    return accel, mag


@pytest.mark.parametrize("attitude", [(0.0, 0.0, 0.0), (0.2, -0.1, 1.0), (-0.3, 0.25, -2.5)])
def test_mahony_initialize_from_static_sample(attitude):
    f = MahonyFilter(declination=DECL)
    accel, mag = body_measurements(*attitude)
    f.initialize(accel, mag)
    assert f.euler() == pytest.approx(attitude, abs=1e-6)


def test_mahony_converges_from_wrong_attitude():
    truth = (0.2, -0.15, 0.8)
    accel, mag = body_measurements(*truth)
    f = MahonyFilter(declination=DECL)
    f.initialize(*body_measurements(0.0, 0.0, 0.0))
    for _ in range(10000):
        f.update(np.zeros(3), accel, mag, 0.01)
    assert f.euler() == pytest.approx(truth, abs=0.01)


def test_mahony_estimates_gyro_bias():
    accel, mag = body_measurements(0.0, 0.0, 0.0)
    f = MahonyFilter(declination=DECL)
    f.initialize(accel, mag)
    bias = np.array([0.02, -0.01, 0.0])
    for _ in range(30000):
        f.update(bias, accel, mag, 0.01)
    assert f.bias[:2] == pytest.approx(bias[:2], abs=0.003)
    assert f.euler()[:2] == pytest.approx((0.0, 0.0), abs=0.02)


def test_mahony_rejects_large_accelerations_and_compensates():
    accel, mag = body_measurements(0.0, 0.0, 0.0)
    f = MahonyFilter(declination=DECL)
    f.initialize(accel, mag)
    shaken = accel + np.array([5.0, 0.0, 0.0])
    f.update(np.zeros(3), shaken, None, 0.01)
    assert f.accel_rejected == 1
    f.update(np.zeros(3), shaken, None, 0.01, linear_accel=np.array([5.0, 0.0, 0.0]))
    assert f.accel_rejected == 1
    assert f.update(np.zeros(3), None, None, 0.0) is f.q


def test_kalman_tracks_constant_acceleration():
    kf = KinematicKalman(accel_noise=0.2)
    dt = 0.01
    for k in range(1, 1001):
        t = k * dt
        kf.predict(1.0, dt)
        if k % 20 == 0:
            kf.update_position(0.5 * t * t, 0.5)
    assert kf.position == pytest.approx(50.0, abs=0.5)
    assert kf.velocity == pytest.approx(10.0, abs=0.2)


def test_kalman_estimates_accelerometer_bias():
    kf = KinematicKalman(accel_noise=0.1, bias_noise=0.05)
    for k in range(3000):
        kf.predict(0.2, 0.01)  # biased reading of a stationary vehicle
        if k % 10 == 0:
            kf.update_position(0.0, 0.2)
            kf.update_velocity(0.0, 0.1)
    assert kf.bias == pytest.approx(0.2, abs=0.03)
    assert kf.position_std < 0.2


def test_kalman_gate_rejects_outliers():
    kf = KinematicKalman()
    kf.update_position(0.0, 0.1)
    assert not kf.update_position(100.0, 0.1, gate=5.0)
    assert kf.update_position(0.05, 0.1, gate=5.0)
    kf.reset(3.0, 1.0)
    assert (kf.position, kf.velocity) == (3.0, 1.0)


def test_alpha_beta_filter():
    f = AlphaBetaFilter(0.5, 0.1)
    assert f.update(10.0, 0.1) == 10.0
    for k in range(1, 200):
        value = f.update(10.0 + k * 0.1, 0.1)
    assert value == pytest.approx(29.9, abs=0.2)
    assert f.v == pytest.approx(1.0, abs=0.05)
    f.reset()
    assert f.x is None
    with pytest.raises(ValueError):
        AlphaBetaFilter(0.0, 0.1)


def static_snapshot(t: float, config, altitude: float = 0.0, north: float = 0.0, gps: bool = True) -> SensorSnapshot:
    accel, mag = body_measurements(0.0, 0.0, 0.3)
    home = (config.environment.home_lat, config.environment.home_lon, config.environment.home_alt_m)
    lat, lon, alt = ned_to_geodetic(north, 0.0, -altitude, home)
    return SensorSnapshot(
        t,
        imu=ImuReading(t, accel, np.zeros(3)),
        mag=MagReading(t, mag),
        baro=BaroReading(t, 0.0, 400.0 + altitude),
        gps=GpsReading(t, lat, lon, alt, speed_mps=0.0, course_rad=0.0) if gps else None,
        rangefinder=RangeReading(t, altitude + 0.05 if altitude < 10 else None),
    )


def test_ins_static_solution(config):
    est = InsEstimator(config)
    for k in range(300):
        nav = est.update(static_snapshot(k * 0.01, config), 0.01)
    assert nav.attitude_valid and nav.position_valid
    assert nav.pose.yaw == pytest.approx(0.3, abs=0.01)
    assert (nav.pose.x, nav.pose.y, nav.pose.z) == pytest.approx((0.0, 0.0, 0.0), abs=0.05)
    assert nav.altitude_agl == pytest.approx(0.05, abs=0.01)
    assert est.home is not None


def test_ins_follows_gps_and_baro_offsets(config):
    est = InsEstimator(config)
    for k in range(200):
        est.update(static_snapshot(k * 0.01, config), 0.01)
    for k in range(200, 2200):
        nav = est.update(static_snapshot(k * 0.01, config, altitude=0.0, north=2.0), 0.01)
    assert nav.pose.x == pytest.approx(2.0, abs=0.1)


def test_ins_flags_gps_timeout(config):
    est = InsEstimator(config)
    for k in range(100):
        est.update(static_snapshot(k * 0.01, config), 0.01)
    for k in range(100, 400):
        nav = est.update(static_snapshot(k * 0.01, config, gps=False), 0.01)
    assert not nav.position_valid
    assert abs(nav.velocity.vn) < 0.1


def test_ins_without_imu_reports_invalid_attitude(config):
    est = InsEstimator(config)
    nav = est.update(SensorSnapshot(0.0), 0.01)
    assert not nav.attitude_valid


def test_ins_tracks_simulated_flight(sim):
    """End to end: estimator against truth while the autopilot flies."""
    from pi_drone.types import FlightMode

    v = sim.vehicle
    assert v.arm()
    v.manual_setpoint.velocity = (0.0, 0.0, -1.5)
    assert v.modes.try_transition(FlightMode.MANUAL, sim.world.time)
    sim.run(5.0)
    v.manual_setpoint.velocity = (3.0, 1.0, 0.0)
    sim.run(6.0)
    truth = sim.world.true_pose()
    nav = v.last_nav
    assert math.hypot(nav.pose.x - truth.x, nav.pose.y - truth.y) < 1.5
    assert nav.altitude == pytest.approx(truth.altitude, abs=0.5)
    assert nav.pose.roll == pytest.approx(truth.roll, abs=0.03)
    assert nav.pose.yaw == pytest.approx(truth.yaw, abs=0.05)


def test_truth_estimator(world):
    world.place(3.0, 4.0, 5.0, yaw=0.5)
    nav = TruthEstimator(world).update(SensorSnapshot(0.0), 0.01)
    assert (nav.pose.x, nav.pose.y, nav.altitude, nav.pose.yaw) == pytest.approx((3.0, 4.0, 5.0, 0.5))
    assert nav.altitude_agl == pytest.approx(5.0)
