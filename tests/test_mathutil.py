import math

import numpy as np
import pytest

from pi_drone import mathutil as mu


def test_clamp_and_validation():
    assert mu.clamp(5, 0, 3) == 3
    assert mu.clamp(-1, 0, 3) == 0
    with pytest.raises(ValueError):
        mu.clamp(1, 2, 1)


@pytest.mark.parametrize("angle", [0.0, 1.0, -3.0, 4.0, 10.0, -10.0])
def test_wrap_angle_range(angle):
    wrapped = mu.wrap_angle(angle)
    assert -math.pi <= wrapped < math.pi
    assert math.isclose(math.sin(wrapped), math.sin(angle), abs_tol=1e-12)


def test_clamp_norm():
    v = mu.clamp_norm(np.array([3.0, 4.0]), 2.5)
    assert np.isclose(np.linalg.norm(v), 2.5)
    assert np.allclose(mu.clamp_norm(np.array([0.1, 0.0]), 1.0), [0.1, 0.0])


@pytest.mark.parametrize("euler", [(0.1, -0.2, 0.3), (0.0, 0.0, 3.0), (-0.5, 0.4, -2.0)])
def test_quaternion_euler_round_trip(euler):
    q = mu.quat_from_euler(*euler)
    assert np.isclose(np.linalg.norm(q), 1.0)
    assert np.allclose(mu.quat_to_euler(q), euler, atol=1e-9)
    assert np.allclose(mu.quat_to_rot(q), mu.euler_to_rot(*euler), atol=1e-9)


def test_quat_multiply_identity_and_conjugate():
    q = mu.quat_from_euler(0.3, 0.2, 0.1)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(mu.quat_multiply(q, identity), q)
    assert np.allclose(mu.quat_normalize(mu.quat_multiply(q, mu.quat_conjugate(q))), identity)


def test_quat_integrate_constant_yaw_rate():
    q = np.array([1.0, 0.0, 0.0, 0.0])
    for _ in range(100):
        q = mu.quat_integrate(q, np.array([0.0, 0.0, 0.5]), 0.01)
    assert math.isclose(mu.quat_to_euler(q)[2], 0.5, abs_tol=1e-9)


def test_quat_derivative_matches_integration():
    q = mu.quat_from_euler(0.1, 0.2, 0.3)
    w = np.array([0.2, -0.1, 0.4])
    numeric = (mu.quat_integrate(q, w, 1e-5) - q) / 1e-5
    assert np.allclose(numeric, mu.quat_derivative(q, w), atol=1e-4)


def test_tilt_angle():
    assert math.isclose(mu.tilt_angle(0.0, 0.0), 0.0)
    assert math.isclose(mu.tilt_angle(0.3, 0.0), 0.3)


def test_geodetic_round_trip_and_haversine():
    home = (47.0, 8.0, 400.0)
    lat, lon, alt = mu.ned_to_geodetic(100.0, -50.0, -20.0, home)
    assert alt == pytest.approx(420.0)
    n, e, d = mu.geodetic_to_ned(lat, lon, alt, home)
    assert (n, e, d) == pytest.approx((100.0, -50.0, -20.0), abs=1e-6)
    assert mu.haversine_m(home[0], home[1], lat, lon) == pytest.approx(math.hypot(100, 50), rel=1e-3)


def test_isa_atmosphere():
    assert mu.isa_pressure(0.0) == pytest.approx(101325.0)
    assert mu.isa_altitude(mu.isa_pressure(500.0)) == pytest.approx(500.0, abs=1e-6)
    assert mu.isa_density(1000.0) < mu.isa_density(0.0)
    assert mu.isa_temperature_c(1000.0) == pytest.approx(8.5)
    # roughly 12 Pa per metre near sea level
    assert mu.isa_pressure(0.0) - mu.isa_pressure(1.0) == pytest.approx(12.0, abs=0.3)


def test_low_pass_converges():
    lp = mu.LowPass(2.0)
    assert lp.update(1.0, 0.01) == 1.0
    for _ in range(500):
        value = lp.update(5.0, 0.01)
    assert value == pytest.approx(5.0, abs=1e-3)
    with pytest.raises(ValueError):
        mu.LowPass(0.0)
