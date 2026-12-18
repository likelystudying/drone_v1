import math

import numpy as np
import pytest

from pi_drone.hal.interfaces import DeviceError, DeviceState
from pi_drone.hal.mock.devices import (
    MockBarometer,
    MockBatteryMonitor,
    MockGps,
    MockImu,
    MockMagnetometer,
    MockMotor,
    MockRangefinder,
    MockRcReceiver,
)
from pi_drone.hal.mock.faults import FaultInjector
from pi_drone.hal.pi import Bmp388Barometer, Icm20948Imu, Pca9685Motor
from pi_drone.hal.registry import DeviceRegistry
from pi_drone.mathutil import geodetic_to_ned, quat_from_euler


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_device_lifecycle(world):
    imu = MockImu("imu", world, world.config.noise, np.random.default_rng(0))
    with pytest.raises(DeviceError, match="not ready"):
        imu.read()
    with imu:
        assert imu.healthy
        imu.read()
    assert imu.state is DeviceState.CLOSED
    with pytest.raises(DeviceError, match="reopen"):
        imu.open()


def test_motor_writes_pwm(world):
    motor = MockMotor("m0", 0, world)
    motor.open()
    motor.set_throttle(0.5)
    assert world.pwm.pulse_us(0) == pytest.approx(1500)
    motor.set_throttle(3.0)
    assert motor.throttle == 1.0
    motor.stop()
    assert world.pwm.pulse_us(0) == pytest.approx(1000)
    assert motor.rpm_feedback == 0.0


def test_imu_measures_gravity_at_rest(world, rng):
    imu = MockImu("imu", world, world.config.noise, rng)
    imu.open()
    samples = np.array([imu.read().accel for _ in range(200)])
    assert np.allclose(samples.mean(axis=0), [0.0, 0.0, -9.80665], atol=0.02)


def test_imu_tilted_and_faults(world, rng):
    faults = FaultInjector()
    imu = MockImu("imu", world, world.config.noise, rng, faults)
    imu.open()
    world.state.quaternion = quat_from_euler(0.3, 0.0, 0.0)
    accel = np.mean([imu.read().accel for _ in range(200)], axis=0)
    assert accel[1] == pytest.approx(-9.80665 * math.sin(0.3), abs=0.05)
    faults.add("imu", "bias", 0.0, magnitude=0.1)
    assert np.mean([imu.read().gyro for _ in range(100)], axis=0) == pytest.approx([0.1] * 3, abs=0.01)
    faults.add("imu", "dropout", 0.0)
    with pytest.raises(DeviceError):
        imu.read()


def test_imu_stuck_returns_last(world, rng):
    faults = FaultInjector()
    imu = MockImu("imu", world, world.config.noise, rng, faults)
    imu.open()
    first = imu.read()
    faults.add("imu", "stuck", 0.0)
    assert imu.read() is first


def test_magnetometer_heading(world, rng):
    mag = MockMagnetometer("mag", world, world.config.noise, rng)
    mag.open()
    world.state.quaternion = quat_from_euler(0.0, 0.0, math.pi / 2)
    field = np.mean([mag.read().field_ut for _ in range(100)], axis=0)
    declination = world.environment.magnetic_declination()
    assert math.atan2(-field[1], field[0]) + declination == pytest.approx(math.pi / 2, abs=0.02)


def test_barometer_tracks_altitude(world, rng):
    baro = MockBarometer("baro", world, world.config.noise, rng)
    baro.open()
    ground = np.mean([baro.read().altitude_m for _ in range(100)])
    world.place(altitude=30.0)
    high = np.mean([baro.read().altitude_m for _ in range(100)])
    assert high - ground == pytest.approx(30.0, abs=0.1)


def test_gps_rate_and_position(world, rng):
    gps = MockGps("gps", world, world.config.noise, rng)
    gps.open()
    world.place(40.0, -25.0, 10.0)
    first = gps.read()
    assert first is not None and first.usable
    assert gps.read() is None
    assert len(gps.sentences) == 2 and gps.sentences[0].startswith("$GPGGA")
    n, e, d = geodetic_to_ned(first.latitude, first.longitude, first.altitude_m, world.environment.home)
    assert (n, e) == pytest.approx((40.0, -25.0), abs=2.0)
    assert -d == pytest.approx(10.0, abs=3.0)
    world.time += 0.2
    assert gps.read() is not None


def test_gps_jump_and_satellites(world, rng):
    faults = FaultInjector()
    gps = MockGps("gps", world, world.config.noise, rng, faults)
    gps.open()
    faults.add("gps", "jump", 0.0, magnitude=50.0)
    reading = gps.read()
    n, _, _ = geodetic_to_ned(reading.latitude, reading.longitude, reading.altitude_m, world.environment.home)
    assert n == pytest.approx(50.0, abs=2.0)
    gps.satellites = 3
    world.time += 1.0
    assert not gps.read().usable


def test_battery_monitor(world):
    battery = MockBatteryMonitor("battery", world)
    battery.open()
    reading = battery.read()
    assert reading.voltage == pytest.approx(16.8, abs=0.05)
    assert reading.state_of_charge == 1.0


def test_rangefinder_range_tilt_and_limit(world, rng):
    rf = MockRangefinder("rf", world, world.config.noise, rng)
    rf.open()
    world.place(altitude=5.0)
    assert rf.read().range_m == pytest.approx(5.0, abs=0.1)
    world.state.quaternion = quat_from_euler(0.3, 0.0, 0.0)
    assert rf.read().range_m == pytest.approx(5.0 / math.cos(0.3), abs=0.1)
    world.state.quaternion = quat_from_euler(0.8, 0.0, 0.0)
    assert rf.read().range_m is None
    world.place(altitude=50.0)
    assert rf.read().range_m is None


def test_rc_receiver_sticks_and_link_loss(world):
    faults = FaultInjector()
    rc = MockRcReceiver("rc", world, faults)
    rc.open()
    rc.set_sticks(pitch=0.5, yaw=-2.0)
    reading = rc.read()
    assert reading.link_ok and reading.channel(1) == 0.5 and reading.channel(3) == -1.0
    assert reading.channel(20, 9.0) == 9.0
    faults.add("rc", "dropout", 0.0)
    assert not rc.read().link_ok


def test_registry(world, rng):
    registry = DeviceRegistry()
    registry.add(MockMotor("m0", 0, world))
    registry.add(MockImu("imu", world, world.config.noise, rng))
    with pytest.raises(DeviceError, match="duplicate"):
        registry.add(MockMotor("m0", 1, world))
    with pytest.raises(DeviceError, match="unknown"):
        registry.get("nope")
    assert registry.open_all() == []
    assert registry.imu is not None and registry.gps is None
    assert len(registry.motors) == 1 and "imu" in registry and len(registry) == 2
    registry.motors[0].set_throttle(0.4)
    registry.stop_motors()
    assert registry.motors[0].throttle == 0.0
    registry.close_all()
    assert set(registry.health().values()) == {"closed"}


def test_registry_marks_failed_open():
    registry = DeviceRegistry()
    registry.add(Icm20948Imu())
    registry.add(Bmp388Barometer())
    failed = registry.open_all()
    assert failed == ["imu", "baro"]
    assert registry.get("imu").state is DeviceState.FAULT


def test_pi_driver_stubs_raise():
    motor = Pca9685Motor("m0", 0)
    with pytest.raises(DeviceError):
        motor.set_throttle(0.1)
    assert motor.throttle == 0.0


def test_fault_injector_validation():
    faults = FaultInjector()
    with pytest.raises(ValueError, match="unknown fault kind"):
        faults.add("imu", "melt", 0.0)
    with pytest.raises(ValueError, match="end_time"):
        faults.add("imu", "noise", 5.0, 4.0)
    fault = faults.add("imu", "noise", 1.0, 2.0, 0.5)
    assert not fault.active(0.5) and fault.active(1.5) and not fault.active(2.0)
    assert faults.magnitude("imu", "noise", 1.5) == 0.5
    faults.clear()
    assert faults.active("imu", 1.5) == []
