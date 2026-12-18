import pytest

from pi_drone.config import SafetyConfig
from pi_drone.safety.monitor import SafetyAction, SafetyMonitor
from pi_drone.safety.watchdog import Watchdog
from pi_drone.types import BaroReading, BatteryReading, ImuReading, RcReading, SensorSnapshot, Severity

from .conftest import make_nav

import numpy as np


def healthy(t: float = 0.0, soc: float = 0.9, rc: RcReading | None = None) -> SensorSnapshot:
    return SensorSnapshot(
        t,
        imu=ImuReading(t, np.zeros(3), np.zeros(3)),
        baro=BaroReading(t, 101325.0, 0.0),
        battery=BatteryReading(t, 16.0, 10.0, soc),
        rc=rc,
    )


@pytest.fixture
def monitor():
    m = SafetyMonitor(SafetyConfig())
    m.airborne = True
    return m


def test_nominal_is_ok(monitor):
    report = monitor.evaluate(healthy(), make_nav(altitude=10.0))
    assert report.ok and report.events == []


def test_battery_levels(monitor):
    assert monitor.evaluate(healthy(soc=0.2), make_nav()).action is SafetyAction.RTL
    report = monitor.evaluate(healthy(soc=0.1), make_nav())
    assert report.action is SafetyAction.LAND
    assert report.events[0].severity is Severity.CRITICAL


def test_events_only_on_rising_edge(monitor):
    first = monitor.evaluate(healthy(soc=0.2), make_nav())
    second = monitor.evaluate(healthy(1.0, soc=0.2), make_nav())
    assert len(first.events) == 1 and second.events == []
    assert second.action is SafetyAction.RTL


def test_latching_until_reset(monitor):
    monitor.evaluate(healthy(), make_nav(x=400.0))
    report = monitor.evaluate(healthy(1.0), make_nav())
    assert report.action is SafetyAction.RTL
    monitor.reset()
    assert monitor.evaluate(healthy(2.0), make_nav()).ok


def test_geofence_and_altitude(monitor):
    assert monitor.evaluate(healthy(), make_nav(altitude=150.0)).action is SafetyAction.RTL
    monitor.reset()
    monitor.home = (100.0, 0.0)
    assert monitor.evaluate(healthy(), make_nav(x=350.0)).ok


def test_rtl_downgrades_to_land_without_position(monitor):
    report = monitor.evaluate(healthy(), make_nav(x=400.0, position_valid=False))
    assert report.action is SafetyAction.LAND


def test_position_loss_only_matters_in_flight(monitor):
    monitor.airborne = False
    assert monitor.evaluate(healthy(), make_nav(position_valid=False)).ok
    monitor.airborne = True
    assert monitor.evaluate(healthy(), make_nav(position_valid=False)).action is SafetyAction.LAND


def test_tilt_kill(monitor):
    report = monitor.evaluate(healthy(), make_nav(altitude=5.0, roll=1.3))
    assert report.action is SafetyAction.KILL
    assert report.events[0].severity is Severity.FATAL


def test_sensor_loss_counts(monitor):
    nav = make_nav()
    for k in range(monitor.missing_limit - 1):
        assert monitor.evaluate(SensorSnapshot(k * 0.01, battery=BatteryReading(0, 16, 1, 0.9)), nav).action <= SafetyAction.WARN
    report = monitor.evaluate(SensorSnapshot(1.0), nav)
    assert report.action is SafetyAction.LAND
    assert {e.data.get("sensor") for e in report.events} >= {"imu", "baro"}


def test_mission_timeout(monitor):
    monitor.start_mission(0.0)
    assert monitor.evaluate(healthy(10_000.0), make_nav()).action is SafetyAction.RTL


def test_rc_loss_when_required():
    monitor = SafetyMonitor(SafetyConfig(rc_required=True, rc_timeout_s=0.5))
    monitor.airborne = True
    lost = RcReading(0.0, (0.0,) * 8, link_ok=False)
    assert monitor.evaluate(healthy(0.0, rc=lost), make_nav()).ok
    assert monitor.evaluate(healthy(0.6, rc=lost), make_nav()).action is SafetyAction.RTL
    optional = SafetyMonitor(SafetyConfig())
    optional.airborne = True
    assert optional.evaluate(healthy(5.0, rc=lost), make_nav()).ok


def test_custom_rule(monitor):
    def no_flying_east(sensors, nav, mon, report):
        if nav.pose.y > 10:
            report.action = max(report.action, SafetyAction.WARN)

    monitor.add_rule(no_flying_east)
    assert monitor.evaluate(healthy(), make_nav(y=20.0)).action is SafetyAction.WARN


def test_watchdog_trips_once():
    now = [0.0]
    trips = []
    dog = Watchdog(0.5, lambda: now[0], on_trip=lambda: trips.append(now[0]))
    assert dog.check()
    dog.kick()
    now[0] = 0.4
    assert dog.check()
    now[0] = 1.0
    assert not dog.check() and not dog.check()
    assert trips == [1.0] and dog.trip_count == 1
    dog.reset()
    assert dog.check() and not dog.tripped
    with pytest.raises(ValueError):
        Watchdog(0.0, lambda: 0.0)
