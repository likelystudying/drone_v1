"""Rule-based failsafe monitor that escalates to RTL, land or motor kill."""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Callable

from pi_drone.config import SafetyConfig
from pi_drone.mathutil import tilt_angle
from pi_drone.types import Event, NavState, SensorSnapshot, Severity


class SafetyAction(enum.IntEnum):
    NONE = 0
    WARN = 1
    RTL = 2
    LAND = 3
    KILL = 4


@dataclass
class SafetyReport:
    action: SafetyAction = SafetyAction.NONE
    events: list[Event] = field(default_factory=list)

    def escalate(self, action: SafetyAction, event: Event) -> None:
        self.events.append(event)
        if action > self.action:
            self.action = action

    @property
    def ok(self) -> bool:
        return self.action is SafetyAction.NONE


Rule = Callable[[SensorSnapshot, NavState, "SafetyMonitor", SafetyReport], None]


class SafetyMonitor:
    """Evaluates failsafe rules once per control tick.

    Actions at RTL or above latch until ``reset``; an event is emitted only
    when a condition first appears, not on every tick it persists.
    """

    def __init__(self, config: SafetyConfig, home: tuple[float, float] = (0.0, 0.0)) -> None:
        self.config = config
        self.home = home
        self.mission_start: float | None = None
        self.latched = SafetyAction.NONE
        self.extra_rules: list[Rule] = []
        self.airborne = False
        self.missing_limit = 10
        self._missing_counts: dict[str, int] = {}
        self._active: set[str] = set()
        self._rc_lost_since: float | None = None

    def add_rule(self, rule: Rule) -> None:
        self.extra_rules.append(rule)

    def start_mission(self, t: float) -> None:
        self.mission_start = t

    def reset(self) -> None:
        self.latched = SafetyAction.NONE
        self.mission_start = None
        self._missing_counts.clear()
        self._active.clear()
        self._rc_lost_since = None

    def _raise(self, report: SafetyReport, key: str, action: SafetyAction, t: float, message: str, severity: Severity, **data: object) -> None:
        """Escalate, logging only on the rising edge of the condition."""
        if key in self._active:
            report.action = max(report.action, action)
            return
        self._active.add(key)
        report.escalate(action, Event(t, "safety", message, severity, dict(data)))

    def _clear(self, key: str) -> None:
        self._active.discard(key)

    def _check(self, condition: bool, report: SafetyReport, key: str, action: SafetyAction, t: float, message: str, severity: Severity, **data: object) -> None:
        if condition:
            self._raise(report, key, action, t, message, severity, **data)
        else:
            self._clear(key)

    def _track_missing(self, name: str, present: bool, action: SafetyAction, t: float, report: SafetyReport) -> None:
        count = 0 if present else self._missing_counts.get(name, 0) + 1
        self._missing_counts[name] = count
        self._check(count >= self.missing_limit, report, f"lost:{name}", action, t, f"{name} sensor lost", Severity.CRITICAL if action >= SafetyAction.LAND else Severity.WARNING, sensor=name)

    def evaluate(self, sensors: SensorSnapshot, nav: NavState) -> SafetyReport:
        report = SafetyReport()
        t = sensors.timestamp
        c = self.config
        if sensors.battery is not None:
            soc = sensors.battery.state_of_charge
            self._check(soc <= c.battery_land_soc, report, "battery_land", SafetyAction.LAND, t, "battery critical", Severity.CRITICAL, soc=soc)
            self._check(c.battery_land_soc < soc <= c.battery_rtl_soc, report, "battery_rtl", SafetyAction.RTL, t, "battery low", Severity.WARNING, soc=soc)
        tilt = tilt_angle(nav.pose.roll, nav.pose.pitch)
        self._check(self.airborne and tilt > c.kill_tilt_rad, report, "tilt", SafetyAction.KILL, t, "attitude lost, motors killed", Severity.FATAL, tilt=tilt)
        self._check(nav.altitude > c.max_altitude_m, report, "altitude", SafetyAction.RTL, t, "max altitude exceeded", Severity.CRITICAL, altitude=nav.altitude)
        distance = math.hypot(nav.pose.x - self.home[0], nav.pose.y - self.home[1])
        self._check(distance > c.geofence_radius_m, report, "geofence", SafetyAction.RTL, t, "geofence breach", Severity.CRITICAL, distance=distance)
        self._check(self.airborne and not nav.position_valid, report, "gps", SafetyAction.LAND, t, "position lost", Severity.CRITICAL)
        timed_out = self.mission_start is not None and t - self.mission_start > c.max_mission_time_s
        self._check(timed_out, report, "timeout", SafetyAction.RTL, t, "mission timeout", Severity.CRITICAL)
        self._check_rc(sensors, t, report)
        self._track_missing("imu", sensors.imu is not None, SafetyAction.LAND, t, report)
        self._track_missing("baro", sensors.baro is not None, SafetyAction.WARN, t, report)
        for rule in self.extra_rules:
            rule(sensors, nav, self, report)
        if report.action is SafetyAction.RTL and not nav.position_valid:
            report.action = SafetyAction.LAND
        if report.action >= SafetyAction.RTL and report.action > self.latched:
            self.latched = report.action
        if self.latched > report.action:
            report.action = self.latched
        return report

    def _check_rc(self, sensors: SensorSnapshot, t: float, report: SafetyReport) -> None:
        if not self.config.rc_required:
            return
        link = sensors.rc is not None and sensors.rc.link_ok
        if link:
            self._rc_lost_since = None
        elif self._rc_lost_since is None:
            self._rc_lost_since = t
        lost = self._rc_lost_since is not None and t - self._rc_lost_since >= self.config.rc_timeout_s
        self._check(lost and self.airborne, report, "rc", SafetyAction.RTL, t, "RC link lost", Severity.CRITICAL)
