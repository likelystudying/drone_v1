"""On-vehicle software: the flight stack that would run on the Raspberry Pi.

``Vehicle`` only talks to hardware through the HAL interfaces, so the same
class drives either mock devices (simulation) or real drivers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from pi_drone.autonomy.behaviors import Behavior, Land, ReturnToLaunch
from pi_drone.autonomy.interfaces import AutonomyContext, AutonomyPolicy, Perception, PerceptionModule
from pi_drone.autonomy.perception import NullPerception
from pi_drone.comms.protocol import Command, CommandKind, CommandQueue
from pi_drone.config import DroneConfig
from pi_drone.control.autopilot import Autopilot
from pi_drone.control.land_detector import LandDetector
from pi_drone.hal.interfaces import DeviceError
from pi_drone.hal.registry import DeviceRegistry
from pi_drone.navigation.estimator import Estimator, InsEstimator
from pi_drone.runtime.state_machine import FLYING_MODES, ModeStateMachine, Transition
from pi_drone.safety.monitor import SafetyAction, SafetyMonitor
from pi_drone.safety.watchdog import Watchdog
from pi_drone.telemetry.recorder import EventLog, TelemetryFrame, TelemetryRecorder
from pi_drone.types import FlightMode, NavState, Pose, SensorSnapshot, Setpoint, Severity, Velocity

M = FlightMode

# RC channel layout (AETR): roll, pitch, throttle, yaw.
RC_ROLL, RC_PITCH, RC_THROTTLE, RC_YAW = 0, 1, 2, 3


@dataclass
class TickResult:
    time: float
    mode: FlightMode
    nav: NavState
    setpoint: Setpoint
    throttles: list[float] = field(default_factory=list)
    safety: SafetyAction = SafetyAction.NONE
    landed: bool = True


class Vehicle:
    def __init__(
        self,
        config: DroneConfig,
        devices: DeviceRegistry,
        clock: Callable[[], float],
        estimator: Estimator | None = None,
        perception: PerceptionModule | None = None,
        policy: AutonomyPolicy | None = None,
    ) -> None:
        self.config = config
        self.devices = devices
        self.clock = clock
        self.estimator = estimator or InsEstimator(config)
        self.perception = perception or NullPerception()
        self.policy = policy
        self.autopilot = Autopilot(config)
        self.land_detector = LandDetector(config.hover_thrust_n)
        self.safety = SafetyMonitor(config.safety)
        self.modes = ModeStateMachine()
        self.events = EventLog()
        self.telemetry = TelemetryRecorder()
        self.commands = CommandQueue()
        self.watchdog = Watchdog(config.safety.watchdog_timeout_s, clock)
        self.manual_setpoint = Setpoint(velocity=(0.0, 0.0, 0.0))
        self.manual_source = "rc"
        self.last_nav = NavState(0.0, Pose(), Velocity())
        self.last_perception = Perception(0.0)
        self.last_sensors = SensorSnapshot(0.0)
        self.last_setpoint = Setpoint.idle_motors()
        self.mission_start: float | None = None
        self.home = (0.0, 0.0, 0.0)
        self.blackboard: dict[str, object] = {}
        self.truth_hook: Callable[[], Pose] | None = None
        self.mode_behavior: Behavior | None = None
        self.hold_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.hold_yaw = 0.0
        self._motor_order = {m.name: i for i, m in enumerate(config.motors)}
        self.modes.add_listener(self._on_transition)
        self.modes.add_guard(M.ARMED, self._arm_guard)
        self.modes.add_guard(M.MISSION, self._mission_guard)

    # -- mode handling -------------------------------------------------
    @property
    def mode(self) -> FlightMode:
        return self.modes.mode

    @property
    def landed(self) -> bool:
        return self.land_detector.landed

    def _on_transition(self, transition: Transition) -> None:
        self.events.log(transition.time, "modes", f"{transition.source.value} -> {transition.target.value}", Severity.INFO, reason=transition.reason)
        target = transition.target
        pose = self.last_nav.pose
        self.mode_behavior = None
        if target is M.HOLD:
            self.hold_position = (pose.x, pose.y, pose.z)
            self.hold_yaw = pose.yaw
        elif target is M.RTL:
            self.mode_behavior = ReturnToLaunch(self.config.safety.rtl_altitude_m, 5.0, self.config.safety.land_speed_mps)
        elif target is M.LAND:
            self.mode_behavior = Land(self.config.safety.land_speed_mps)
        elif target in (M.IDLE, M.ABORT):
            self.devices.stop_motors()
            self.autopilot.reset()
        if target is M.IDLE:
            self.safety.reset()
            self.mission_start = None
        if transition.source is M.MISSION and self.policy is not None:
            self.policy.stop()

    def _arm_guard(self) -> str | None:
        if self.mode is not M.IDLE:
            return None  # returning to ARMED after landing is always allowed
        unhealthy = [d.name for d in self.devices if not d.healthy]
        if unhealthy:
            return f"unhealthy devices: {unhealthy}"
        if not self.last_nav.attitude_valid:
            return "attitude estimate not ready"
        if self.devices.gps is not None and not self.last_nav.position_valid:
            return "no GPS position"
        battery = self.last_sensors.battery
        if battery is not None and battery.state_of_charge <= self.config.safety.battery_rtl_soc:
            return "battery too low to arm"
        if self.safety.latched >= SafetyAction.RTL:
            return f"failsafe latched: {self.safety.latched.name}"
        return None

    def _mission_guard(self) -> str | None:
        if self.policy is None:
            return "no autonomy policy loaded"
        return None

    def boot(self) -> list[str]:
        failed = self.devices.open_all()
        now = self.clock()
        for name in failed:
            self.events.log(now, "hal", f"device {name} failed to open", Severity.CRITICAL)
        self.modes.transition(M.IDLE, now, "boot complete")
        self.watchdog.reset()
        return failed

    def shutdown(self) -> None:
        self.devices.close_all()
        if self.mode is M.SHUTDOWN:
            return
        now = self.clock()
        if self.mode not in (M.IDLE, M.ABORT, M.BOOT):
            self.modes.transition(M.ABORT, now, "shutdown requested while active")
        self.modes.transition(M.SHUTDOWN, now, "shutdown")

    def arm(self) -> bool:
        ok = self.modes.try_transition(M.ARMED, self.clock(), "operator")
        if ok:
            self.home = (self.last_nav.pose.x, self.last_nav.pose.y, self.last_nav.pose.z)
            self.safety.home = self.home[:2]
            self.land_detector.reset(True)
        else:
            reason = self.modes.blocked_reason(M.ARMED)
            self.events.log(self.clock(), "modes", f"arming refused: {reason}", Severity.WARNING)
        return ok

    def disarm(self) -> bool:
        if self.modes.flying and not self.landed:
            return False
        return self.modes.try_transition(M.IDLE, self.clock(), "operator")

    def start_mission(self) -> bool:
        now = self.clock()
        if not self.modes.try_transition(M.MISSION, now, "operator"):
            return False
        assert self.policy is not None
        self.mission_start = now
        self.safety.start_mission(now)
        self.perception.reset()
        self.policy.start(self._context(now))
        return True

    def handle_command(self, command: Command) -> bool:
        kind = command.kind
        now = self.clock()
        simple = {CommandKind.HOLD: M.HOLD, CommandKind.RTL: M.RTL, CommandKind.LAND: M.LAND, CommandKind.KILL: M.ABORT}
        if kind is CommandKind.ARM:
            return self.arm()
        if kind is CommandKind.DISARM:
            return self.disarm()
        if kind is CommandKind.START_MISSION:
            return self.start_mission()
        if kind in simple:
            return self.modes.try_transition(simple[kind], now, f"operator {kind.value}")
        if kind is CommandKind.MANUAL:
            a = command.args
            self.manual_setpoint = Setpoint(velocity=(float(a.get("vn", 0.0)), float(a.get("ve", 0.0)), float(a.get("vd", 0.0))), yaw_rate=a.get("yaw_rate"))
            self.manual_source = "gcs"
            if self.mode is not M.MANUAL:
                return self.modes.try_transition(M.MANUAL, now, "operator manual")
            return True
        if kind is CommandKind.PING:
            self.events.log(now, "comms", "ping")
            return True
        if kind is CommandKind.SET_PARAM:
            self.blackboard[str(command.args["name"])] = command.args["value"]
            return True
        return False

    # -- sensing -------------------------------------------------------
    def read_sensors(self) -> SensorSnapshot:
        snapshot = SensorSnapshot(self.clock())
        reads = {
            "imu": self.devices.imu,
            "mag": self.devices.mag,
            "baro": self.devices.baro,
            "gps": self.devices.gps,
            "battery": self.devices.battery,
            "rangefinder": self.devices.rangefinder,
            "rc": self.devices.rc,
        }
        for field_name, device in reads.items():
            if device is None or not device.healthy:
                continue
            try:
                setattr(snapshot, field_name, device.read())  # type: ignore[attr-defined]
            except DeviceError as exc:
                device.error_count += 1
                if device.error_count % 1000 == 1:
                    self.events.log(snapshot.timestamp, "hal", str(exc), Severity.WARNING, device=device.name)
        return snapshot

    def _context(self, now: float) -> AutonomyContext:
        soc = self.last_sensors.battery.state_of_charge if self.last_sensors.battery else None
        elapsed = now - self.mission_start if self.mission_start is not None else 0.0
        return AutonomyContext(now, self.last_nav, self.last_perception, elapsed, soc, self.landed, self.home, self.blackboard)

    # -- decision ------------------------------------------------------
    def _apply_safety(self, action: SafetyAction, now: float) -> None:
        mode = self.mode
        if action is SafetyAction.KILL and self.modes.motors_enabled:
            self.modes.try_transition(M.ABORT, now, "failsafe kill")
        elif action is SafetyAction.LAND and self.modes.flying and mode is not M.LAND:
            self.modes.try_transition(M.LAND, now, "failsafe land")
        elif action is SafetyAction.RTL and self.modes.flying and mode not in (M.RTL, M.LAND):
            self.modes.try_transition(M.RTL, now, "failsafe rtl")

    def _manual_setpoint(self) -> Setpoint:
        """Ground-station velocity command, unless the pilot moves the sticks (RC overrides)."""
        rc = self.last_sensors.rc
        if rc is None or not rc.link_ok:
            return self.manual_setpoint
        if self.manual_source == "gcs" and max(abs(rc.channel(i)) for i in range(4)) < 0.05:
            return self.manual_setpoint
        self.manual_source = "rc"
        c = self.config.control
        yaw = self.last_nav.pose.yaw
        fwd, right = rc.channel(RC_PITCH) * 5.0, rc.channel(RC_ROLL) * 5.0
        vn = math.cos(yaw) * fwd - math.sin(yaw) * right
        ve = math.sin(yaw) * fwd + math.cos(yaw) * right
        throttle = rc.channel(RC_THROTTLE)
        vd = -throttle * c.max_speed_up if throttle > 0 else -throttle * c.max_speed_down
        if abs(throttle) < 0.05:
            vd = 0.0
        return Setpoint(velocity=(vn, ve, vd), yaw_rate=rc.channel(RC_YAW) * c.max_rate_yaw)

    def _run_mode_behavior(self, now: float) -> Setpoint:
        assert self.mode_behavior is not None
        ctx = self._context(now)
        setpoint = self.mode_behavior.step(ctx)
        if self.mode_behavior.done:
            self.modes.try_transition(M.ARMED, now, f"{self.mode.value} complete")
        return setpoint

    def _select_setpoint(self, now: float) -> Setpoint:
        mode = self.mode
        if mode is M.MISSION and self.policy is not None:
            setpoint = self.policy.decide(self._context(now))
            status = self.policy.status()
            if status.failed:
                self.events.log(now, "autonomy", status.message or "mission failed", Severity.CRITICAL)
                self.modes.try_transition(M.RTL, now, "mission failed")
            elif status.complete:
                self.events.log(now, "autonomy", "mission complete")
                self.modes.try_transition(M.ARMED if self.landed else M.HOLD, now, "mission complete")
            return setpoint
        if mode is M.MANUAL:
            return self._manual_setpoint()
        if mode is M.HOLD:
            return Setpoint(position=self.hold_position, yaw=self.hold_yaw)
        if mode in (M.RTL, M.LAND) and self.mode_behavior is not None:
            return self._run_mode_behavior(now)
        return Setpoint.idle_motors()

    def _just_landed(self) -> bool:
        history = self.modes.history
        return bool(history) and history[-1].source in FLYING_MODES

    # -- actuation -----------------------------------------------------
    def _drive(self, setpoint: Setpoint, dt: float) -> list[float]:
        n = len(self.config.motors)
        if not self.modes.motors_enabled:
            self.devices.stop_motors()
            self.autopilot.reset()
            return [0.0] * n
        battery = self.last_sensors.battery
        if battery is not None:
            self.autopilot.mixer.set_voltage(battery.voltage, self.config.battery.cells * self.config.battery.cell_full_v)
        output = self.autopilot.compute(setpoint, self.last_nav, dt)
        throttles = output.throttles
        for motor in self.devices.motors:
            index = self._motor_order.get(motor.name)
            if index is None or not motor.healthy:
                continue
            try:
                motor.set_throttle(throttles[index])
            except DeviceError as exc:
                self.events.log(self.clock(), "hal", str(exc), Severity.CRITICAL, device=motor.name)
        return throttles

    def tick(self, dt: float) -> TickResult:
        now = self.clock()
        while (command := self.commands.pop()) is not None:
            if not self.handle_command(command):
                self.events.log(now, "comms", f"command {command.kind.value} rejected in {self.mode.value}", Severity.WARNING)
        sensors = self.read_sensors()
        self.last_sensors = sensors
        self.last_nav = self.estimator.update(sensors, dt)
        thrust = self.autopilot.last.attitude.thrust_n if self.autopilot.last and self.modes.motors_enabled else 0.0
        self.land_detector.update(now, self.last_nav.velocity.vd, self.last_nav.altitude_agl, thrust)
        self.safety.airborne = self.modes.flying and not self.landed
        report = self.safety.evaluate(sensors, self.last_nav)
        self.events.extend(report.events)
        self._apply_safety(report.action, now)
        self.last_perception = self.perception.process(sensors, self.last_nav)
        setpoint = self._select_setpoint(now)
        if self.mode is M.ARMED and self.landed and self._just_landed() and self.modes.time_in_mode(now) > self.config.safety.auto_disarm_s:
            self.modes.try_transition(M.IDLE, now, "auto disarm")
        throttles = self._drive(setpoint, dt)
        self.last_setpoint = setpoint
        self.watchdog.kick()
        self._record(now, setpoint)
        return TickResult(now, self.mode, self.last_nav, setpoint, throttles, report.action, self.landed)

    def _record(self, now: float, setpoint: Setpoint) -> None:
        nav = self.last_nav
        truth = self.truth_hook() if self.truth_hook else None
        battery = self.last_sensors.battery
        task = self.policy.status().active_task if self.policy is not None and self.mode is M.MISSION else None
        sp = setpoint.position
        thrust = self.autopilot.last.attitude.thrust_n if self.autopilot.last else 0.0
        self.telemetry.record(
            TelemetryFrame(
                now, self.mode.value, nav.pose.x, nav.pose.y, nav.altitude, nav.pose.roll, nav.pose.pitch, nav.pose.yaw,
                nav.velocity.vn, nav.velocity.ve, nav.velocity.vd, nav.altitude_agl,
                battery.state_of_charge if battery else None, battery.voltage if battery else None, thrust,
                sp[0] if sp else None, sp[1] if sp else None, -sp[2] if sp else None,
                truth.x if truth else None, truth.y if truth else None, truth.altitude if truth else None, task,
            )
        )
