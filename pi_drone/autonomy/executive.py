"""Mission executive: runs tasks in order and reacts to hazards and energy."""

from __future__ import annotations

import math
from collections import deque

from pi_drone.autonomy.behaviors import Behavior, BehaviorState, GoTo, Land, Loiter, ReturnToLaunch, Takeoff, TurnTo
from pi_drone.autonomy.interfaces import AutonomyContext, AutonomyPolicy, PolicyStatus
from pi_drone.autonomy.mission import Mission, Task, TaskKind
from pi_drone.types import Setpoint


class EnergyMonitor:
    """Estimates whether the remaining charge still covers a return home.

    The discharge rate is a smoothed d(SoC)/dt; time to return is horizontal
    distance over cruise speed plus descent time.  ``margin`` is a multiplier
    and ``reserve_soc`` is never planned to be used.
    """

    def __init__(self, cruise_speed: float, land_speed: float = 0.7, reserve_soc: float = 0.1, margin: float = 1.3) -> None:
        self.cruise_speed = cruise_speed
        self.land_speed = land_speed
        self.reserve_soc = reserve_soc
        self.margin = margin
        self.rate: float | None = None
        self._last: tuple[float, float] | None = None

    def update(self, t: float, soc: float | None) -> None:
        if soc is None:
            return
        if self._last is not None:
            t0, s0 = self._last
            if t - t0 >= 1.0:
                raw = max(0.0, (s0 - soc) / (t - t0))
                self.rate = raw if self.rate is None else 0.8 * self.rate + 0.2 * raw
                self._last = (t, soc)
        else:
            self._last = (t, soc)

    def time_remaining(self, soc: float) -> float:
        if not self.rate:
            return math.inf
        return max(0.0, soc - self.reserve_soc) / self.rate

    def time_to_home(self, ctx: AutonomyContext) -> float:
        hx, hy, _ = ctx.home
        distance = math.hypot(ctx.nav.pose.x - hx, ctx.nav.pose.y - hy)
        return distance / max(self.cruise_speed, 0.1) + max(ctx.nav.altitude, 0.0) / self.land_speed

    def must_return(self, ctx: AutonomyContext) -> bool:
        if ctx.battery_soc is None:
            return False
        return self.time_remaining(ctx.battery_soc) < self.margin * self.time_to_home(ctx)


class MissionExecutive(AutonomyPolicy):
    name = "executive"

    def __init__(self, mission: Mission, rtl_altitude: float = 15.0, land_speed: float = 0.7, climb_on_terrain_m: float = 5.0, energy_check: bool = True) -> None:
        self.mission = mission.expand()
        self.rtl_altitude = rtl_altitude
        self.land_speed = land_speed
        self.climb_on_terrain_m = climb_on_terrain_m
        self.queue: deque[Task] = deque(self.mission.tasks)
        self.current: Behavior | None = None
        self.current_task: Task | None = None
        self.completed: list[str] = []
        self.altitude = mission.default_altitude
        self.terrain_offset = 0.0
        self.energy = EnergyMonitor(mission.default_speed, land_speed) if energy_check else None
        self.returning = False
        self._terrain_warned = False
        self._status = PolicyStatus()

    def start(self, context: AutonomyContext) -> None:
        self.queue = deque(self.mission.tasks)
        self.completed.clear()
        self.current = None
        self.returning = False
        self.terrain_offset = 0.0
        self._terrain_warned = False
        self._status = PolicyStatus(message="started")

    def _build(self, task: Task) -> Behavior:
        m = self.mission
        if task.kind is TaskKind.TAKEOFF:
            self.altitude = task.get("altitude")
            return Takeoff(self.altitude, timeout_s=task.timeout_s or 60.0)
        if task.kind is TaskKind.GOTO:
            self.altitude = task.get("altitude", self.altitude)
            return GoTo(task.get("x"), task.get("y"), self.altitude + self.terrain_offset, task.get("speed", m.default_speed), m.acceptance_radius, task.get("yaw"), timeout_s=task.timeout_s)
        if task.kind is TaskKind.LOITER:
            return Loiter(task.get("duration"), task.timeout_s)
        if task.kind is TaskKind.YAW:
            return TurnTo(task.get("heading"), timeout_s=task.timeout_s or 30.0)
        if task.kind is TaskKind.LAND:
            return Land(task.get("speed", self.land_speed), timeout_s=task.timeout_s or 180.0)
        if task.kind is TaskKind.RTL:
            return ReturnToLaunch(task.get("altitude", self.rtl_altitude), task.get("speed", m.default_speed), self.land_speed)
        raise ValueError(f"task kind {task.kind.value} must be expanded before execution")

    def _next(self, ctx: AutonomyContext) -> bool:
        if not self.queue:
            return False
        self.current_task = self.queue.popleft()
        self.current = self._build(self.current_task)
        self.current.start(ctx)
        return True

    def _handle_hazards(self, ctx: AutonomyContext) -> None:
        """Climb once per terrain warning (on its rising edge), then re-plan the leg."""
        terrain = "terrain_close" in ctx.perception.hazards
        rising = terrain and not self._terrain_warned
        self._terrain_warned = terrain
        if rising and isinstance(self.current, GoTo):
            self.terrain_offset += self.climb_on_terrain_m
            self.current.target[2] -= self.climb_on_terrain_m
            self.current.start_point = ctx.nav.pose.position()  # re-plan the leg from here
            ctx.blackboard["terrain_climbs"] = int(ctx.blackboard.get("terrain_climbs", 0)) + 1

    def _check_energy(self, ctx: AutonomyContext) -> None:
        if self.energy is None or self.returning:
            return
        self.energy.update(ctx.time, ctx.battery_soc)
        if ctx.nav.altitude > 1.0 and self.energy.must_return(ctx):
            self.returning = True
            self.queue.clear()
            self.current_task = Task(TaskKind.RTL, name="energy_rtl")
            self.current = ReturnToLaunch(self.rtl_altitude, self.mission.default_speed, self.land_speed)
            self.current.start(ctx)
            ctx.blackboard["energy_rtl"] = True

    def decide(self, context: AutonomyContext) -> Setpoint:
        if self._status.complete or self._status.failed:
            return self._hold(context)
        self._check_energy(context)
        if self.current is None and not self._next(context):
            self._status = PolicyStatus(None, 1.0, True, message="no tasks")
            return self._hold(context)
        assert self.current is not None and self.current_task is not None
        self._handle_hazards(context)
        setpoint = self.current.step(context)
        if self.current.state is BehaviorState.FAILED:
            self._status = PolicyStatus(self.current_task.name, self.progress(), failed=True, message=self.current.message)
            return setpoint
        if self.current.state is BehaviorState.DONE:
            self.completed.append(self.current_task.name)
            self.current = None
            if not self.queue:
                self._status = PolicyStatus(self.current_task.name, 1.0, complete=True, message="mission complete")
                return setpoint
        self._status = PolicyStatus(self.current_task.name, self.progress(), message="running")
        return setpoint

    def _hold(self, ctx: AutonomyContext) -> Setpoint:
        if ctx.landed:
            return Setpoint.idle_motors()
        p = ctx.nav.pose
        return Setpoint.hold_at(p.x, p.y, p.z, p.yaw)

    def progress(self) -> float:
        total = len(self.mission.tasks)
        return len(self.completed) / total if total else 1.0

    def status(self) -> PolicyStatus:
        return self._status


class HoverPolicy(AutonomyPolicy):
    """Take off, hover in place for ``duration`` seconds, then land."""

    name = "hover"

    def __init__(self, altitude: float = 5.0, duration: float = 10.0) -> None:
        mission = Mission("hover", default_altitude=altitude)
        mission.add(Task(TaskKind.TAKEOFF, {"altitude": altitude}))
        mission.add(Task(TaskKind.LOITER, {"duration": duration}))
        mission.add(Task(TaskKind.LAND))
        self.inner = MissionExecutive(mission, energy_check=False)

    def start(self, context: AutonomyContext) -> None:
        self.inner.start(context)

    def decide(self, context: AutonomyContext) -> Setpoint:
        return self.inner.decide(context)

    def status(self) -> PolicyStatus:
        return self.inner.status()
