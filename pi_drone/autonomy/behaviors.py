"""Behaviors: small state machines that each execute one mission task."""

from __future__ import annotations

import abc
import enum
import math

import numpy as np

from pi_drone.autonomy.guidance import track_follow
from pi_drone.autonomy.interfaces import AutonomyContext
from pi_drone.mathutil import wrap_angle
from pi_drone.types import Setpoint


class BehaviorState(enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class Behavior(abc.ABC):
    name = "behavior"

    def __init__(self, timeout_s: float | None = None) -> None:
        self.state = BehaviorState.PENDING
        self.timeout_s = timeout_s
        self.started_at = 0.0
        self.message = ""

    def start(self, ctx: AutonomyContext) -> None:
        self.state = BehaviorState.RUNNING
        self.started_at = ctx.time
        self.on_start(ctx)

    def on_start(self, ctx: AutonomyContext) -> None:
        """Hook for subclasses."""

    def step(self, ctx: AutonomyContext) -> Setpoint:
        if self.state is BehaviorState.PENDING:
            self.start(ctx)
        if self.timeout_s is not None and ctx.time - self.started_at > self.timeout_s and self.state is BehaviorState.RUNNING:
            self.fail(f"{self.name} timed out")
        return self.update(ctx)

    @abc.abstractmethod
    def update(self, ctx: AutonomyContext) -> Setpoint: ...

    def finish(self) -> None:
        self.state = BehaviorState.DONE

    def fail(self, message: str) -> None:
        self.state = BehaviorState.FAILED
        self.message = message

    @property
    def done(self) -> bool:
        return self.state in (BehaviorState.DONE, BehaviorState.FAILED)

    def progress(self) -> float:
        return 1.0 if self.state is BehaviorState.DONE else 0.0


class Takeoff(Behavior):
    name = "takeoff"

    def __init__(self, altitude: float, tolerance: float = 0.4, timeout_s: float | None = 60.0) -> None:
        super().__init__(timeout_s)
        self.altitude = altitude
        self.tolerance = tolerance
        self.anchor = (0.0, 0.0)
        self.yaw = 0.0

    def on_start(self, ctx: AutonomyContext) -> None:
        self.anchor = (ctx.nav.pose.x, ctx.nav.pose.y)
        self.yaw = ctx.nav.pose.yaw

    def update(self, ctx: AutonomyContext) -> Setpoint:
        if abs(ctx.nav.altitude - self.altitude) < self.tolerance and abs(ctx.nav.velocity.vd) < 0.3:
            self.finish()
        return Setpoint(position=(self.anchor[0], self.anchor[1], -self.altitude), yaw=self.yaw)


class GoTo(Behavior):
    name = "goto"

    def __init__(self, x: float, y: float, altitude: float, speed: float, acceptance: float = 1.0, yaw: float | None = None, face_travel: bool = True, timeout_s: float | None = None) -> None:
        super().__init__(timeout_s)
        self.target = np.array([x, y, -altitude])
        self.speed = speed
        self.acceptance = acceptance
        self.yaw = yaw
        self.face_travel = face_travel
        self.start_point = np.zeros(3)
        self.total = 0.0
        self.remaining = 0.0

    def on_start(self, ctx: AutonomyContext) -> None:
        self.start_point = ctx.nav.pose.position()
        self.total = float(np.linalg.norm(self.target - self.start_point))
        self.remaining = self.total
        if self.yaw is None and self.face_travel and np.hypot(*(self.target - self.start_point)[:2]) > 2.0:
            delta = self.target - self.start_point
            self.yaw = math.atan2(delta[1], delta[0])

    def update(self, ctx: AutonomyContext) -> Setpoint:
        command = track_follow(self.start_point, self.target, ctx.nav.pose.position(), self.speed)
        self.remaining = command.distance_to_go
        if self.remaining < self.acceptance:
            self.finish()
        return Setpoint(position=command.position, velocity=command.velocity, yaw=self.yaw)

    def progress(self) -> float:
        if self.total <= 0:
            return 1.0
        return max(0.0, min(1.0, 1.0 - self.remaining / self.total))


class Loiter(Behavior):
    name = "loiter"

    def __init__(self, duration: float, timeout_s: float | None = None) -> None:
        super().__init__(timeout_s)
        self.duration = duration
        self.anchor = (0.0, 0.0, 0.0)
        self.yaw = 0.0

    def on_start(self, ctx: AutonomyContext) -> None:
        p = ctx.nav.pose
        self.anchor = (p.x, p.y, p.z)
        self.yaw = p.yaw

    def update(self, ctx: AutonomyContext) -> Setpoint:
        if ctx.time - self.started_at >= self.duration:
            self.finish()
        return Setpoint(position=self.anchor, yaw=self.yaw)

    def progress(self) -> float:
        return 1.0 if self.state is BehaviorState.DONE else 0.0


class TurnTo(Behavior):
    name = "yaw"

    def __init__(self, heading: float, tolerance: float = 0.05, timeout_s: float | None = 30.0) -> None:
        super().__init__(timeout_s)
        self.heading = wrap_angle(heading)
        self.tolerance = tolerance
        self.anchor = (0.0, 0.0, 0.0)

    def on_start(self, ctx: AutonomyContext) -> None:
        p = ctx.nav.pose
        self.anchor = (p.x, p.y, p.z)

    def update(self, ctx: AutonomyContext) -> Setpoint:
        if abs(wrap_angle(self.heading - ctx.nav.pose.yaw)) < self.tolerance:
            self.finish()
        return Setpoint(position=self.anchor, yaw=self.heading)


class Land(Behavior):
    """Descend at ``speed`` over the current position, slowing near the ground."""

    name = "land"

    def __init__(self, speed: float = 0.7, final_speed: float = 0.35, flare_agl: float = 2.0, timeout_s: float | None = 180.0) -> None:
        super().__init__(timeout_s)
        self.speed = speed
        self.final_speed = final_speed
        self.flare_agl = flare_agl
        self.anchor = (0.0, 0.0)
        self.yaw = 0.0

    def on_start(self, ctx: AutonomyContext) -> None:
        self.anchor = (ctx.nav.pose.x, ctx.nav.pose.y)
        self.yaw = ctx.nav.pose.yaw

    def descent_rate(self, ctx: AutonomyContext) -> float:
        height = ctx.nav.altitude_agl if ctx.nav.altitude_agl is not None else ctx.nav.altitude
        return self.final_speed if height < self.flare_agl else self.speed

    def update(self, ctx: AutonomyContext) -> Setpoint:
        if ctx.landed and ctx.time - self.started_at > 1.0:
            self.finish()
            return Setpoint.idle_motors()
        x, y = self.anchor
        n_err, e_err = x - ctx.nav.pose.x, y - ctx.nav.pose.y
        if not ctx.nav.position_valid:
            n_err = e_err = 0.0
        return Setpoint(velocity=(n_err, e_err, self.descent_rate(ctx)), yaw=self.yaw)


class ReturnToLaunch(Behavior):
    """Climb to the return altitude, fly home, then land."""

    name = "rtl"

    def __init__(self, altitude: float, speed: float, land_speed: float = 0.7, acceptance: float = 1.0) -> None:
        super().__init__(None)
        self.altitude = altitude
        self.speed = speed
        self.land_speed = land_speed
        self.acceptance = acceptance
        self.phase = "climb"
        self.child: Behavior | None = None

    def on_start(self, ctx: AutonomyContext) -> None:
        climb_to = max(self.altitude, ctx.nav.altitude)
        p = ctx.nav.pose
        self.phase = "climb"
        self.child = GoTo(p.x, p.y, climb_to, self.speed, acceptance=0.5, face_travel=False)
        self._return_altitude = climb_to

    def update(self, ctx: AutonomyContext) -> Setpoint:
        assert self.child is not None
        setpoint = self.child.step(ctx)
        if self.child.state is BehaviorState.FAILED:
            self.fail(self.child.message)
        elif self.child.state is BehaviorState.DONE:
            if self.phase == "climb":
                self.phase = "return"
                hx, hy, _ = ctx.home
                self.child = GoTo(hx, hy, self._return_altitude, self.speed, self.acceptance)
            elif self.phase == "return":
                self.phase = "land"
                self.child = Land(self.land_speed)
            else:
                self.finish()
        return setpoint
