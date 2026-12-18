"""Flight mode state machine with guarded transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from pi_drone.types import FlightMode

M = FlightMode

TRANSITIONS: dict[FlightMode, set[FlightMode]] = {
    M.BOOT: {M.IDLE, M.ABORT, M.SHUTDOWN},
    M.IDLE: {M.ARMED, M.SHUTDOWN},
    M.ARMED: {M.IDLE, M.MISSION, M.MANUAL, M.HOLD, M.ABORT},
    M.MISSION: {M.HOLD, M.RTL, M.LAND, M.MANUAL, M.ARMED, M.ABORT},
    M.MANUAL: {M.HOLD, M.RTL, M.LAND, M.MISSION, M.ARMED, M.ABORT},
    M.HOLD: {M.MISSION, M.MANUAL, M.RTL, M.LAND, M.ARMED, M.ABORT},
    M.RTL: {M.LAND, M.HOLD, M.MANUAL, M.ARMED, M.ABORT},
    M.LAND: {M.ARMED, M.HOLD, M.MANUAL, M.ABORT},
    M.ABORT: {M.IDLE, M.SHUTDOWN},
    M.SHUTDOWN: set(),
}

FLYING_MODES = frozenset({M.MISSION, M.MANUAL, M.HOLD, M.RTL, M.LAND})
MOTOR_MODES = FLYING_MODES | {M.ARMED}


class InvalidTransition(RuntimeError):
    pass


@dataclass
class Transition:
    time: float
    source: FlightMode
    target: FlightMode
    reason: str


Listener = Callable[[Transition], None]


class ModeStateMachine:
    def __init__(self, initial: FlightMode = FlightMode.BOOT) -> None:
        self.mode = initial
        self.entered_at = 0.0
        self.history: list[Transition] = []
        self._listeners: list[Listener] = []
        self._guards: dict[FlightMode, list[Callable[[], str | None]]] = {}

    def add_listener(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def add_guard(self, target: FlightMode, guard: Callable[[], str | None]) -> None:
        """A guard returns None to allow entering ``target`` or a reason to deny."""
        self._guards.setdefault(target, []).append(guard)

    def can_transition(self, target: FlightMode) -> bool:
        return target in TRANSITIONS[self.mode]

    def blocked_reason(self, target: FlightMode) -> str | None:
        if not self.can_transition(target):
            return f"{self.mode.value} -> {target.value} not allowed"
        for guard in self._guards.get(target, []):
            reason = guard()
            if reason:
                return reason
        return None

    def transition(self, target: FlightMode, time: float, reason: str = "") -> Transition:
        if target is self.mode:
            raise InvalidTransition(f"already in {target.value}")
        blocked = self.blocked_reason(target)
        if blocked:
            raise InvalidTransition(blocked)
        record = Transition(time, self.mode, target, reason)
        self.mode = target
        self.entered_at = time
        self.history.append(record)
        for listener in self._listeners:
            listener(record)
        return record

    def try_transition(self, target: FlightMode, time: float, reason: str = "") -> bool:
        try:
            self.transition(target, time, reason)
        except InvalidTransition:
            return False
        return True

    def time_in_mode(self, now: float) -> float:
        return now - self.entered_at

    @property
    def motors_enabled(self) -> bool:
        return self.mode in MOTOR_MODES

    @property
    def flying(self) -> bool:
        return self.mode in FLYING_MODES

    @property
    def terminal(self) -> bool:
        return self.mode is M.SHUTDOWN
