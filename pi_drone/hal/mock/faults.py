"""Fault injection for exercising failure handling in simulation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Fault:
    device: str
    kind: str
    start_time: float
    end_time: float | None = None
    magnitude: float = 0.0

    def active(self, t: float) -> bool:
        if t < self.start_time:
            return False
        return self.end_time is None or t < self.end_time


KINDS = {
    "dropout",  # device returns nothing / raises
    "stuck",  # device repeats its last value
    "bias",  # constant offset added (units of the reading)
    "noise",  # extra white noise, magnitude = standard deviation
    "dead",  # device fails permanently (motor produces no thrust)
    "degraded",  # motor thrust reduced by magnitude (0..1)
    "jump",  # GPS position jumps north by magnitude metres
}


@dataclass
class FaultInjector:
    faults: list[Fault] = field(default_factory=list)

    def add(self, device: str, kind: str, start_time: float, end_time: float | None = None, magnitude: float = 0.0) -> Fault:
        if kind not in KINDS:
            raise ValueError(f"unknown fault kind {kind!r}; expected one of {sorted(KINDS)}")
        if end_time is not None and end_time <= start_time:
            raise ValueError("end_time must be after start_time")
        fault = Fault(device, kind, start_time, end_time, magnitude)
        self.faults.append(fault)
        return fault

    def active(self, device: str, t: float) -> list[Fault]:
        return [f for f in self.faults if f.device == device and f.active(t)]

    def has(self, device: str, kind: str, t: float) -> bool:
        return any(f.kind == kind for f in self.active(device, t))

    def magnitude(self, device: str, kind: str, t: float) -> float:
        return sum(f.magnitude for f in self.active(device, t) if f.kind == kind)

    def clear(self) -> None:
        self.faults.clear()
