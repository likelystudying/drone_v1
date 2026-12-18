"""Pluggable autonomy and perception interfaces."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from pi_drone.types import NavState, SensorSnapshot, Setpoint


@dataclass
class Detection:
    """Something the perception layer found.

    ``kind`` is a free-form label (e.g. ``"ground"``, ``"geofence"``) and
    ``position`` is in the world NED frame when known.
    """

    kind: str
    confidence: float
    position: tuple[float, float, float] | None = None
    range_m: float | None = None
    bearing: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class Perception:
    timestamp: float
    detections: list[Detection] = field(default_factory=list)
    hazards: list[str] = field(default_factory=list)

    def of_kind(self, kind: str) -> list[Detection]:
        return [d for d in self.detections if d.kind == kind]

    def closest(self, kind: str | None = None) -> Detection | None:
        candidates = [d for d in self.detections if d.range_m is not None and (kind is None or d.kind == kind)]
        if not candidates:
            return None
        return min(candidates, key=lambda d: d.range_m)  # type: ignore[arg-type, return-value]

    def merge(self, other: "Perception") -> "Perception":
        return Perception(max(self.timestamp, other.timestamp), self.detections + other.detections, self.hazards + other.hazards)


class PerceptionModule(abc.ABC):
    name: str = "perception"

    @abc.abstractmethod
    def process(self, sensors: SensorSnapshot, nav: NavState) -> Perception: ...

    def reset(self) -> None:
        """Clear internal state between flights."""


@dataclass
class AutonomyContext:
    """Everything a policy may base its decision on."""

    time: float
    nav: NavState
    perception: Perception
    mission_elapsed: float = 0.0
    battery_soc: float | None = None
    landed: bool = False
    home: tuple[float, float, float] = (0.0, 0.0, 0.0)
    blackboard: dict[str, Any] = field(default_factory=dict)


@dataclass
class PolicyStatus:
    active_task: str | None = None
    progress: float = 0.0
    complete: bool = False
    failed: bool = False
    message: str = ""


class AutonomyPolicy(abc.ABC):
    name: str = "policy"

    @abc.abstractmethod
    def decide(self, context: AutonomyContext) -> Setpoint: ...

    @abc.abstractmethod
    def status(self) -> PolicyStatus: ...

    def start(self, context: AutonomyContext) -> None:
        """Called once when the vehicle enters MISSION mode."""

    def stop(self) -> None:
        """Called when the mission ends or is interrupted."""


class CompositePerception(PerceptionModule):
    """Runs several perception modules and merges their outputs."""

    name = "composite"

    def __init__(self, modules: list[PerceptionModule]) -> None:
        self.modules = list(modules)

    def process(self, sensors: SensorSnapshot, nav: NavState) -> Perception:
        result = Perception(sensors.timestamp)
        for module in self.modules:
            result = result.merge(module.process(sensors, nav))
        return result

    def reset(self) -> None:
        for module in self.modules:
            module.reset()
