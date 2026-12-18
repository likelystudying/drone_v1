"""Mission description: an ordered list of tasks, loadable from JSON.

Coordinates are local north/east metres from home; altitudes are metres
above home (positive up), converted to NED only inside guidance.
"""

from __future__ import annotations

import enum
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pi_drone.autonomy.guidance import lawnmower, orbit_points, path_length


class MissionError(ValueError):
    pass


class TaskKind(enum.Enum):
    TAKEOFF = "takeoff"
    GOTO = "goto"
    LOITER = "loiter"
    ORBIT = "orbit"
    SURVEY = "survey"
    YAW = "yaw"
    LAND = "land"
    RTL = "rtl"


@dataclass
class Task:
    kind: TaskKind
    params: dict[str, Any] = field(default_factory=dict)
    timeout_s: float | None = None
    name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.kind.value
        _validate_task(self)

    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"kind": self.kind.value, "params": dict(self.params), "name": self.name}
        if self.timeout_s is not None:
            data["timeout_s"] = self.timeout_s
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        try:
            kind = TaskKind(data["kind"])
        except (KeyError, ValueError) as exc:
            raise MissionError(f"invalid task kind in {data!r}") from exc
        return cls(kind, dict(data.get("params", {})), data.get("timeout_s"), data.get("name", ""))


_REQUIRED: dict[TaskKind, tuple[str, ...]] = {
    TaskKind.TAKEOFF: ("altitude",),
    TaskKind.GOTO: ("x", "y"),
    TaskKind.LOITER: ("duration",),
    TaskKind.ORBIT: ("center", "radius"),
    TaskKind.SURVEY: ("origin", "width", "height", "spacing"),
    TaskKind.YAW: ("heading",),
    TaskKind.LAND: (),
    TaskKind.RTL: (),
}


def _validate_task(task: Task) -> None:
    missing = [k for k in _REQUIRED[task.kind] if k not in task.params]
    if missing:
        raise MissionError(f"task {task.name!r} missing params: {missing}")
    if task.timeout_s is not None and task.timeout_s <= 0:
        raise MissionError("timeout_s must be positive")
    altitude = task.params.get("altitude")
    if altitude is not None and altitude <= 0:
        raise MissionError("altitude must be positive")
    for key in ("duration", "radius", "speed", "spacing", "laps"):
        value = task.params.get(key)
        if value is not None and value <= 0:
            raise MissionError(f"{key} must be positive")


@dataclass
class Mission:
    name: str
    tasks: list[Task] = field(default_factory=list)
    default_altitude: float = 10.0
    default_speed: float = 4.0
    acceptance_radius: float = 1.0

    def add(self, task: Task) -> "Mission":
        self.tasks.append(task)
        return self

    def __len__(self) -> int:
        return len(self.tasks)

    def expand(self) -> "Mission":
        """Replace SURVEY and ORBIT tasks with explicit GOTO tasks."""
        expanded: list[Task] = []
        for task in self.tasks:
            altitude = task.get("altitude", self.default_altitude)
            speed = task.get("speed", self.default_speed)
            if task.kind is TaskKind.SURVEY:
                points = lawnmower(tuple(task.get("origin")), task.get("width"), task.get("height"), task.get("spacing"), task.get("heading", 0.0))
            elif task.kind is TaskKind.ORBIT:
                laps = int(task.get("laps", 1))
                ring = orbit_points(tuple(task.get("center")), task.get("radius"), int(task.get("points", 16)), clockwise=task.get("clockwise", True))
                points = ring * laps + ring[:1]
            else:
                expanded.append(task)
                continue
            for i, (x, y) in enumerate(points):
                expanded.append(Task(TaskKind.GOTO, {"x": x, "y": y, "altitude": altitude, "speed": speed}, name=f"{task.name}[{i}]"))
        return Mission(self.name, expanded, self.default_altitude, self.default_speed, self.acceptance_radius)

    def waypoints(self) -> list[tuple[float, float, float]]:
        points: list[tuple[float, float, float]] = []
        altitude = 0.0
        for task in self.expand().tasks:
            if task.kind is TaskKind.TAKEOFF:
                altitude = task.get("altitude")
                last = points[-1] if points else (0.0, 0.0, 0.0)
                points.append((last[0], last[1], altitude))
            elif task.kind is TaskKind.GOTO:
                altitude = task.get("altitude", self.default_altitude)
                points.append((task.get("x"), task.get("y"), altitude))
        return points

    def estimated_distance(self, start: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> float:
        return path_length([start, *self.waypoints()])

    def estimated_duration(self, start: tuple[float, float, float] = (0.0, 0.0, 0.0), climb_rate: float = 2.0, land_rate: float = 0.7) -> float:
        waypoints = self.waypoints()
        travel = self.estimated_distance(start) / max(self.default_speed, 1e-3)
        holds = sum(t.get("duration", 0.0) for t in self.tasks if t.kind is TaskKind.LOITER)
        landing = 0.0
        if any(t.kind in (TaskKind.LAND, TaskKind.RTL) for t in self.tasks) and waypoints:
            landing = waypoints[-1][2] / land_rate
            if any(t.kind is TaskKind.RTL for t in self.tasks):
                landing += math.hypot(waypoints[-1][0], waypoints[-1][1]) / max(self.default_speed, 1e-3)
        return travel + holds + landing

    def validate_against(self, max_altitude: float, geofence_radius: float) -> list[str]:
        problems: list[str] = []
        for x, y, altitude in self.waypoints():
            if altitude > max_altitude:
                problems.append(f"waypoint ({x:.1f}, {y:.1f}) altitude {altitude:.1f} exceeds {max_altitude:.1f}")
            if math.hypot(x, y) > geofence_radius:
                problems.append(f"waypoint ({x:.1f}, {y:.1f}) outside geofence radius {geofence_radius:.1f}")
        if self.tasks and self.tasks[0].kind is not TaskKind.TAKEOFF:
            problems.append("mission must start with a takeoff task")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "default_altitude": self.default_altitude,
            "default_speed": self.default_speed,
            "acceptance_radius": self.acceptance_radius,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Mission":
        if "name" not in data:
            raise MissionError("mission requires a name")
        tasks = [Task.from_dict(t) for t in data.get("tasks", [])]
        mission = cls(data["name"], tasks, data.get("default_altitude", 10.0), data.get("default_speed", 4.0), data.get("acceptance_radius", 1.0))
        if mission.acceptance_radius <= 0:
            raise MissionError("acceptance_radius must be positive")
        if mission.default_speed <= 0 or mission.default_altitude <= 0:
            raise MissionError("default_speed and default_altitude must be positive")
        return mission

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Mission":
        return cls.from_dict(json.loads(Path(path).read_text()))


def box_mission(side: float = 20.0, altitude: float = 10.0, speed: float = 4.0) -> Mission:
    """Take off, fly a square, return and land."""
    mission = Mission("box", default_altitude=altitude, default_speed=speed)
    mission.add(Task(TaskKind.TAKEOFF, {"altitude": altitude}))
    for x, y in ((side, 0.0), (side, side), (0.0, side), (0.0, 0.0)):
        mission.add(Task(TaskKind.GOTO, {"x": x, "y": y}))
    mission.add(Task(TaskKind.LAND))
    return mission
