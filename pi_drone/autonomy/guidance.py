"""Path geometry and track-following guidance."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

Point = tuple[float, float]


def path_length(points: list[tuple[float, ...]]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def lawnmower(origin: Point, width: float, height: float, spacing: float, heading: float = 0.0) -> list[Point]:
    """Boustrophedon survey pattern over a ``width`` x ``height`` rectangle.

    Legs run along the rectangle's local x axis (rotated by ``heading``) and
    step ``spacing`` along local y.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    legs = int(math.floor(height / spacing + 1e-9)) + 1
    c, s = math.cos(heading), math.sin(heading)
    points: list[Point] = []
    for i in range(legs):
        y = i * spacing
        xs = (0.0, width) if i % 2 == 0 else (width, 0.0)
        for x in xs:
            points.append((origin[0] + c * x - s * y, origin[1] + s * x + c * y))
    return points


def orbit_points(center: Point, radius: float, count: int = 16, start_angle: float = 0.0, clockwise: bool = True) -> list[Point]:
    if radius <= 0 or count < 3:
        raise ValueError("radius must be positive and count >= 3")
    sign = 1.0 if clockwise else -1.0
    return [(center[0] + radius * math.cos(start_angle + sign * 2 * math.pi * k / count), center[1] + radius * math.sin(start_angle + sign * 2 * math.pi * k / count)) for k in range(count)]


@dataclass
class TrackCommand:
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    distance_to_go: float
    cross_track: float


def track_follow(start: np.ndarray, end: np.ndarray, position: np.ndarray, speed: float, decel: float = 1.5) -> TrackCommand:
    """Follow the straight segment ``start -> end`` (3D, NED).

    Returns the point on the segment closest to the vehicle (the position
    setpoint, which pulls the vehicle back onto the line) and an along-track
    velocity feed-forward that ramps down as ``sqrt(2 * decel * d)`` so the
    vehicle stops at ``end``.
    """
    segment = end - start
    length = float(np.linalg.norm(segment))
    if length < 1e-6:
        return TrackCommand(tuple(end), (0.0, 0.0, 0.0), float(np.linalg.norm(end - position)), 0.0)  # type: ignore[arg-type]
    direction = segment / length
    along = float(np.clip(np.dot(position - start, direction), 0.0, length))
    closest = start + along * direction
    remaining = length - along
    cross = float(np.linalg.norm((position - start) - np.dot(position - start, direction) * direction))
    v = min(speed, math.sqrt(max(0.0, 2.0 * decel * remaining)))
    velocity = direction * v
    return TrackCommand(tuple(float(c) for c in closest), tuple(float(c) for c in velocity), float(np.linalg.norm(end - position)), cross)  # type: ignore[arg-type]


def bearing(from_xy: Point, to_xy: Point) -> float:
    return math.atan2(to_xy[1] - from_xy[1], to_xy[0] - from_xy[0])
