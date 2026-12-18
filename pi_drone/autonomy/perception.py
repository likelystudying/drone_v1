"""Rule-based perception modules built on the drone's own sensors."""

from __future__ import annotations

import math

from pi_drone.autonomy.interfaces import Detection, Perception, PerceptionModule
from pi_drone.types import NavState, SensorSnapshot


class NullPerception(PerceptionModule):
    name = "null"

    def process(self, sensors: SensorSnapshot, nav: NavState) -> Perception:
        return Perception(sensors.timestamp)


class TerrainPerception(PerceptionModule):
    """Reports the ground from the rangefinder and flags rising terrain.

    Rising terrain shows up as height above ground shrinking while the
    vehicle holds its altitude above home.
    """

    name = "terrain"

    def __init__(self, min_clearance_m: float = 3.0, min_altitude_m: float = 4.0) -> None:
        self.min_clearance_m = min_clearance_m
        self.min_altitude_m = min_altitude_m

    def process(self, sensors: SensorSnapshot, nav: NavState) -> Perception:
        result = Perception(sensors.timestamp)
        reading = sensors.rangefinder
        if reading is None or reading.range_m is None:
            return result
        agl = nav.altitude_agl if nav.altitude_agl is not None else reading.range_m
        ground_z = nav.pose.z + agl
        result.detections.append(Detection("ground", reading.signal_quality, (nav.pose.x, nav.pose.y, ground_z), range_m=reading.range_m, bearing=math.pi / 2))
        if agl < self.min_clearance_m and nav.altitude > self.min_altitude_m:
            result.hazards.append("terrain_close")
        return result


class GeofencePerception(PerceptionModule):
    """Warns before the vehicle reaches the circular geofence around home."""

    name = "geofence"

    def __init__(self, radius_m: float = 300.0, margin: float = 0.9, home: tuple[float, float] = (0.0, 0.0)) -> None:
        if not 0 < margin <= 1:
            raise ValueError("margin must be in (0, 1]")
        self.radius_m = radius_m
        self.margin = margin
        self.home = home

    def process(self, sensors: SensorSnapshot, nav: NavState) -> Perception:
        result = Perception(sensors.timestamp)
        dx, dy = nav.pose.x - self.home[0], nav.pose.y - self.home[1]
        distance = math.hypot(dx, dy)
        remaining = self.radius_m - distance
        result.detections.append(Detection("geofence", 1.0, range_m=max(0.0, remaining), bearing=math.atan2(dy, dx)))
        if distance > self.margin * self.radius_m:
            result.hazards.append("near_geofence")
        return result
