"""Touchdown detection from vertical speed, altitude and commanded thrust.

Two criteria, either of which declares a landing once it has held for long
enough:

* low thrust: near the ground, not moving vertically and commanding well
  below hover thrust (``hold_time_s``)
* no motion: near the ground and not moving vertically even though the
  controller is still asking to descend (``still_time_s``), which covers the
  slow integrator wind-down after touchdown
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LandDetector:
    hover_thrust_n: float
    max_climb_rate: float = 0.25
    max_agl_m: float = 0.25
    thrust_fraction: float = 0.7
    hold_time_s: float = 0.6
    still_time_s: float = 1.5
    landed: bool = True
    _since: float | None = None
    _still_since: float | None = None

    def reset(self, landed: bool = True) -> None:
        self.landed = landed
        self._since = None
        self._still_since = None

    def update(self, t: float, vertical_speed: float, agl: float | None, thrust_n: float) -> bool:
        near_ground = agl is None or agl < self.max_agl_m
        still = abs(vertical_speed) < self.max_climb_rate and near_ground
        low_thrust = still and thrust_n < self.thrust_fraction * self.hover_thrust_n
        if still and thrust_n < 1.1 * self.hover_thrust_n:
            if self._still_since is None:
                self._still_since = t
        else:
            self._still_since = None
        if not low_thrust:
            self._since = None
            climbing = thrust_n > 0.9 * self.hover_thrust_n and not still
            if climbing or (agl is not None and agl > 2 * self.max_agl_m):
                self.landed = False
        elif self._since is None:
            self._since = t
        if self._since is not None and t - self._since >= self.hold_time_s:
            self.landed = True
        if self._still_since is not None and t - self._still_since >= self.still_time_s and not self.landed and thrust_n < self.hover_thrust_n:
            self.landed = True
        return self.landed
