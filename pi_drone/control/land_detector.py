"""Touchdown detection from vertical speed, altitude and commanded thrust."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LandDetector:
    hover_thrust_n: float
    max_climb_rate: float = 0.25
    max_agl_m: float = 0.25
    thrust_fraction: float = 0.7
    hold_time_s: float = 0.6
    landed: bool = True
    _since: float | None = None

    def reset(self, landed: bool = True) -> None:
        self.landed = landed
        self._since = None

    def update(self, t: float, vertical_speed: float, agl: float | None, thrust_n: float) -> bool:
        near_ground = agl is None or agl < self.max_agl_m
        candidate = abs(vertical_speed) < self.max_climb_rate and near_ground and thrust_n < self.thrust_fraction * self.hover_thrust_n
        if not candidate:
            self._since = None
            if thrust_n > self.hover_thrust_n * 0.9 or (agl is not None and agl > self.max_agl_m * 2):
                self.landed = False
            return self.landed
        if self._since is None:
            self._since = t
        if t - self._since >= self.hold_time_s:
            self.landed = True
        return self.landed
