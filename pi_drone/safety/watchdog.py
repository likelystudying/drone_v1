"""Software watchdog: trips if ``kick`` is not called within the timeout."""

from __future__ import annotations

from typing import Callable


class Watchdog:
    def __init__(self, timeout_s: float, clock: Callable[[], float], on_trip: Callable[[], None] | None = None) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.timeout_s = timeout_s
        self.clock = clock
        self.on_trip = on_trip
        self.last_kick: float | None = None
        self.tripped = False
        self.trip_count = 0

    def kick(self) -> None:
        self.last_kick = self.clock()

    def check(self) -> bool:
        """Return True if the watchdog is healthy."""
        if self.last_kick is None:
            return True
        if self.clock() - self.last_kick > self.timeout_s:
            if not self.tripped:
                self.tripped = True
                self.trip_count += 1
                if self.on_trip is not None:
                    self.on_trip()
            return False
        return True

    def reset(self) -> None:
        self.tripped = False
        self.last_kick = self.clock()
