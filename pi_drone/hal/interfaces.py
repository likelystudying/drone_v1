"""Abstract device interfaces shared by real and simulated hardware."""

from __future__ import annotations

import abc
import enum

from pi_drone.types import BaroReading, BatteryReading, GpsReading, ImuReading, MagReading, RangeReading, RcReading


class DeviceError(RuntimeError):
    """Raised when a device cannot complete a request."""


class DeviceState(enum.Enum):
    UNINITIALIZED = "uninitialized"
    READY = "ready"
    FAULT = "fault"
    CLOSED = "closed"


class Device(abc.ABC):
    """Base class handling the device lifecycle."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.state = DeviceState.UNINITIALIZED
        self.fault_reason: str | None = None
        self.read_count = 0
        self.error_count = 0

    def open(self) -> None:
        if self.state is DeviceState.CLOSED:
            raise DeviceError(f"{self.name}: cannot reopen a closed device")
        self._open()
        self.state = DeviceState.READY
        self.fault_reason = None

    def close(self) -> None:
        if self.state is not DeviceState.CLOSED:
            self._close()
        self.state = DeviceState.CLOSED

    def mark_fault(self, reason: str) -> None:
        self.state = DeviceState.FAULT
        self.fault_reason = reason
        self.error_count += 1

    def require_ready(self) -> None:
        if self.state is not DeviceState.READY:
            raise DeviceError(f"{self.name}: device not ready ({self.state.value})")

    @property
    def healthy(self) -> bool:
        return self.state is DeviceState.READY

    def _open(self) -> None:
        """Hook for subclasses to initialize hardware."""

    def _close(self) -> None:
        """Hook for subclasses to release hardware."""

    def __enter__(self) -> "Device":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Motor(Device):
    """Motor + ESC driven by a normalized throttle in [0, 1]."""

    @abc.abstractmethod
    def set_throttle(self, throttle: float) -> None: ...

    @property
    @abc.abstractmethod
    def throttle(self) -> float: ...

    def stop(self) -> None:
        self.set_throttle(0.0)


class Imu(Device):
    @abc.abstractmethod
    def read(self) -> ImuReading: ...


class Magnetometer(Device):
    @abc.abstractmethod
    def read(self) -> MagReading: ...


class Barometer(Device):
    @abc.abstractmethod
    def read(self) -> BaroReading: ...


class GpsReceiver(Device):
    @abc.abstractmethod
    def read(self) -> GpsReading | None:
        """Latest fix, or None when no new sentence arrived since the last call."""


class BatteryMonitor(Device):
    @abc.abstractmethod
    def read(self) -> BatteryReading: ...


class Rangefinder(Device):
    """Downward-facing distance sensor (lidar or sonar)."""

    @abc.abstractmethod
    def read(self) -> RangeReading: ...


class RcReceiver(Device):
    """Radio control receiver.  Channels are normalized to [-1, 1]."""

    @abc.abstractmethod
    def read(self) -> RcReading: ...
