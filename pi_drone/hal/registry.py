"""Registry that owns device instances and opens/closes them together."""

from __future__ import annotations

from typing import Iterator, TypeVar

from pi_drone.hal.interfaces import (
    Barometer,
    BatteryMonitor,
    Device,
    DeviceError,
    GpsReceiver,
    Imu,
    Magnetometer,
    Motor,
    Rangefinder,
    RcReceiver,
)

T = TypeVar("T", bound=Device)


class DeviceRegistry:
    def __init__(self) -> None:
        self._devices: dict[str, Device] = {}

    def add(self, device: Device) -> Device:
        if device.name in self._devices:
            raise DeviceError(f"duplicate device name: {device.name}")
        self._devices[device.name] = device
        return device

    def get(self, name: str) -> Device:
        try:
            return self._devices[name]
        except KeyError as exc:
            raise DeviceError(f"unknown device: {name}") from exc

    def of_type(self, kind: type[T]) -> list[T]:
        return [d for d in self._devices.values() if isinstance(d, kind)]

    def first(self, kind: type[T]) -> T | None:
        found = self.of_type(kind)
        return found[0] if found else None

    @property
    def motors(self) -> list[Motor]:
        return self.of_type(Motor)

    @property
    def imu(self) -> Imu | None:
        return self.first(Imu)

    @property
    def mag(self) -> Magnetometer | None:
        return self.first(Magnetometer)

    @property
    def baro(self) -> Barometer | None:
        return self.first(Barometer)

    @property
    def gps(self) -> GpsReceiver | None:
        return self.first(GpsReceiver)

    @property
    def battery(self) -> BatteryMonitor | None:
        return self.first(BatteryMonitor)

    @property
    def rangefinder(self) -> Rangefinder | None:
        return self.first(Rangefinder)

    @property
    def rc(self) -> RcReceiver | None:
        return self.first(RcReceiver)

    def open_all(self) -> list[str]:
        failed: list[str] = []
        for device in self._devices.values():
            try:
                device.open()
            except DeviceError as exc:
                device.mark_fault(str(exc))
                failed.append(device.name)
        return failed

    def close_all(self) -> None:
        for device in self._devices.values():
            if isinstance(device, Motor) and device.healthy:
                device.stop()
            device.close()

    def stop_motors(self) -> None:
        for motor in self.motors:
            try:
                motor.stop()
            except DeviceError:
                continue

    def health(self) -> dict[str, str]:
        return {name: d.state.value for name, d in self._devices.items()}

    def __iter__(self) -> Iterator[Device]:
        return iter(self._devices.values())

    def __len__(self) -> int:
        return len(self._devices)

    def __contains__(self, name: object) -> bool:
        return name in self._devices
