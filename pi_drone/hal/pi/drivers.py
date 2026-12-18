"""Real hardware driver stubs.

These document the intended wiring and fail loudly if used on a machine
without the hardware.  The bus libraries (smbus2, pyserial, pigpio) are
imported lazily so the package installs anywhere.
"""

from __future__ import annotations

from pi_drone.hal import nmea
from pi_drone.hal.interfaces import Barometer, BatteryMonitor, DeviceError, GpsReceiver, Imu, Motor, Rangefinder, RcReceiver
from pi_drone.types import BaroReading, BatteryReading, GpsReading, ImuReading, RangeReading, RcReading


def _require(module: str) -> None:
    try:
        __import__(module)
    except ImportError as exc:
        raise DeviceError(f"{module} is not installed; real hardware drivers are unavailable") from exc


class Icm20948Imu(Imu):
    """ICM-20948 9-axis IMU on I2C bus 1, address 0x68."""

    def __init__(self, name: str = "imu", bus: int = 1, address: int = 0x68) -> None:
        super().__init__(name)
        self.bus, self.address = bus, address

    def _open(self) -> None:
        _require("smbus2")
        raise DeviceError("ICM-20948 driver not implemented")

    def read(self) -> ImuReading:
        raise DeviceError("ICM-20948 driver not implemented")


class Bmp388Barometer(Barometer):
    """BMP388 on I2C bus 1, address 0x77."""

    def __init__(self, name: str = "baro", bus: int = 1, address: int = 0x77) -> None:
        super().__init__(name)
        self.bus, self.address = bus, address

    def _open(self) -> None:
        _require("smbus2")
        raise DeviceError("BMP388 driver not implemented")

    def read(self) -> BaroReading:
        raise DeviceError("BMP388 driver not implemented")


class UbloxGps(GpsReceiver):
    """u-blox M8/M10 on /dev/serial0 emitting NMEA; parsing reuses ``pi_drone.hal.nmea``."""

    def __init__(self, name: str = "gps", port: str = "/dev/serial0", baud: int = 38400) -> None:
        super().__init__(name)
        self.port, self.baud = port, baud
        self.parser = nmea

    def _open(self) -> None:
        _require("serial")
        raise DeviceError("u-blox serial driver not implemented")

    def read(self) -> GpsReading | None:
        raise DeviceError("u-blox serial driver not implemented")


class Pca9685Motor(Motor):
    """ESC on a PCA9685 channel (I2C 0x40), 400 Hz PWM."""

    def __init__(self, name: str, channel: int, address: int = 0x40) -> None:
        super().__init__(name)
        self.channel, self.address = channel, address
        self._throttle = 0.0

    def _open(self) -> None:
        _require("smbus2")
        raise DeviceError("PCA9685 driver not implemented")

    def set_throttle(self, throttle: float) -> None:
        raise DeviceError("PCA9685 driver not implemented")

    @property
    def throttle(self) -> float:
        return self._throttle


class Ina226BatteryMonitor(BatteryMonitor):
    def __init__(self, name: str = "battery", address: int = 0x40) -> None:
        super().__init__(name)
        self.address = address

    def _open(self) -> None:
        _require("smbus2")
        raise DeviceError("INA226 driver not implemented")

    def read(self) -> BatteryReading:
        raise DeviceError("INA226 driver not implemented")


class TfMiniRangefinder(Rangefinder):
    def __init__(self, name: str = "rangefinder", port: str = "/dev/ttyAMA1") -> None:
        super().__init__(name)
        self.port = port

    def _open(self) -> None:
        _require("serial")
        raise DeviceError("TFmini driver not implemented")

    def read(self) -> RangeReading:
        raise DeviceError("TFmini driver not implemented")


class SbusReceiver(RcReceiver):
    def __init__(self, name: str = "rc", port: str = "/dev/ttyAMA2") -> None:
        super().__init__(name)
        self.port = port

    def _open(self) -> None:
        _require("serial")
        raise DeviceError("SBUS driver not implemented")

    def read(self) -> RcReading:
        raise DeviceError("SBUS driver not implemented")
