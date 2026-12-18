"""Mock Raspberry Pi buses: I2C register map, PCA9685-style PWM and DShot framing."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

from pi_drone.hal.interfaces import DeviceError
from pi_drone.mathutil import clamp


class MockI2CBus:
    """Emulates an I2C bus with per-address register maps.

    Read hooks can be attached so registers return live simulated values.
    """

    def __init__(self, bus_id: int = 1) -> None:
        self.bus_id = bus_id
        self._registers: dict[int, dict[int, int]] = defaultdict(dict)
        self._read_hooks: dict[tuple[int, int], Callable[[], int]] = {}
        self._present: set[int] = set()
        self.transactions = 0

    def attach(self, address: int) -> None:
        if not 0x03 <= address <= 0x77:
            raise DeviceError(f"invalid 7-bit I2C address 0x{address:02x}")
        self._present.add(address)

    def detach(self, address: int) -> None:
        self._present.discard(address)

    def scan(self) -> list[int]:
        return sorted(self._present)

    def on_read(self, address: int, register: int, hook: Callable[[], int]) -> None:
        self._read_hooks[(address, register)] = hook

    def _check(self, address: int) -> None:
        self.transactions += 1
        if address not in self._present:
            raise DeviceError(f"I2C NACK at 0x{address:02x}")

    def write_byte(self, address: int, register: int, value: int) -> None:
        self._check(address)
        if not 0 <= value <= 0xFF:
            raise DeviceError("byte value out of range")
        self._registers[address][register] = value

    def read_byte(self, address: int, register: int) -> int:
        self._check(address)
        hook = self._read_hooks.get((address, register))
        if hook is not None:
            return hook() & 0xFF
        return self._registers[address].get(register, 0)

    def read_block(self, address: int, register: int, length: int) -> list[int]:
        return [self.read_byte(address, register + i) for i in range(length)]

    def write_block(self, address: int, register: int, data: list[int]) -> None:
        for i, value in enumerate(data):
            self.write_byte(address, register + i, value)


class MockPwmController:
    """PCA9685-like 16 channel PWM generator driving ESCs."""

    CHANNELS = 16

    def __init__(self, frequency_hz: float = 400.0) -> None:
        if frequency_hz <= 0:
            raise ValueError("frequency_hz must be positive")
        self.frequency_hz = frequency_hz
        self._pulse_us = [0.0] * self.CHANNELS
        self.enabled = False

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False
        self._pulse_us = [0.0] * self.CHANNELS

    def set_pulse_us(self, channel: int, pulse_us: float) -> None:
        if not 0 <= channel < self.CHANNELS:
            raise DeviceError(f"PWM channel {channel} out of range")
        if not self.enabled:
            raise DeviceError("PWM controller disabled")
        period_us = 1e6 / self.frequency_hz
        self._pulse_us[channel] = clamp(pulse_us, 0.0, period_us)

    def pulse_us(self, channel: int) -> float:
        return self._pulse_us[channel]

    def duty_cycle(self, channel: int) -> float:
        return self._pulse_us[channel] * self.frequency_hz / 1e6


class EscProfile:
    """Maps throttle in [0, 1] to a unidirectional ESC pulse (1000-2000 us)."""

    def __init__(self, min_us: float = 1000.0, max_us: float = 2000.0, arm_us: float = 1000.0) -> None:
        if max_us <= min_us:
            raise ValueError("max_us must exceed min_us")
        self.min_us = min_us
        self.max_us = max_us
        self.arm_us = arm_us

    def to_pulse(self, throttle: float) -> float:
        return self.min_us + clamp(throttle, 0.0, 1.0) * (self.max_us - self.min_us)

    def to_throttle(self, pulse_us: float) -> float:
        if pulse_us < self.min_us:
            return 0.0
        return clamp((pulse_us - self.min_us) / (self.max_us - self.min_us), 0.0, 1.0)


DSHOT_MIN = 48
DSHOT_MAX = 2047


def dshot_encode(throttle: float, telemetry: bool = False) -> int:
    """Encode a DShot frame: 11-bit value, telemetry bit, 4-bit CRC.

    Values 1-47 are reserved for commands; zero throttle maps to 0 (disarmed).
    """
    if throttle <= 0.0:
        value = 0
    else:
        value = DSHOT_MIN + int(round(clamp(throttle, 0.0, 1.0) * (DSHOT_MAX - DSHOT_MIN)))
    packet = (value << 1) | int(telemetry)
    crc = (packet ^ (packet >> 4) ^ (packet >> 8)) & 0x0F
    return (packet << 4) | crc


def dshot_decode(frame: int) -> tuple[float, bool]:
    if not 0 <= frame <= 0xFFFF:
        raise DeviceError("DShot frame must be 16 bits")
    packet = frame >> 4
    crc = frame & 0x0F
    if (packet ^ (packet >> 4) ^ (packet >> 8)) & 0x0F != crc:
        raise DeviceError("DShot CRC mismatch")
    value = packet >> 1
    telemetry = bool(packet & 1)
    if value < DSHOT_MIN:
        return 0.0, telemetry
    return (value - DSHOT_MIN) / (DSHOT_MAX - DSHOT_MIN), telemetry
