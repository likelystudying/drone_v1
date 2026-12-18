"""Ground station commands carried over a telemetry radio or Wi-Fi link.

Messages are single-line JSON objects, optionally framed with a CRC32::

    {"cmd": "arm", "seq": 1}
    {"cmd": "manual", "seq": 2, "vn": 1.0, "ve": 0.0, "vd": -0.5, "yaw_rate": 0.2}
"""

from __future__ import annotations

import enum
import json
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any


class CommandError(ValueError):
    pass


class CommandKind(enum.Enum):
    ARM = "arm"
    DISARM = "disarm"
    START_MISSION = "start_mission"
    HOLD = "hold"
    RTL = "rtl"
    LAND = "land"
    KILL = "kill"
    MANUAL = "manual"
    PING = "ping"
    SET_PARAM = "set_param"


_ARGS: dict[CommandKind, dict[str, type | tuple[type, ...]]] = {
    CommandKind.ARM: {},
    CommandKind.DISARM: {},
    CommandKind.START_MISSION: {},
    CommandKind.HOLD: {},
    CommandKind.RTL: {},
    CommandKind.LAND: {},
    CommandKind.KILL: {},
    CommandKind.PING: {},
    CommandKind.MANUAL: {"vn": (int, float), "ve": (int, float), "vd": (int, float), "yaw_rate": (int, float)},
    CommandKind.SET_PARAM: {"name": str, "value": (int, float, str, bool)},
}

_REQUIRED: dict[CommandKind, tuple[str, ...]] = {
    CommandKind.SET_PARAM: ("name", "value"),
}


@dataclass
class Command:
    kind: CommandKind
    seq: int = 0
    args: dict[str, Any] = field(default_factory=dict)
    received_at: float = 0.0

    def encode(self) -> str:
        payload = {"cmd": self.kind.value, "seq": self.seq, **self.args}
        return json.dumps(payload, separators=(",", ":"))


def checksum(text: str) -> str:
    return f"{zlib.crc32(text.encode()) & 0xFFFFFFFF:08x}"


def frame(text: str) -> str:
    return f"{text}*{checksum(text)}"


def unframe(line: str) -> str:
    line = line.strip()
    if "*" not in line:
        return line
    body, _, crc = line.rpartition("*")
    if checksum(body) != crc.lower():
        raise CommandError("checksum mismatch")
    return body


def parse_command(line: str, received_at: float = 0.0) -> Command:
    body = unframe(line)
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise CommandError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise CommandError("command must be a JSON object")
    try:
        kind = CommandKind(data.pop("cmd"))
    except (KeyError, ValueError) as exc:
        raise CommandError("missing or unknown 'cmd'") from exc
    seq = data.pop("seq", 0)
    if not isinstance(seq, int) or seq < 0:
        raise CommandError("seq must be a non-negative integer")
    allowed = _ARGS[kind]
    for key, value in data.items():
        if key not in allowed:
            raise CommandError(f"unexpected argument {key!r} for {kind.value}")
        spec = allowed[key]
        types = spec if isinstance(spec, tuple) else (spec,)
        if isinstance(value, bool) and bool not in types:
            raise CommandError(f"argument {key!r} has wrong type")
        if not isinstance(value, types):
            raise CommandError(f"argument {key!r} has wrong type")
    for key in _REQUIRED.get(kind, ()):
        if key not in data:
            raise CommandError(f"missing argument {key!r} for {kind.value}")
    return Command(kind, seq, data, received_at)


class CommandQueue:
    """Bounded FIFO that drops duplicate and stale sequence numbers."""

    def __init__(self, maxlen: int = 64) -> None:
        self._queue: deque[Command] = deque(maxlen=maxlen)
        self.last_seq = -1
        self.rejected = 0

    def push(self, command: Command) -> bool:
        if command.seq and command.seq <= self.last_seq:
            self.rejected += 1
            return False
        if command.seq:
            self.last_seq = command.seq
        self._queue.append(command)
        return True

    def push_line(self, line: str, received_at: float = 0.0) -> bool:
        try:
            command = parse_command(line, received_at)
        except CommandError:
            self.rejected += 1
            return False
        return self.push(command)

    def pop(self) -> Command | None:
        return self._queue.popleft() if self._queue else None

    def drain(self) -> list[Command]:
        items = list(self._queue)
        self._queue.clear()
        return items

    def __len__(self) -> int:
        return len(self._queue)


def encode_status(time: float, mode: str, altitude: float, x: float, y: float, soc: float | None, task: str | None) -> str:
    payload = {"t": round(time, 2), "mode": mode, "alt": round(altitude, 2), "x": round(x, 2), "y": round(y, 2), "soc": None if soc is None else round(soc, 3), "task": task}
    return frame(json.dumps(payload, separators=(",", ":")))
