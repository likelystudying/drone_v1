"""Minimal NMEA 0183 encoder/parser for GGA and RMC sentences.

Real u-blox receivers on the Pi UART emit these; the mock GPS emits the same
text so the parsing path is exercised in simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pi_drone.types import GpsFix

KNOTS_PER_MPS = 1.943844


class NmeaError(ValueError):
    pass


def checksum(body: str) -> str:
    value = 0
    for char in body:
        value ^= ord(char)
    return f"{value:02X}"


def wrap(body: str) -> str:
    return f"${body}*{checksum(body)}"


def unwrap(sentence: str) -> list[str]:
    sentence = sentence.strip()
    if not sentence.startswith("$") or "*" not in sentence:
        raise NmeaError("not an NMEA sentence")
    body, _, given = sentence[1:].rpartition("*")
    if checksum(body) != given.upper():
        raise NmeaError("checksum mismatch")
    return body.split(",")


def _format_coord(value: float, is_lat: bool) -> tuple[str, str]:
    hemi = ("N" if value >= 0 else "S") if is_lat else ("E" if value >= 0 else "W")
    value = abs(value)
    degrees = int(value)
    minutes = (value - degrees) * 60.0
    width = 2 if is_lat else 3
    return f"{degrees:0{width}d}{minutes:08.5f}", hemi


def _parse_coord(text: str, hemi: str) -> float:
    if not text:
        raise NmeaError("empty coordinate")
    dot = text.index(".") if "." in text else len(text)
    degrees = float(text[: dot - 2])
    minutes = float(text[dot - 2 :])
    value = degrees + minutes / 60.0
    return -value if hemi in ("S", "W") else value


def _format_time(t: float) -> str:
    t = t % 86400.0
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = t % 60
    return f"{h:02d}{m:02d}{s:05.2f}"


def encode_gga(t: float, lat: float, lon: float, alt: float, fix: GpsFix, satellites: int, hdop: float) -> str:
    lat_s, ns = _format_coord(lat, True)
    lon_s, ew = _format_coord(lon, False)
    quality = 0 if fix is GpsFix.NONE else 1
    body = f"GPGGA,{_format_time(t)},{lat_s},{ns},{lon_s},{ew},{quality},{satellites:02d},{hdop:.1f},{alt:.2f},M,0.0,M,,"
    return wrap(body)


def encode_rmc(t: float, lat: float, lon: float, speed_mps: float, course_rad: float, valid: bool = True) -> str:
    lat_s, ns = _format_coord(lat, True)
    lon_s, ew = _format_coord(lon, False)
    course_deg = math.degrees(course_rad) % 360.0
    status = "A" if valid else "V"
    body = f"GPRMC,{_format_time(t)},{status},{lat_s},{ns},{lon_s},{ew},{speed_mps * KNOTS_PER_MPS:.2f},{course_deg:.1f},181226,,,A"
    return wrap(body)


@dataclass
class GgaFix:
    latitude: float
    longitude: float
    altitude_m: float
    quality: int
    satellites: int
    hdop: float


@dataclass
class RmcFix:
    valid: bool
    latitude: float
    longitude: float
    speed_mps: float
    course_rad: float


def parse(sentence: str) -> GgaFix | RmcFix:
    parts = unwrap(sentence)
    kind = parts[0][2:]
    try:
        if kind == "GGA":
            quality = int(parts[6] or 0)
            if quality == 0:
                return GgaFix(math.nan, math.nan, math.nan, 0, int(parts[7] or 0), 99.0)
            return GgaFix(_parse_coord(parts[2], parts[3]), _parse_coord(parts[4], parts[5]), float(parts[9]), quality, int(parts[7]), float(parts[8]))
        if kind == "RMC":
            valid = parts[2] == "A"
            if not valid:
                return RmcFix(False, math.nan, math.nan, 0.0, 0.0)
            return RmcFix(True, _parse_coord(parts[3], parts[4]), _parse_coord(parts[5], parts[6]), float(parts[7]) / KNOTS_PER_MPS, math.radians(float(parts[8])))
    except (IndexError, ValueError) as exc:
        raise NmeaError(f"malformed {kind} sentence") from exc
    raise NmeaError(f"unsupported sentence type {kind}")
