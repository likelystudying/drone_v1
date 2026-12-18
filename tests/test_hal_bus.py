import math

import pytest

from pi_drone.hal import nmea
from pi_drone.hal.interfaces import DeviceError
from pi_drone.hal.mock.bus import EscProfile, MockI2CBus, MockPwmController, dshot_decode, dshot_encode
from pi_drone.hal.mock.devices import parse_sentences
from pi_drone.types import GpsFix


def test_i2c_scan_read_write_and_nack():
    bus = MockI2CBus()
    bus.attach(0x68)
    assert bus.scan() == [0x68]
    bus.write_block(0x68, 0x10, [1, 2, 3])
    assert bus.read_block(0x68, 0x10, 3) == [1, 2, 3]
    bus.on_read(0x68, 0x75, lambda: 0x1EA)
    assert bus.read_byte(0x68, 0x75) == 0xEA
    with pytest.raises(DeviceError, match="NACK"):
        bus.read_byte(0x77, 0)
    with pytest.raises(DeviceError):
        bus.write_byte(0x68, 0, 300)
    with pytest.raises(DeviceError):
        bus.attach(0x80)
    bus.detach(0x68)
    assert bus.scan() == []
    assert bus.transactions >= 6


def test_pwm_controller():
    pwm = MockPwmController(400.0)
    with pytest.raises(DeviceError, match="disabled"):
        pwm.set_pulse_us(0, 1500)
    pwm.enable()
    pwm.set_pulse_us(3, 1500)
    assert pwm.pulse_us(3) == 1500
    assert pwm.duty_cycle(3) == pytest.approx(0.6)
    pwm.set_pulse_us(3, 10_000)
    assert pwm.pulse_us(3) == pytest.approx(2500)
    with pytest.raises(DeviceError):
        pwm.set_pulse_us(16, 1000)
    pwm.disable()
    assert pwm.pulse_us(3) == 0.0


def test_esc_profile_round_trip():
    esc = EscProfile()
    assert esc.to_pulse(0.0) == 1000
    assert esc.to_pulse(1.0) == 2000
    assert esc.to_pulse(2.0) == 2000
    for throttle in (0.0, 0.25, 0.8):
        assert esc.to_throttle(esc.to_pulse(throttle)) == pytest.approx(throttle)
    assert esc.to_throttle(0.0) == 0.0
    with pytest.raises(ValueError):
        EscProfile(1500, 1000)


@pytest.mark.parametrize("throttle", [0.0, 0.01, 0.5, 1.0])
def test_dshot_round_trip(throttle):
    frame = dshot_encode(throttle, telemetry=True)
    assert 0 <= frame <= 0xFFFF
    decoded, telemetry = dshot_decode(frame)
    assert telemetry
    assert decoded == pytest.approx(throttle, abs=1e-3)


def test_dshot_detects_corruption():
    frame = dshot_encode(0.5)
    with pytest.raises(DeviceError, match="CRC"):
        dshot_decode(frame ^ 0x0100)
    with pytest.raises(DeviceError):
        dshot_decode(1 << 17)


def test_nmea_checksum_known_value():
    assert nmea.checksum("GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,") == "47"


def test_nmea_gga_round_trip():
    sentence = nmea.encode_gga(3600.5, 47.397742, -8.545594, 488.25, GpsFix.FIX_3D, 12, 0.8)
    assert sentence.startswith("$GPGGA,010000.50,")
    fix = nmea.parse(sentence)
    assert isinstance(fix, nmea.GgaFix)
    assert fix.latitude == pytest.approx(47.397742, abs=1e-6)
    assert fix.longitude == pytest.approx(-8.545594, abs=1e-6)
    assert fix.altitude_m == pytest.approx(488.25)
    assert (fix.satellites, fix.hdop) == (12, 0.8)


def test_nmea_rmc_round_trip():
    fix = nmea.parse(nmea.encode_rmc(10.0, -33.5, 151.2, 5.0, math.radians(270)))
    assert isinstance(fix, nmea.RmcFix)
    assert fix.valid
    assert fix.latitude == pytest.approx(-33.5)
    assert fix.speed_mps == pytest.approx(5.0, abs=0.01)
    assert math.degrees(fix.course_rad) == pytest.approx(270.0, abs=0.1)


def test_nmea_errors():
    good = nmea.encode_rmc(0.0, 1.0, 2.0, 0.0, 0.0)
    with pytest.raises(nmea.NmeaError, match="checksum"):
        nmea.parse(good[:-2] + "00")
    with pytest.raises(nmea.NmeaError):
        nmea.parse("GPGGA,no,dollar")
    with pytest.raises(nmea.NmeaError, match="unsupported"):
        nmea.parse(nmea.wrap("GPGSV,1,1,00"))
    with pytest.raises(nmea.NmeaError, match="malformed"):
        nmea.parse(nmea.wrap("GPGGA,000000,xx,N,00800.0,E,1,08,0.9,1.0,M,,M,,"))


def test_no_fix_sentences():
    gga = nmea.encode_gga(0.0, 0.0, 0.0, 0.0, GpsFix.NONE, 2, 9.9)
    rmc = nmea.encode_rmc(0.0, 0.0, 0.0, 0.0, 0.0, valid=False)
    reading = parse_sentences([gga, rmc], 1.0)
    assert reading is not None and reading.fix is GpsFix.NONE
    assert not reading.usable
    assert parse_sentences([rmc], 1.0) is None
