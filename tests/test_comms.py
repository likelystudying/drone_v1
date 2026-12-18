import json

import pytest

from pi_drone.comms.protocol import Command, CommandError, CommandKind, CommandQueue, checksum, encode_status, frame, parse_command, unframe


def test_parse_simple_and_framed():
    cmd = parse_command('{"cmd": "arm", "seq": 3}', received_at=1.5)
    assert cmd.kind is CommandKind.ARM and cmd.seq == 3 and cmd.received_at == 1.5
    framed = frame(Command(CommandKind.MANUAL, 4, {"vn": 1.0, "yaw_rate": 0.2}).encode())
    parsed = parse_command(framed)
    assert parsed.args == {"vn": 1.0, "yaw_rate": 0.2}


@pytest.mark.parametrize(
    "line, message",
    [
        ("not json", "invalid JSON"),
        ("[1, 2]", "JSON object"),
        ('{"cmd": "barrel_roll"}', "unknown"),
        ('{"cmd": "arm", "seq": -1}', "seq"),
        ('{"cmd": "manual", "speed": 1}', "unexpected"),
        ('{"cmd": "manual", "vn": "fast"}', "wrong type"),
        ('{"cmd": "manual", "vn": true}', "wrong type"),
        ('{"cmd": "set_param", "name": "x"}', "missing"),
    ],
)
def test_parse_errors(line, message):
    with pytest.raises(CommandError, match=message):
        parse_command(line)


def test_checksum_mismatch():
    good = frame('{"cmd":"ping"}')
    assert unframe(good) == '{"cmd":"ping"}'
    with pytest.raises(CommandError, match="checksum"):
        unframe(good[:-1] + ("0" if good[-1] != "0" else "1"))
    assert checksum("abc") == checksum("abc")


def test_queue_orders_and_rejects_stale():
    q = CommandQueue()
    assert q.push(Command(CommandKind.ARM, 1))
    assert q.push(Command(CommandKind.START_MISSION, 2))
    assert not q.push(Command(CommandKind.ARM, 2))
    assert q.push(Command(CommandKind.PING))  # seq 0 is never de-duplicated
    assert not q.push_line("garbage")
    assert q.rejected == 2 and len(q) == 3
    assert q.pop().kind is CommandKind.ARM
    assert [c.kind for c in q.drain()] == [CommandKind.START_MISSION, CommandKind.PING]
    assert q.pop() is None


def test_status_message():
    line = encode_status(12.345, "mission", 10.123, 1.0, 2.0, 0.81234, "goto")
    body = json.loads(unframe(line))
    assert body == {"t": 12.35, "mode": "mission", "alt": 10.12, "x": 1.0, "y": 2.0, "soc": 0.812, "task": "goto"}
