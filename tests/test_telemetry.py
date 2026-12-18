import pytest

from pi_drone.telemetry.recorder import FIELDS, EventLog, TelemetryFrame, TelemetryRecorder
from pi_drone.types import Severity


def frame(t: float, **kw) -> TelemetryFrame:
    base = dict(mode="mission", x=t, y=0.0, altitude=5.0, roll=0, pitch=0, yaw=0, vn=1.0, ve=0.0, vd=0.0, altitude_agl=5.0, battery_soc=1.0 - t / 100, battery_v=16.0, thrust_n=12.0, sp_x=t + 0.5, sp_y=0.0, sp_altitude=5.0, true_x=t + 0.1, true_y=0.0)
    base.update(kw)
    return TelemetryFrame(t, **base)


def test_record_decimation_and_queries():
    rec = TelemetryRecorder(decimation=2)
    for k in range(10):
        rec.record(frame(float(k)))
    assert len(rec) == 5
    assert rec.column("time") == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert [f.time for f in rec.between(3.0, 7.0)] == [4.0, 6.0]
    assert rec.latest().time == 8.0
    with pytest.raises(KeyError):
        rec.column("nope")
    with pytest.raises(ValueError):
        TelemetryRecorder(capacity=0)


def test_summary():
    rec = TelemetryRecorder()
    assert rec.summary() == {}
    for k in range(11):
        rec.record(frame(float(k)))
    s = rec.summary()
    assert s["duration_s"] == 10.0
    assert s["max_speed_mps"] == pytest.approx(1.0)
    assert s["battery_used"] == pytest.approx(0.1)
    assert s["max_nav_error_m"] == pytest.approx(0.1)
    assert s["mean_tracking_error_m"] == pytest.approx(0.5)


def test_csv_and_jsonl_round_trip(tmp_path):
    rec = TelemetryRecorder()
    for k in range(3):
        rec.record(frame(float(k), active_task="goto"))
    assert rec.write_csv(tmp_path / "t.csv") == 3
    header = (tmp_path / "t.csv").read_text().splitlines()[0]
    assert header.split(",") == FIELDS
    rec.write_jsonl(tmp_path / "t.jsonl")
    frames = TelemetryRecorder.read_jsonl(tmp_path / "t.jsonl")
    assert frames == list(rec)


def test_event_log():
    log = EventLog(capacity=3)
    seen = []
    log.subscribe(seen.append)
    log.log(0.0, "a", "one")
    log.log(1.0, "b", "two", Severity.CRITICAL, value=2)
    log.log(2.0, "a", "three", Severity.WARNING)
    log.log(3.0, "a", "four")
    assert len(log) == 3 and len(seen) == 4
    assert log.messages() == ["two", "three", "four"]
    assert [e.message for e in log.filter(Severity.WARNING)] == ["two", "three"]
    assert [e.message for e in log.filter(source="a")] == ["three", "four"]
