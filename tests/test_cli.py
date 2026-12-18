import json
from pathlib import Path

import pytest

from pi_drone.runtime import cli

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def run(capsys, *args):
    code = cli.main(list(args))
    return code, capsys.readouterr()


def test_plugins_and_show_config(capsys):
    code, out = run(capsys, "plugins")
    assert code == 0 and "executive" in json.loads(out.out)["policies"]
    code, out = run(capsys, "show-config")
    assert code == 0 and json.loads(out.out)["name"] == "pi-drone"


def test_plan_reports_statistics(capsys):
    code, out = run(capsys, "plan", str(EXAMPLES / "field_survey.json"))
    data = json.loads(out.out)
    assert code == 0 and data["expanded_tasks"] > data["tasks"] and data["problems"] == []


def test_plan_flags_problems(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"name": "bad", "tasks": [{"kind": "goto", "params": {"x": 900, "y": 0}}]}))
    code, out = run(capsys, "plan", str(path))
    assert code == 1 and len(json.loads(out.out)["problems"]) == 2


def test_simulate_short_mission_with_outputs(tmp_path, capsys):
    mission = tmp_path / "m.json"
    mission.write_text(json.dumps({"name": "hop", "default_altitude": 3.0, "tasks": [{"kind": "takeoff", "params": {"altitude": 3.0}}, {"kind": "land"}]}))
    csv_path, jsonl_path = tmp_path / "t.csv", tmp_path / "t.jsonl"
    code, out = run(capsys, "simulate", "--mission", str(mission), "--truth-nav", "--csv", str(csv_path), "--jsonl", str(jsonl_path), "--wind", "1", "0")
    report = json.loads(out.out)
    assert code == 0 and report["mission_complete"] and report["landed"]
    assert csv_path.exists() and jsonl_path.exists()


def test_simulate_motor_loss_spec_errors(capsys):
    code, out = run(capsys, "simulate", "--motor-loss", "front_left")
    assert code == 2 and "motor-loss" in out.err


def test_errors_return_code_two(tmp_path, capsys):
    code, out = run(capsys, "plan", str(tmp_path / "missing.json"))
    assert code == 2 and "error" in out.err
    bad = tmp_path / "cfg.json"
    bad.write_text(json.dumps({"airframe": {"mass_kg": -1}}))
    code, out = run(capsys, "show-config", "--config", str(bad))
    assert code == 2
    code, out = run(capsys, "simulate", "--policy", "nope")
    assert code == 2 and "unknown policy" in out.err


def test_parse_motor_loss():
    assert cli._parse_motor_loss("rear_left@12.5:0.4") == ("rear_left", 12.5, 0.4)
    assert cli._parse_motor_loss("rear_left@3") == ("rear_left", 3.0, 1.0)


def test_module_entry_point_exists():
    import importlib.util

    assert importlib.util.find_spec("pi_drone.__main__") is not None
    with pytest.raises(SystemExit):
        cli.main(["--help"])
