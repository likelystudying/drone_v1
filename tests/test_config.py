import json

import pytest

from pi_drone.config import ConfigError, DroneConfig, default_motors, from_dict, load, validate


def test_defaults_are_valid(config):
    assert validate(config) == []
    assert len(config.motors) == 4
    assert config.max_total_thrust_n / config.hover_thrust_n > 2.0


def test_default_motors_balance_yaw():
    motors = default_motors()
    assert sum(m.spin for m in motors) == 0
    assert {m.channel for m in motors} == {0, 1, 2, 3}


def test_json_round_trip(tmp_path, config):
    path = tmp_path / "drone.json"
    config.save(path)
    loaded = load(path)
    assert loaded.to_dict() == config.to_dict()


def test_partial_override():
    cfg = from_dict({"airframe": {"mass_kg": 1.5}, "safety": {"rtl_altitude_m": 20.0}})
    assert cfg.airframe.mass_kg == 1.5
    assert cfg.safety.rtl_altitude_m == 20.0
    assert cfg.control.rate_hz == 100.0


def test_unknown_key_rejected():
    with pytest.raises(ConfigError, match="unknown keys"):
        from_dict({"airframe": {"wingspan": 2.0}})


def test_non_mapping_rejected():
    with pytest.raises(ConfigError):
        from_dict({"airframe": [1, 2]})


@pytest.mark.parametrize(
    "data, message",
    [
        ({"sim_dt": 0.0}, "sim_dt"),
        ({"control": {"rate_hz": 1000.0}}, "physics rate"),
        ({"airframe": {"mass_kg": 5.0}}, "thrust-to-weight"),
        ({"safety": {"battery_land_soc": 0.3, "battery_rtl_soc": 0.2}}, "battery thresholds"),
        ({"safety": {"rtl_altitude_m": 200.0}}, "rtl_altitude_m"),
        ({"control": {"max_tilt_rad": 1.5}}, "max_tilt_rad"),
    ],
)
def test_validation_errors(data, message):
    with pytest.raises(ConfigError, match=message):
        from_dict(data)


def test_motor_list_validation():
    motors = [m for m in json.loads(DroneConfig().to_json())["motors"]]
    motors[1]["channel"] = 0
    with pytest.raises(ConfigError, match="channels"):
        from_dict({"motors": motors})
    motors = json.loads(DroneConfig().to_json())["motors"]
    motors[0]["spin"] = -1
    with pytest.raises(ConfigError, match="spins must cancel"):
        from_dict({"motors": motors})
    with pytest.raises(ConfigError, match="four motors"):
        from_dict({"motors": motors[:3]})


def test_shipped_config_file_loads():
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "config" / "default_drone.json"
    assert load(path).name == "pi-drone"
