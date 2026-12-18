"""End-to-end flights through the full stack: mock hardware, INS, autopilot, executive."""

import math
from pathlib import Path

import pytest

from pi_drone.autonomy.mission import Mission, Task, TaskKind, box_mission
from pi_drone.config import DroneConfig
from pi_drone.runtime.simulation import Simulation
from pi_drone.sim.environment import Hill, Terrain
from pi_drone.types import FlightMode as M

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def short_mission(side: float = 10.0, altitude: float = 6.0) -> Mission:
    return box_mission(side, altitude, speed=4.0)


def test_box_mission_completes_and_returns_home():
    sim = Simulation(mission=short_mission())
    result = sim.run_mission(120.0)
    assert result.mission_complete and not result.crashed
    assert result.final_mode is M.ARMED and result.landed
    assert result.distance_from_home_m < 2.0
    assert result.summary["max_altitude_m"] == pytest.approx(6.0, abs=0.5)
    assert result.summary["max_nav_error_m"] < 2.0


def test_truth_navigation_tracks_tightly():
    sim = Simulation.with_truth_navigation(mission=short_mission())
    result = sim.run_mission(120.0)
    assert result.mission_complete
    assert result.summary["mean_tracking_error_m"] < 1.0


def test_mission_in_wind_and_gusts():
    config = DroneConfig()
    config.environment.wind_ned = (4.0, -2.0, 0.0)
    config.environment.gust_std_mps = 1.0
    sim = Simulation(config=config, mission=short_mission())
    result = sim.run_mission(150.0)
    assert result.mission_complete and not result.crashed
    assert result.distance_from_home_m < 3.0


def test_gps_loss_triggers_controlled_landing():
    sim = Simulation(mission=short_mission(20.0))
    sim.faults.add("gps", "dropout", 12.0)
    result = sim.run_mission(120.0)
    assert not result.mission_complete and not result.crashed
    assert result.landed
    messages = sim.vehicle.events.messages()
    assert "position lost" in messages
    assert any(t.target is M.LAND for t in sim.vehicle.modes.history)
    # drag-aided dead reckoning keeps the estimate bounded
    assert result.summary["final_nav_error_m"] < 5.0


def test_low_battery_returns_to_launch():
    sim = Simulation(mission=short_mission(25.0), initial_soc=0.265)
    result = sim.run_mission(200.0)
    assert any(t.reason == "failsafe rtl" for t in sim.vehicle.modes.history)
    assert result.landed and not result.crashed
    assert result.distance_from_home_m < 2.0


def test_degraded_motor_is_compensated():
    sim = Simulation(mission=short_mission())
    sim.faults.add("rear_left", "degraded", 8.0, magnitude=0.3)
    result = sim.run_mission(150.0)
    assert result.mission_complete and not result.crashed


def test_terrain_climb_over_hill():
    terrain = Terrain(hills=[Hill(30.0, 0.0, 6.0, 6.0)])
    mission = Mission("hill", default_altitude=8.0, default_speed=3.0)
    mission.add(Task(TaskKind.TAKEOFF, {"altitude": 8.0}))
    mission.add(Task(TaskKind.GOTO, {"x": 45.0, "y": 0.0}))
    mission.add(Task(TaskKind.LOITER, {"duration": 1.0}))
    sim = Simulation(mission=mission, terrain=terrain)
    min_clearance = []
    sim.tick_callbacks.append(lambda r: min_clearance.append(sim.world.height_agl()) if sim.world.time > 8 else None)
    result = sim.run_mission(120.0)
    assert result.mission_complete and not result.crashed
    assert sim.vehicle.blackboard.get("terrain_climbs", 0) >= 1
    assert min(min_clearance) > 1.0


def test_example_missions_are_within_limits():
    config = DroneConfig()
    for path in EXAMPLES.glob("*.json"):
        mission = Mission.load(path)
        assert mission.validate_against(config.safety.max_altitude_m, config.safety.geofence_radius_m) == [], path.name


def test_orbit_example_flies():
    sim = Simulation(mission=Mission.load(EXAMPLES / "orbit_inspection.json"))
    result = sim.run_mission(200.0)
    assert result.mission_complete and result.landed
    track = [(f.true_x, f.true_y) for f in sim.vehicle.telemetry if f.active_task and f.active_task.startswith("orbit")]
    radii = [math.dist(p, (25.0, 0.0)) for p in track[len(track) // 4 :]]
    assert min(radii) > 7.0 and max(radii) < 12.5
