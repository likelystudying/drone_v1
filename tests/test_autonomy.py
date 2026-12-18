import math

import numpy as np
import pytest

from pi_drone.autonomy import plugins
from pi_drone.autonomy.behaviors import BehaviorState, GoTo, Land, Loiter, ReturnToLaunch, Takeoff, TurnTo
from pi_drone.autonomy.executive import EnergyMonitor, HoverPolicy, MissionExecutive
from pi_drone.autonomy.guidance import bearing, lawnmower, orbit_points, path_length, track_follow
from pi_drone.autonomy.interfaces import AutonomyContext, AutonomyPolicy, CompositePerception, Detection, Perception, PolicyStatus
from pi_drone.autonomy.mission import Mission, MissionError, Task, TaskKind, box_mission
from pi_drone.autonomy.perception import GeofencePerception, NullPerception, TerrainPerception
from pi_drone.types import RangeReading, SensorSnapshot, Setpoint

from .conftest import make_nav


def ctx(t: float = 0.0, landed: bool = False, soc: float | None = None, hazards: list[str] | None = None, **nav_kwargs) -> AutonomyContext:
    return AutonomyContext(t, make_nav(t=t, **nav_kwargs), Perception(t, hazards=hazards or []), battery_soc=soc, landed=landed)


# -- guidance -----------------------------------------------------------
def test_lawnmower_pattern():
    points = lawnmower((0.0, 0.0), 30.0, 20.0, 10.0)
    assert points == [(0, 0), (30, 0), (30, 10), (0, 10), (0, 20), (30, 20)]
    assert path_length(points) == pytest.approx(30 * 3 + 10 * 2)
    rotated = lawnmower((5.0, 5.0), 10.0, 0.5, 1.0, heading=math.pi / 2)
    assert rotated[1] == pytest.approx((5.0, 15.0))
    with pytest.raises(ValueError):
        lawnmower((0, 0), 0.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        lawnmower((0, 0), 1.0, 1.0, 0.0)


def test_orbit_points_on_circle():
    points = orbit_points((10.0, -5.0), 4.0, 8)
    assert len(points) == 8
    assert all(math.dist(p, (10.0, -5.0)) == pytest.approx(4.0) for p in points)
    with pytest.raises(ValueError):
        orbit_points((0, 0), 1.0, 2)


def test_track_follow_pulls_back_to_line_and_slows():
    cmd = track_follow(np.zeros(3), np.array([20.0, 0.0, 0.0]), np.array([5.0, 2.0, 0.0]), speed=4.0)
    assert cmd.position == pytest.approx((5.0, 0.0, 0.0))
    assert cmd.velocity == pytest.approx((4.0, 0.0, 0.0))
    assert cmd.cross_track == pytest.approx(2.0)
    near = track_follow(np.zeros(3), np.array([20.0, 0.0, 0.0]), np.array([19.5, 0.0, 0.0]), speed=4.0, decel=1.0)
    assert near.velocity[0] == pytest.approx(1.0)
    same = track_follow(np.ones(3), np.ones(3), np.zeros(3), 3.0)
    assert same.velocity == (0.0, 0.0, 0.0)
    assert bearing((0, 0), (0, 5)) == pytest.approx(math.pi / 2)


# -- mission ------------------------------------------------------------
def test_task_validation():
    with pytest.raises(MissionError, match="missing"):
        Task(TaskKind.GOTO, {"x": 1.0})
    with pytest.raises(MissionError, match="altitude"):
        Task(TaskKind.TAKEOFF, {"altitude": -1.0})
    with pytest.raises(MissionError, match="radius"):
        Task(TaskKind.ORBIT, {"center": [0, 0], "radius": 0})
    with pytest.raises(MissionError, match="timeout"):
        Task(TaskKind.LAND, timeout_s=0)
    with pytest.raises(MissionError, match="invalid task kind"):
        Task.from_dict({"kind": "flip"})


def test_mission_round_trip(tmp_path):
    mission = box_mission(10.0)
    path = tmp_path / "m.json"
    mission.save(path)
    loaded = Mission.load(path)
    assert loaded.to_dict() == mission.to_dict()
    with pytest.raises(MissionError, match="name"):
        Mission.from_dict({"tasks": []})
    with pytest.raises(MissionError, match="acceptance_radius"):
        Mission.from_dict({"name": "x", "acceptance_radius": 0})


def test_mission_expansion_and_estimates():
    mission = Mission("m", default_altitude=10.0, default_speed=5.0)
    mission.add(Task(TaskKind.TAKEOFF, {"altitude": 10.0}))
    mission.add(Task(TaskKind.SURVEY, {"origin": [0, 0], "width": 20, "height": 10, "spacing": 10}, name="s"))
    mission.add(Task(TaskKind.ORBIT, {"center": [0, 0], "radius": 5, "points": 4, "laps": 2}, name="o"))
    mission.add(Task(TaskKind.LOITER, {"duration": 5.0}))
    mission.add(Task(TaskKind.LAND))
    expanded = mission.expand()
    kinds = [t.kind for t in expanded.tasks]
    assert kinds.count(TaskKind.GOTO) == 4 + 9
    assert expanded.tasks[1].name == "s[0]"
    waypoints = mission.waypoints()
    assert waypoints[0] == (0.0, 0.0, 10.0)
    assert mission.estimated_distance() > 10.0
    assert mission.estimated_duration() > mission.estimated_distance() / 5.0 + 5.0


def test_mission_limits_check():
    mission = Mission("m")
    mission.add(Task(TaskKind.GOTO, {"x": 500.0, "y": 0.0, "altitude": 200.0}))
    problems = mission.validate_against(120.0, 300.0)
    assert any("altitude" in p for p in problems)
    assert any("geofence" in p for p in problems)
    assert any("takeoff" in p for p in problems)
    assert box_mission().validate_against(120.0, 300.0) == []


# -- behaviors ----------------------------------------------------------
def test_takeoff_behavior():
    b = Takeoff(10.0)
    sp = b.step(ctx(x=1.0, y=2.0, yaw=0.4))
    assert sp.position == (1.0, 2.0, -10.0) and sp.yaw == 0.4
    b.step(ctx(t=5.0, x=1.0, y=2.0, altitude=9.8))
    assert b.state is BehaviorState.DONE and b.progress() == 1.0


def test_takeoff_times_out():
    b = Takeoff(10.0, timeout_s=5.0)
    b.step(ctx())
    b.step(ctx(t=6.0))
    assert b.state is BehaviorState.FAILED and "timed out" in b.message


def test_goto_behavior_faces_travel_and_finishes():
    b = GoTo(20.0, 20.0, 10.0, speed=5.0, acceptance=1.0)
    sp = b.step(ctx(altitude=10.0))
    assert b.yaw == pytest.approx(math.pi / 4)
    assert sp.velocity is not None and np.linalg.norm(sp.velocity) == pytest.approx(5.0)
    b.step(ctx(t=1.0, x=10.0, y=10.0, altitude=10.0))
    assert 0.4 < b.progress() < 0.6
    b.step(ctx(t=2.0, x=19.6, y=19.8, altitude=10.0))
    assert b.done


def test_loiter_and_turn():
    loiter = Loiter(3.0)
    sp = loiter.step(ctx(x=4.0, altitude=5.0))
    assert sp.position == (4.0, 0.0, -5.0)
    loiter.step(ctx(t=3.5))
    assert loiter.done
    turn = TurnTo(4.0)
    assert turn.step(ctx()).yaw == pytest.approx(4.0 - 2 * math.pi)
    turn.step(ctx(t=1.0, yaw=4.0 - 2 * math.pi))
    assert turn.done


def test_land_behavior_profile():
    b = Land(speed=1.0, final_speed=0.3, flare_agl=2.0)
    sp = b.step(ctx(altitude=10.0, agl=10.0))
    assert sp.velocity[2] == 1.0
    sp = b.step(ctx(t=1.0, altitude=1.0, agl=1.0))
    assert sp.velocity[2] == 0.3
    sp = b.step(ctx(t=1.2, x=1.0, altitude=1.0, agl=1.0, position_valid=False))
    assert sp.velocity[0] == 0.0
    sp = b.step(ctx(t=3.0, landed=True))
    assert b.done and sp.idle


def test_return_to_launch_phases():
    b = ReturnToLaunch(15.0, 5.0)
    b.step(ctx(x=30.0, altitude=8.0))
    assert b.phase == "climb"
    b.step(ctx(t=5.0, x=30.0, altitude=15.0))
    assert b.phase == "return"
    b.step(ctx(t=6.0, x=30.0, altitude=15.0))
    b.step(ctx(t=12.0, x=0.2, altitude=15.0))
    assert b.phase == "land"
    b.step(ctx(t=13.0, altitude=10.0))
    b.step(ctx(t=40.0, landed=True))
    b.step(ctx(t=40.1, landed=True))
    assert b.done


# -- executive ----------------------------------------------------------
def simple_mission() -> Mission:
    m = Mission("t", default_altitude=5.0, default_speed=2.0)
    m.add(Task(TaskKind.TAKEOFF, {"altitude": 5.0}))
    m.add(Task(TaskKind.GOTO, {"x": 10.0, "y": 0.0}))
    m.add(Task(TaskKind.LAND))
    return m


def test_executive_runs_tasks_in_order():
    ex = MissionExecutive(simple_mission(), energy_check=False)
    ex.start(ctx())
    ex.decide(ctx())
    assert ex.status().active_task == "takeoff"
    ex.decide(ctx(t=5.0, altitude=5.0))
    ex.decide(ctx(t=5.1, altitude=5.0))
    assert ex.status().active_task == "goto"
    ex.decide(ctx(t=10.0, x=9.8, altitude=5.0))
    ex.decide(ctx(t=10.1, x=9.8, altitude=5.0))
    assert ex.status().active_task == "land"
    ex.decide(ctx(t=20.0, x=9.8, landed=True))
    ex.decide(ctx(t=22.0, x=9.8, landed=True))
    status = ex.status()
    assert status.complete and status.progress == 1.0
    assert ex.decide(ctx(t=23.0, landed=True)).idle
    assert ex.completed == ["takeoff", "goto", "land"]


def test_executive_reports_failure():
    m = Mission("t")
    m.add(Task(TaskKind.TAKEOFF, {"altitude": 5.0}, timeout_s=1.0))
    ex = MissionExecutive(m, energy_check=False)
    ex.start(ctx())
    ex.decide(ctx())
    ex.decide(ctx(t=2.0))
    assert ex.status().failed


def test_executive_empty_mission_completes():
    ex = MissionExecutive(Mission("empty"), energy_check=False)
    ex.start(ctx())
    sp = ex.decide(ctx(altitude=3.0))
    assert ex.status().complete
    assert sp.position == (0.0, 0.0, -3.0)


def test_executive_climbs_over_terrain():
    ex = MissionExecutive(simple_mission(), energy_check=False, climb_on_terrain_m=4.0)
    ex.start(ctx())
    ex.decide(ctx(altitude=5.0))
    ex.decide(ctx(t=0.1, altitude=5.0))
    sp = ex.decide(ctx(t=0.2, altitude=5.0, hazards=["terrain_close"]))
    assert ex.current.target[2] == pytest.approx(-9.0)
    assert sp.velocity[2] < 0.0  # climbing
    assert ex.terrain_offset == 4.0


def test_energy_monitor_triggers_return():
    monitor = EnergyMonitor(cruise_speed=5.0, reserve_soc=0.1)
    far = ctx(x=200.0, altitude=20.0, soc=0.25)
    assert not monitor.must_return(far)
    monitor.update(0.0, 0.30)
    monitor.update(10.0, 0.28)  # 0.2 %/s
    assert monitor.rate == pytest.approx(0.002)
    assert monitor.time_remaining(0.3) == pytest.approx(100.0)
    assert monitor.time_to_home(far) == pytest.approx(40.0 + 20.0 / 0.7)
    assert monitor.must_return(far)
    assert not monitor.must_return(ctx(soc=None))


def test_executive_energy_rtl():
    ex = MissionExecutive(simple_mission())
    ex.start(ctx())
    ex.decide(ctx(t=0.0, altitude=5.0, x=100.0, soc=0.20))
    ex.decide(ctx(t=2.0, altitude=5.0, x=100.0, soc=0.19))
    ex.decide(ctx(t=4.0, altitude=5.0, x=100.0, soc=0.18))
    assert ex.returning
    assert ex.status().active_task == "energy_rtl"


def test_hover_policy():
    policy = HoverPolicy(3.0, 1.0)
    policy.start(ctx())
    assert policy.decide(ctx()).position[2] == -3.0
    assert policy.status().active_task == "takeoff"


# -- perception ---------------------------------------------------------
def test_terrain_perception():
    module = TerrainPerception(min_clearance_m=3.0, min_altitude_m=4.0)
    snap = SensorSnapshot(1.0, rangefinder=RangeReading(1.0, 2.0))
    result = module.process(snap, make_nav(altitude=10.0, agl=2.0))
    assert result.hazards == ["terrain_close"]
    ground = result.closest("ground")
    assert ground is not None and ground.position[2] == pytest.approx(-8.0)
    assert module.process(SensorSnapshot(1.0), make_nav()).detections == []


def test_geofence_perception():
    module = GeofencePerception(100.0, margin=0.8)
    assert module.process(SensorSnapshot(0.0), make_nav(x=50.0)).hazards == []
    near = module.process(SensorSnapshot(0.0), make_nav(x=90.0))
    assert near.hazards == ["near_geofence"]
    assert near.of_kind("geofence")[0].range_m == pytest.approx(10.0)
    with pytest.raises(ValueError):
        GeofencePerception(100.0, margin=1.5)


def test_composite_perception_merges():
    composite = CompositePerception([NullPerception(), GeofencePerception(10.0)])
    result = composite.process(SensorSnapshot(2.0), make_nav(x=20.0))
    assert result.timestamp == 2.0 and "near_geofence" in result.hazards
    composite.reset()
    assert Perception(0.0, [Detection("a", 1.0)]).closest() is None


# -- plugins ------------------------------------------------------------
class StraightUp(AutonomyPolicy):
    def decide(self, context):
        return Setpoint(velocity=(0.0, 0.0, -1.0))

    def status(self):
        return PolicyStatus("up")


def test_plugin_registry_round_trip():
    plugins.register_policy("straight_up")(lambda mission=None: StraightUp())
    try:
        assert "straight_up" in plugins.available_policies()
        policy = plugins.create_policy("straight_up")
        assert isinstance(policy, StraightUp)
        with pytest.raises(plugins.PluginError, match="already registered"):
            plugins.register_policy("straight_up")(lambda: StraightUp())
    finally:
        plugins.unregister("straight_up")
    assert "straight_up" not in plugins.available_policies()


def test_plugin_errors_and_builtins():
    assert {"executive", "hover"} <= set(plugins.available_policies())
    assert {"null", "terrain", "geofence"} <= set(plugins.available_perception())
    assert isinstance(plugins.create_perception("terrain"), TerrainPerception)
    with pytest.raises(plugins.PluginError, match="unknown policy"):
        plugins.create_policy("nope")
    plugins.register_policy("broken")(lambda: object())
    try:
        with pytest.raises(plugins.PluginError, match="did not return"):
            plugins.create_policy("broken")
    finally:
        plugins.unregister("broken")
