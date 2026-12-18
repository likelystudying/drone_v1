import pytest

from pi_drone.autonomy.executive import HoverPolicy
from pi_drone.comms.protocol import Command, CommandKind
from pi_drone.hal.interfaces import DeviceState
from pi_drone.runtime.simulation import Simulation
from pi_drone.safety.monitor import SafetyAction
from pi_drone.types import FlightMode as M
from pi_drone.types import Severity


def tick(sim: Simulation, n: int = 1) -> None:
    sim.run(n * sim.control_period)


def test_boot_opens_devices_and_idles(sim):
    assert sim.vehicle.mode is M.IDLE
    assert all(state == "ready" for state in sim.devices.health().values())
    assert sim.vehicle.last_nav.position_valid


def test_idle_keeps_motors_off(sim):
    tick(sim, 10)
    assert all(m.throttle == 0.0 for m in sim.devices.motors)
    assert sim.world.total_thrust() == 0.0


def test_armed_spins_at_idle_without_lifting(sim):
    assert sim.vehicle.arm()
    tick(sim, 100)
    assert all(m.throttle == pytest.approx(sim.config.control.idle_throttle) for m in sim.devices.motors)
    assert sim.world.on_ground and sim.vehicle.landed


def test_mission_requires_policy(sim):
    assert sim.vehicle.arm()
    assert not sim.vehicle.start_mission()
    assert sim.vehicle.mode is M.ARMED


def test_arm_refused_with_faulty_device(sim):
    sim.devices.get("imu").mark_fault("test")
    assert not sim.vehicle.arm()
    assert "arming refused" in sim.vehicle.events.messages()[-1]


def test_arm_refused_on_low_battery():
    sim = Simulation(initial_soc=0.2)
    sim.boot()
    assert not sim.vehicle.arm()
    assert "battery" in sim.vehicle.modes.blocked_reason(M.ARMED)


def test_arm_refused_without_gps():
    sim = Simulation()
    sim.faults.add("gps", "dropout", 0.0)
    sim.boot(settle_s=0.5)
    assert sim.vehicle.modes.blocked_reason(M.ARMED) == "no GPS position"


def test_disarm_refused_in_flight(sim):
    v = sim.vehicle
    v.arm()
    v.commands.push(Command(CommandKind.MANUAL, 1, {"vd": -2.0}))
    tick(sim, 300)
    assert v.mode is M.MANUAL and not v.landed
    assert not v.disarm()


def test_commands_drive_mode_changes(sim):
    v = sim.vehicle
    v.commands.push(Command(CommandKind.ARM, 1))
    tick(sim)
    assert v.mode is M.ARMED
    v.commands.push(Command(CommandKind.MANUAL, 2, {"vd": -1.5}))
    tick(sim, 200)
    assert v.mode is M.MANUAL and v.manual_setpoint.velocity == (0.0, 0.0, -1.5)
    v.commands.push(Command(CommandKind.HOLD, 3))
    tick(sim)
    assert v.mode is M.HOLD
    v.commands.push(Command(CommandKind.PING, 4))
    v.commands.push(Command(CommandKind.SET_PARAM, 5, {"name": "gain", "value": 2}))
    v.commands.push(Command(CommandKind.LAND, 6))
    tick(sim)
    assert v.mode is M.LAND and v.blackboard["gain"] == 2
    v.commands.push(Command(CommandKind.KILL, 7))
    tick(sim)
    assert v.mode is M.ABORT


def test_rejected_command_is_logged(sim):
    sim.vehicle.commands.push(Command(CommandKind.START_MISSION, 1))
    tick(sim)
    warnings = sim.vehicle.events.filter(Severity.WARNING, "comms")
    assert warnings and "rejected" in warnings[-1].message


def test_hold_mode_keeps_position(sim):
    v = sim.vehicle
    v.arm()
    v.commands.push(Command(CommandKind.MANUAL, 1, {"vd": -2.0}))
    tick(sim, 250)
    v.commands.push(Command(CommandKind.HOLD, 2))
    tick(sim, 50)
    held = v.hold_position
    tick(sim, 400)
    pose = sim.world.true_pose()
    assert abs(pose.z - held[2]) < 0.5
    assert abs(pose.x - held[0]) < 0.5


def test_rc_sticks_fly_in_manual(sim):
    v = sim.vehicle
    v.arm()
    v.modes.transition(M.MANUAL, sim.world.time)
    sim.rc.set_sticks(throttle=0.6)
    tick(sim, 300)
    assert sim.world.true_pose().altitude > 2.0
    sim.rc.set_sticks(pitch=0.6)
    tick(sim, 300)
    assert sim.world.true_velocity().vn > 1.5


def test_land_mode_touches_down_and_auto_disarms(sim):
    v = sim.vehicle
    v.arm()
    v.commands.push(Command(CommandKind.MANUAL, 1, {"vd": -2.0}))
    tick(sim, 200)
    v.commands.push(Command(CommandKind.LAND, 2))
    sim.run(15.0, until=lambda s: s.vehicle.mode is M.IDLE)
    assert v.mode is M.IDLE
    assert sim.world.on_ground and not sim.world.crashed
    assert "auto disarm" in [t.reason for t in v.modes.history]


def test_safety_rtl_on_low_battery_in_flight():
    sim = Simulation(initial_soc=0.27)
    sim.boot()
    v = sim.vehicle
    v.arm()
    v.commands.push(Command(CommandKind.MANUAL, 1, {"vd": -2.0, "vn": 2.0}))
    sim.run(40.0, until=lambda s: s.vehicle.mode is M.RTL)
    assert v.mode is M.RTL
    assert v.safety.latched is SafetyAction.RTL


def test_kill_on_extreme_tilt(sim):
    v = sim.vehicle
    v.arm()
    v.commands.push(Command(CommandKind.MANUAL, 1, {"vd": -2.0}))
    tick(sim, 600)
    sim.faults.add("front_left", "dead", sim.world.time)
    sim.run(3.0, until=lambda s: s.vehicle.mode is M.ABORT)
    assert v.mode is M.ABORT
    assert all(m.throttle == 0.0 for m in sim.devices.motors)


def test_shutdown_closes_everything(sim):
    sim.vehicle.arm()
    sim.vehicle.shutdown()
    assert sim.vehicle.mode is M.SHUTDOWN
    assert all(d.state is DeviceState.CLOSED for d in sim.devices)


def test_telemetry_recorded_each_tick(sim):
    before = len(sim.vehicle.telemetry)
    tick(sim, 10)
    assert len(sim.vehicle.telemetry) == before + 10
    frame = sim.vehicle.telemetry.latest()
    assert frame.mode == "idle" and frame.true_x is not None and frame.battery_v is not None


def test_hover_policy_flight():
    sim = Simulation(policy=HoverPolicy(4.0, 2.0))
    result = sim.run_mission(60.0)
    assert result.mission_complete and not result.crashed
    assert result.summary["max_altitude_m"] == pytest.approx(4.0, abs=0.4)
