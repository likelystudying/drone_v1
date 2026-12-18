import pytest

from pi_drone.runtime.state_machine import TRANSITIONS, InvalidTransition, ModeStateMachine
from pi_drone.types import FlightMode as M


def test_every_mode_has_transition_entry():
    assert set(TRANSITIONS) == set(M)
    assert TRANSITIONS[M.SHUTDOWN] == set()


def test_basic_flow_and_history():
    sm = ModeStateMachine()
    seen = []
    sm.add_listener(seen.append)
    for t, mode in enumerate([M.IDLE, M.ARMED, M.MISSION, M.RTL, M.LAND, M.ARMED, M.IDLE]):
        sm.transition(mode, float(t))
    assert sm.mode is M.IDLE
    assert len(sm.history) == len(seen) == 7
    assert sm.time_in_mode(10.0) == pytest.approx(4.0)


def test_invalid_and_repeated_transitions():
    sm = ModeStateMachine()
    with pytest.raises(InvalidTransition, match="not allowed"):
        sm.transition(M.MISSION, 0.0)
    sm.transition(M.IDLE, 0.0)
    with pytest.raises(InvalidTransition, match="already"):
        sm.transition(M.IDLE, 0.0)
    assert not sm.try_transition(M.LAND, 0.0)


def test_guards_block_with_reason():
    sm = ModeStateMachine(M.IDLE)
    sm.add_guard(M.ARMED, lambda: "no GPS")
    assert sm.blocked_reason(M.ARMED) == "no GPS"
    assert not sm.try_transition(M.ARMED, 0.0)


def test_motor_and_flying_flags():
    sm = ModeStateMachine(M.ARMED)
    assert sm.motors_enabled and not sm.flying
    sm.transition(M.HOLD, 0.0)
    assert sm.flying
    sm.transition(M.ABORT, 1.0)
    assert not sm.motors_enabled
    sm.transition(M.SHUTDOWN, 2.0)
    assert sm.terminal
