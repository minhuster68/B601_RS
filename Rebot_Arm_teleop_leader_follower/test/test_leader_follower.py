"""Unit tests for leader_follower terminal parsing, home ramp, and state machine."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import types

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from leader_follower import (  # noqa: E402
    JOINTS,
    LeaderFollower,
    parse_terminal_lines,
    step_home_ramp,
)


def _default_limits():
    lower = (-2.0, 0.0, 0.0, -2.0, -2.0, -2.0, 0.0)
    upper = (2.0, 3.0, 3.0, 2.0, 2.0, 2.0, 0.05)
    max_vel = (0.7,) * 6 + (0.06,)
    max_acc = (1.0,) * 6 + (0.15,)
    tracking = (0.6,) * 6 + (0.02,)
    return lower, upper, max_vel, max_acc, tracking


class _FakeParam:
    def __init__(self, value):
        self.value = value


class _FakeStamp:
    def __init__(self, ns: int = 0):
        self.sec = int(ns // 1_000_000_000)
        self.nanosec = int(ns % 1_000_000_000)


class _FakeTime:
    def __init__(self, ns: int):
        self.nanoseconds = ns

    def __sub__(self, other):
        return _FakeTime(self.nanoseconds - other.nanoseconds)

    def to_msg(self):
        return _FakeStamp(self.nanoseconds)


class _FakeClock:
    def __init__(self, now_fn):
        self._now_fn = now_fn

    def now(self):
        return _FakeTime(int(self._now_fn() * 1e9))


class _FakeLogger:
    def __init__(self):
        self.infos = []
        self.warnings = []

    def info(self, msg):
        self.infos.append(msg)

    def warning(self, msg):
        self.warnings.append(msg)


class _FakePublisher:
    def __init__(self, subscribers=1):
        self.published = []
        self._subscribers = subscribers

    def publish(self, msg):
        self.published.append(msg)

    def get_subscription_count(self):
        return self._subscribers


def _make_node(monkeypatch, *, lower=None, upper=None, now_ref=None, subscribers=1, **param_overrides):
    import leader_follower as lf

    if now_ref is None:
        now_ref = [100.0]
    default_lower, default_upper, _, _, default_tracking = _default_limits()
    params = {
        'lower': list(default_lower if lower is None else lower),
        'upper': list(default_upper if upper is None else upper),
        'max_velocity': [3.0] * 6 + [0.15],
        'tracking_error': list(default_tracking),
        'compliant_gripper': True,
        'home_arm_velocity': 0.7,
        'home_arm_acceleration': 1.0,
        'home_gripper_velocity': 0.06,
        'home_gripper_acceleration': 0.15,
        'home_settle_time_s': 0.5,
        'terminal_enter': False,
    }
    params.update(param_overrides)

    monkeypatch.setattr(lf.time, 'monotonic', lambda: now_ref[0])
    monkeypatch.setattr(lf.Time, 'from_msg', staticmethod(lambda msg: _FakeTime(msg.sec * 1_000_000_000 + msg.nanosec)))

    class _DummyResponse:
        def __init__(self):
            self.success = False
            self.message = ''

    class _DummySetBoolReq:
        def __init__(self, data=False):
            self.data = data

    class _DummySetBool:
        Request = _DummySetBoolReq
        Response = _DummyResponse

    class _DummyTrigger:
        Request = lambda: types.SimpleNamespace()  # noqa: E731
        Response = _DummyResponse

    class _DummyTeleopCommand:
        def __init__(self):
            self.header = types.SimpleNamespace(stamp=None)
            self.joint_names = []
            self.positions = []
            self.hold_arm = False
            self.hold_gripper = False

    monkeypatch.setattr(lf, 'SetBool', _DummySetBool)
    monkeypatch.setattr(lf, 'Trigger', _DummyTrigger)
    monkeypatch.setattr(lf, 'TeleopCommand', _DummyTeleopCommand)

    logger = _FakeLogger()
    publisher = _FakePublisher(subscribers=subscribers)
    clock = _FakeClock(lambda: now_ref[0])

    node = LeaderFollower.__new__(LeaderFollower)
    node.declare_parameter = lambda name, default: _FakeParam(params.get(name, default))
    node.get_clock = lambda: clock
    node.get_logger = lambda: logger
    node.create_client = lambda *_args, **_kwargs: types.SimpleNamespace(service_is_ready=lambda: False)
    node.create_subscription = lambda *_args, **_kwargs: object()
    node.create_publisher = lambda *_args, **_kwargs: publisher
    node.create_service = lambda *_args, **_kwargs: object()
    node.create_timer = lambda *_args, **_kwargs: object()
    node._logger = logger
    node._pub = publisher
    node._now = now_ref
    node._trigger_cls = _DummyTrigger
    node._setbool_cls = _DummySetBool

    # Run Node-independent init body by temporarily bypassing Node.__init__.
    monkeypatch.setattr(lf.Node, '__init__', lambda self, _name: None)
    LeaderFollower.__init__(node)
    return node


def _seed_fresh_follower(node, positions, now=None):
    if now is None:
        now = node._now[0]
    node.follower = (tuple(positions), _FakeTime(int(now * 1e9)), now)


def _seed_fresh_leader(node, positions, now=None):
    if now is None:
        now = node._now[0]
    node.leader = (tuple(positions), _FakeTime(int(now * 1e9)), now)


def _make_joint_state(positions, now):
    return types.SimpleNamespace(
        header=types.SimpleNamespace(stamp=_FakeStamp(int(now * 1e9))),
        name=list(JOINTS),
        position=list(positions),
    )


def _mark_controller_ready(node):
    node.controller_active = True
    node.controller_checked_at = node._now[0]


def test_parse_terminal_lines_buffers_and_classifies():
    cmds, rem = parse_terminal_lines(b'', b'ho')
    assert cmds == []
    assert rem == b'ho'

    cmds, rem = parse_terminal_lines(rem, b'me\r\n')
    assert cmds == ['home']
    assert rem == b''

    cmds, rem = parse_terminal_lines(b'', b'\n  H \r\n HOME\nfoo bar\npartial')
    assert cmds == ['toggle_or_cancel', 'home', 'home', 'unknown:foo bar']
    assert rem == b'partial'

    cmds, rem = parse_terminal_lines(rem, b'\n\xff\n')
    assert cmds == ['unknown:partial', 'unknown:\ufffd']
    assert rem == b''


def test_step_home_ramp_limits_snap_compliant_and_guard():
    lower, upper, max_vel, max_acc, tracking = _default_limits()
    cmd = (0.5, 1.0, 1.2, 0.4, -0.5, 0.3, 0.04)
    speed = (0.0,) * 7
    dt = 0.01

    # Compliant gripper lead cap: measured=0.04, lead=0.005 -> desired[6]=0.035.
    nxt, nxt_speed, err = step_home_ramp(cmd, speed, cmd, dt, lower, upper, max_vel, max_acc, tracking, True)
    assert err is None
    assert all(abs((n - c) / dt) <= v + 1e-12 for n, c, v in zip(nxt, cmd, max_vel))
    assert all(abs(s) <= a * dt + 1e-12 for s, a in zip(nxt_speed, max_acc))
    assert nxt[6] >= 0.035 - 1e-12

    # Verify compliant gripper lead cap directly with arm joints at zero so arm tracking guard doesn't trip first.
    arm_zero = (0.0,) * 6 + (0.04,)
    gc, gs = arm_zero, (0.0,) * 7
    for _ in range(50):
        gc, gs, err = step_home_ramp(gc, gs, arm_zero, dt, lower, upper, max_vel, max_acc, tracking, True)
        assert err is None
    assert gc[6] == pytest.approx(0.035, abs=1e-9)
    assert gs[6] == 0.0

    # Non-compliant gripper ramps strictly past the 0.035 compliant cap while still inside tracking guard.
    gc_nc, gs_nc = arm_zero, (0.0,) * 7
    for _ in range(30):
        gc_nc, gs_nc, err = step_home_ramp(
            gc_nc, gs_nc, arm_zero, dt, lower, upper, max_vel, max_acc, tracking, False
        )
        if err is not None:
            break
    assert gc_nc is not None
    assert gc_nc[6] < 0.035

    # Crossing snaps to desired and zeroes speed.
    near = (0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    snapped, snapped_speed, err = step_home_ramp(
        near, (-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), near, dt, lower, upper, max_vel, max_acc, tracking, False
    )
    assert err is None
    assert snapped[0] == 0.0
    assert snapped_speed[0] == 0.0

    # Tracking guard violation returns detail naming joint.
    bad_meas = list(cmd)
    bad_meas[2] = cmd[2] - 0.35  # |err| = 0.35 > 0.5 * 0.6 = 0.30
    nxt, nxt_speed, err = step_home_ramp(cmd, speed, tuple(bad_meas), dt, lower, upper, max_vel, max_acc, tracking, True)
    assert nxt is None and nxt_speed is None
    assert 'joint3' in err


@pytest.mark.parametrize(
    'override',
    [
        {'max_velocity': [0.0] * 7},
        {'max_velocity': [1.0] * 6},
        {'max_velocity': ['bad'] * 7},
        {'lower': [None] * 7},
        {'upper': [True] * 7},
        {'tracking_error': [float('nan')] * 7},
        {'tracking_error': [None] * 7},
        {'home_arm_velocity': -0.5},
        {'home_arm_velocity': 'bad'},
        {'home_arm_acceleration': True},
        {'home_arm_acceleration': None},
        {'home_gripper_velocity': float('inf')},
        {'home_gripper_velocity': '0.06'},
        {'home_gripper_acceleration': 0.0},
        {'home_settle_time_s': 0.0},
        {'home_settle_time_s': None},
    ],
)
def test_parameter_validation_rejects_bad_values(monkeypatch, override):
    with pytest.raises(ValueError):
        _make_node(monkeypatch, **override)


def test_home_velocity_clamped_to_max_velocity(monkeypatch):
    node = _make_node(
        monkeypatch,
        max_velocity=[0.3] * 6 + [0.04],
        home_arm_velocity=0.7,
        home_gripper_velocity=0.06,
    )
    assert node.home_velocity == pytest.approx((0.3,) * 6 + (0.04,))

    # Lower home_*_velocity than max_velocity stays at home_*_velocity.
    node2 = _make_node(
        monkeypatch,
        max_velocity=[3.0] * 6 + [0.15],
        home_arm_velocity=0.5,
        home_gripper_velocity=0.05,
    )
    assert node2.home_velocity == pytest.approx((0.5,) * 6 + (0.05,))


def test_go_home_clamps_initial_command_within_limits(monkeypatch):
    node = _make_node(monkeypatch)
    # Slightly outside [lower, upper] on joint2 (lower=0.0) and gripper (upper=0.05).
    pose = (0.2, -0.002, 0.5, 0.0, 0.0, 0.0, 0.052)
    _seed_fresh_follower(node, pose)
    _mark_controller_ready(node)
    resp = node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response())
    assert resp.success and node.home_active
    assert node.home_command[1] == 0.0
    assert node.home_command[6] == 0.05
    assert node.home_command[0] == 0.2


def test_go_home_rejects_preconditions(monkeypatch):
    # Zero outside joint limits
    node = _make_node(monkeypatch, lower=(0.1, 0.0, 0.0, -2.0, -2.0, -2.0, 0.0))
    _seed_fresh_follower(node, (0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.01))
    _mark_controller_ready(node)
    resp = node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response())
    assert not resp.success and 'limits' in resp.message.lower()

    # Stale follower
    node = _make_node(monkeypatch)
    _mark_controller_ready(node)
    resp = node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response())
    assert not resp.success and 'follower' in resp.message.lower()

    # Controller inactive
    node = _make_node(monkeypatch)
    _seed_fresh_follower(node, (0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.01))
    resp = node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response())
    assert not resp.success and 'controller' in resp.message.lower()

    # No command subscribers
    node = _make_node(monkeypatch, subscribers=0)
    _seed_fresh_follower(node, (0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.01))
    _mark_controller_ready(node)
    resp = node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response())
    assert not resp.success and 'controller' in resp.message.lower()


def test_go_home_from_idle_and_from_following_and_cancel_paths(monkeypatch):
    node = _make_node(monkeypatch)
    pose = (0.4, 0.8, 1.0, 0.2, -0.3, 0.1, 0.03)
    _seed_fresh_follower(node, pose)
    _seed_fresh_leader(node, (0.0,) * 7)
    _mark_controller_ready(node)

    # Start from idle
    resp = node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response())
    assert resp.success and node.home_active and node.home_command == pose

    # Second go_home cancels and holds
    resp2 = node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response())
    assert resp2.success and not node.home_active
    assert node._pub.published[-1].hold_arm is True
    assert node._pub.published[-1].hold_gripper is True

    # Start from following disengages following
    en = node.set_following(node._setbool_cls.Request(data=True), node._setbool_cls.Response())
    assert en.success and node.target is not None
    resp3 = node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response())
    assert resp3.success and node.home_active and node.target is None

    # enable_following(True) while homing cancels and returns success=False
    en_true = node.set_following(node._setbool_cls.Request(data=True), node._setbool_cls.Response())
    assert not en_true.success and not node.home_active and node.target is None
    assert node._pub.published[-1].hold_arm is True

    # enable_following(False) while homing cancels and returns success=True
    assert node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response()).success
    en_false = node.set_following(node._setbool_cls.Request(data=False), node._setbool_cls.Response())
    assert en_false.success and not node.home_active and node.target is None
    assert node._pub.published[-1].hold_arm is True


def test_terminal_enter_cancels_home_without_arming_following(monkeypatch):
    import leader_follower as lf

    node = _make_node(monkeypatch)
    pose = (0.3, 0.6, 0.6, 0.0, 0.0, 0.0, 0.02)
    _seed_fresh_follower(node, pose)
    _seed_fresh_leader(node, (0.0,) * 7)
    _mark_controller_ready(node)

    node.terminal = 123
    monkeypatch.setattr(lf.os, 'tcgetpgrp', lambda _fd: 1)
    monkeypatch.setattr(lf.os, 'getpgrp', lambda: 1)

    chunks = [b'h\n', b'\n']
    monkeypatch.setattr(lf.os, 'read', lambda _fd, _n: chunks.pop(0))

    node.check_enter()
    assert node.home_active and node.target is None

    node.check_enter()
    assert not node.home_active
    assert node.target is None  # Enter MUST cancel home, never start following.
    assert node._pub.published[-1].hold_arm is True


def test_check_enter_handles_eof_burst_and_oserror(monkeypatch):
    import leader_follower as lf

    node = _make_node(monkeypatch)
    pose = (0.3, 0.6, 0.6, 0.0, 0.0, 0.0, 0.02)
    _seed_fresh_follower(node, pose)
    _seed_fresh_leader(node, (0.0,) * 7)
    _mark_controller_ready(node)

    node.terminal = 123
    cancelled = []
    closed = []
    node.terminal_timer = types.SimpleNamespace(cancel=lambda: cancelled.append(True))
    monkeypatch.setattr(lf.os, 'tcgetpgrp', lambda _fd: 1)
    monkeypatch.setattr(lf.os, 'getpgrp', lambda: 1)
    monkeypatch.setattr(lf.os, 'close', lambda fd: closed.append(fd))

    # EOF (b'') is a harmless no-op.
    monkeypatch.setattr(lf.os, 'read', lambda _fd, _n: b'')
    node.check_enter()
    assert node.terminal == 123
    assert not cancelled and not closed
    assert not node.home_active and node.target is None
    assert len(node._pub.published) == 0

    # Burst b'h\n\n' starts homing then immediately cancels without arming following.
    monkeypatch.setattr(lf.os, 'read', lambda _fd, _n: b'h\n\n')
    node.check_enter()
    assert not node.home_active
    assert node.target is None
    assert node._pub.published[-1].hold_arm is True

    # OSError cancels timer, closes fd, and clears terminal handle.
    def _raise_oserror(_fd, _n):
        raise OSError('tty detached')

    monkeypatch.setattr(lf.os, 'read', _raise_oserror)
    node.check_enter()
    assert cancelled == [True]
    assert closed == [123]
    assert node.terminal is None


def test_home_completion_exact_zero_and_static_sag_settle(monkeypatch):
    # Exact zero completion
    node = _make_node(monkeypatch, home_settle_time_s=0.5)
    pose = (0.2, 0.4, 0.4, 0.1, -0.1, 0.1, 0.01)
    _seed_fresh_follower(node, pose)
    _mark_controller_ready(node)
    assert node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response()).success

    for _ in range(400):
        node._now[0] += 0.01
        _mark_controller_ready(node)
        node.update_command()
        if not node.home_active:
            break
        last = node._pub.published[-1]
        _seed_fresh_follower(node, last.positions)
    assert not node.home_active
    assert node.target is None
    assert node._pub.published[-1].hold_arm is True
    assert node._pub.published[-1].hold_gripper is True

    # Static sag completion waits home_settle_time_s (0.5 s)
    node2 = _make_node(monkeypatch, home_settle_time_s=0.5, compliant_gripper=False)
    sag = (0.02, 0.02, 0.0, 0.0, 0.0, 0.0, 0.002)
    _seed_fresh_follower(node2, sag)
    _mark_controller_ready(node2)
    assert node2.handle_go_home(node2._trigger_cls.Request(), node2._trigger_cls.Response()).success
    node2.home_command = (0.0,) * 7
    node2.home_speed = (0.0,) * 7

    zero_started = None
    for _ in range(100):
        node2._now[0] += 0.01
        _mark_controller_ready(node2)
        _seed_fresh_follower(node2, sag)
        node2.update_command()
        if zero_started is None:
            zero_started = node2._now[0]
        if not node2.home_active:
            break
    assert not node2.home_active
    assert node2._now[0] - zero_started == pytest.approx(0.5, abs=0.011)
    assert node2._pub.published[-1].hold_arm is True


def test_home_aborts_on_stale_inactive_delay_guard_and_ignores_leader(monkeypatch):
    # 1. Leader interruption / jump does NOT interfere with homing
    node = _make_node(monkeypatch)
    pose = (0.2, 0.5, 0.5, 0.0, 0.0, 0.0, 0.02)
    _seed_fresh_follower(node, pose)
    _seed_fresh_leader(node, (0.0,) * 7)
    _mark_controller_ready(node)
    assert node.handle_go_home(node._trigger_cls.Request(), node._trigger_cls.Response()).success
    node.receive_leader(_make_joint_state((1.5,) * 7, node._now[0] - 1.0))  # stale + huge jump
    assert node.home_active
    node._now[0] += 0.01
    _mark_controller_ready(node)
    _seed_fresh_follower(node, pose)
    node.update_command()
    assert node.home_active

    # 2. Stale follower in update_command cancels and holds
    node2 = _make_node(monkeypatch)
    _seed_fresh_follower(node2, pose)
    _mark_controller_ready(node2)
    assert node2.handle_go_home(node2._trigger_cls.Request(), node2._trigger_cls.Response()).success
    node2._now[0] += 0.25  # stale follower (> 0.20) and > 0.05 loop delay; make last_tick recent to isolate stale check
    node2.home_last_tick = node2._now[0] - 0.01
    _mark_controller_ready(node2)
    node2.update_command()
    assert not node2.home_active
    assert len(node2._pub.published) == 0

    # 3. Stale follower in receive_follower cancels and holds
    node3 = _make_node(monkeypatch)
    _seed_fresh_follower(node3, pose)
    _mark_controller_ready(node3)
    assert node3.handle_go_home(node3._trigger_cls.Request(), node3._trigger_cls.Response()).success
    node3.receive_follower(_make_joint_state(pose, node3._now[0] - 1.0))
    assert not node3.home_active
    assert node3._pub.published[-1].hold_arm is True

    # 4. Inactive controller cancels and holds
    node4 = _make_node(monkeypatch)
    _seed_fresh_follower(node4, pose)
    _mark_controller_ready(node4)
    assert node4.handle_go_home(node4._trigger_cls.Request(), node4._trigger_cls.Response()).success
    node4.controller_active = False
    node4._now[0] += 0.01
    _seed_fresh_follower(node4, pose)
    node4.update_command()
    assert not node4.home_active
    assert node4._pub.published[-1].hold_arm is True

    # 5. Loop delay (dt > 0.05 s) and invalid dt (<= 0 or NaN) cancel and hold with distinct messages.
    node5_delay = _make_node(monkeypatch)
    _seed_fresh_follower(node5_delay, pose)
    _mark_controller_ready(node5_delay)
    assert node5_delay.handle_go_home(node5_delay._trigger_cls.Request(), node5_delay._trigger_cls.Response()).success
    node5_delay.home_last_tick = node5_delay._now[0] - 0.06
    node5_delay.update_command()
    assert not node5_delay.home_active
    assert node5_delay._pub.published[-1].hold_arm is True
    assert '> 0.05 s' in node5_delay._logger.warnings[-1]

    for bad_dt in (0.0, -0.01, float('nan')):
        node5 = _make_node(monkeypatch)
        _seed_fresh_follower(node5, pose)
        _mark_controller_ready(node5)
        assert node5.handle_go_home(node5._trigger_cls.Request(), node5._trigger_cls.Response()).success
        node5.home_last_tick = node5._now[0] - bad_dt
        node5.update_command()
        assert not node5.home_active
        assert node5._pub.published[-1].hold_arm is True
        assert 'invalid dt' in node5._logger.warnings[-1].lower()
        assert '> 0.05 s' not in node5._logger.warnings[-1]

    # 6. Tracking guard abort during homing (direct offset)
    node6 = _make_node(monkeypatch)
    _seed_fresh_follower(node6, pose)
    _mark_controller_ready(node6)
    assert node6.handle_go_home(node6._trigger_cls.Request(), node6._trigger_cls.Response()).success
    node6.home_command = (pose[0] + 0.4,) + pose[1:]  # 0.4 > 0.5 * 0.6 = 0.3
    node6._now[0] += 0.01
    _mark_controller_ready(node6)
    _seed_fresh_follower(node6, pose)
    node6.update_command()
    assert not node6.home_active
    assert node6._pub.published[-1].hold_arm is True

    # 7. Dynamic stalled arm joint trips tracking guard while compliant_gripper=True
    node7 = _make_node(monkeypatch, compliant_gripper=True)
    far_pose = (0.4, 0.8, 1.0, 0.2, -0.3, 0.1, 0.04)
    _seed_fresh_follower(node7, far_pose)
    _mark_controller_ready(node7)
    assert node7.handle_go_home(node7._trigger_cls.Request(), node7._trigger_cls.Response()).success
    for _ in range(300):
        node7._now[0] += 0.01
        _mark_controller_ready(node7)
        node7.update_command()
        if not node7.home_active:
            break
        last = list(node7._pub.published[-1].positions)
        last[1] = far_pose[1]  # joint2 physically stalled
        _seed_fresh_follower(node7, last)
    assert not node7.home_active
    assert node7._pub.published[-1].hold_arm is True
    assert 'tracking guard' in node7._logger.warnings[-1].lower()
    assert 'joint2' in node7._logger.warnings[-1]
