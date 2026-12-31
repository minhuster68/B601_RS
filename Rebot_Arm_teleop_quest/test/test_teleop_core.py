"""No ROS nodes or CAN: kinematics, clutch, limit and disconnect regressions."""
from pathlib import Path
import sys
import numpy as np
import pytest
import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'scripts'))
from teleop_core import Kinematics, TeleopPolicy


@pytest.fixture
def kin():
    root = PACKAGE.parent
    motors = yaml.safe_load((root / 'Rebot_Arm_hardware/config/motors.yaml').read_text())
    return Kinematics(root / 'Rebot_Arm_description/RS_description/urdf/ReBot_Arm_RS.urdf', motors)


def measured():
    return np.array([0., 1., 1.2, 0., 0., 0., .02])


def feed(policy, q, now, hand=(0., 0., 0.), grip=False, trigger=False):
    policy.feedback(q, now)
    policy.pose(hand, now)
    policy.trigger_state(trigger, now)
    policy.grip(grip, now)


@pytest.mark.parametrize('axis', range(3))
def test_xyz_ik_keeps_orientation_and_respects_limits(kin, axis):
    q = measured(); p, r = kin.fk(q)
    target = p.copy(); target[axis] += .01
    result = kin.solve(target, r, q)
    assert result is not None
    actual_p, actual_r = kin.fk(result)
    assert np.linalg.norm(target - actual_p) < .0005
    assert np.linalg.norm(r - actual_r) < .008
    assert np.all(result[:6] >= kin.lower[:6] + .02 - 1e-9)
    assert np.all(result[:6] <= kin.upper[:6] - .02 + 1e-9)


def test_waits_for_feedback_release_and_grip_edge(kin):
    t = TeleopPolicy(kin)
    assert t.tick(0, .02) is None
    feed(t, measured(), 0, grip=True)
    assert not t.active
    feed(t, measured(), .02, grip=False)
    feed(t, measured(), .04, grip=True)
    assert t.active
    p, r = kin.fk(measured())
    np.testing.assert_allclose(t.origin, p)
    np.testing.assert_allclose(t.rotation, r)


def test_xyz_mapping_uses_anchor_and_hold_reanchors_to_encoder(kin):
    t = TeleopPolicy(kin); q = measured()
    feed(t, q, 0); feed(t, q, .02, grip=True)
    feed(t, q, .04, hand=(-.01, .01, .01), grip=True)
    for i in range(1, 100):
        now=.04+i*.02
        feed(t, q, now, hand=(-.01, .01, .01), grip=True)
        command=t.tick(now,.02)
        q=command.copy()  # ideal mock encoder
    p, _=kin.fk(q); initial, _=kin.fk(measured())
    np.testing.assert_allclose(p, initial+[.01,-.01,.01], atol=.001)
    feed(t, q, 2.1, grip=False)
    held=t.command.copy()
    feed(t, q, 2.12, hand=(1,1,1), grip=False)
    t.tick(2.12,.02)
    np.testing.assert_allclose(t.command[:6],held[:6])


def test_disconnect_freezes_gripper_and_requires_release(kin):
    t = TeleopPolicy(kin); q=measured()
    feed(t,q,0);feed(t,q,.02,grip=True,trigger=True)
    t.tick(.02,.02)
    np.testing.assert_allclose(t.tick(1.,.02),q)
    assert t.need_release and not t.active
    feed(t,q,1.02,grip=True,trigger=False)
    np.testing.assert_allclose(t.tick(1.02,.02),q)
    assert not t.active
    feed(t,q,1.04,grip=False);feed(t,q,1.06,grip=True)
    assert t.active


def test_mit_gripper_contact_keeps_position_lead_below_tracking_guard(kin):
    policy = TeleopPolicy(kin, live=True, compliant_gripper=True)
    q = measured()
    q[6] = .02
    feed(policy, q, 0.)
    for cycle in range(1, 101):
        now = cycle * .02
        feed(policy, q, now, grip=True, trigger=False)
        command = policy.tick(now, .02)
    assert policy.active
    assert not policy.need_release
    assert command[6] == pytest.approx(q[6] - .25 * kin.tracking[6])


def test_invalid_data_and_live_tracking_guard(kin):
    t=TeleopPolicy(kin,live=True);q=measured()
    feed(t,q,0);feed(t,q,.02,grip=True)
    t.command[0] += .6 * kin.tracking[0]
    t.tick(.02,.02)
    assert t.status=='TRACKING_GUARD' and t.need_release
    assert not t.feedback([np.nan]*7,.04)
    assert not t.pose([np.inf,0,0],.04)
    t.tick(.04,.02)
    assert not t.active


def test_trigger_and_velocity_limits(kin):
    t=TeleopPolicy(kin);q=measured()
    feed(t,q,0)
    last=q.copy()
    for i in range(1,150):
        now=i*.02
        feed(t,q,now,trigger=True)
        q=t.tick(now,.02)
        assert np.all(np.abs(q-last) <= kin.velocity*.02+1e-10)
        last=q.copy()
    assert abs(q[6]-.04)<.001
    for i in range(150,450):
        now=i*.02
        feed(t,q,now,trigger=False)
        q=t.tick(now,.02)
    assert q[6]<.001


def test_far_goal_is_bounded_and_reverse_does_not_unwind_remote_target(kin):
    t=TeleopPolicy(kin);q=measured()
    feed(t,q,0);feed(t,q,.02,grip=True)
    feed(t,q,.04,hand=(-10,0,0),grip=True)
    command=t.tick(.04,.02)
    assert np.all(command>=kin.lower) and np.all(command<=kin.upper)
    assert t.status=='SOFT_LIMIT_OR_IK'
    np.testing.assert_allclose(t.anchor,[-10,0,0])
    origin=t.origin.copy()
    feed(t,q,.06,hand=(-9.999,0,0),grip=True)
    np.testing.assert_allclose(t.origin + (t.hand-t.anchor)*[-1,-1,1], origin+[-.001,0,0])


def test_boundary_start_does_not_jump_and_can_move_inward(kin):
    q=measured();q[0]=kin.lower[0]
    p,r=kin.fk(q)
    result=kin.solve(p,r,q)
    np.testing.assert_allclose(result,q)
    assert kin.solve(np.array([100.,100.,100.]),r,q) is None


def test_input_age_diagnostics_identifies_missing_and_delayed_streams(kin):
    t = TeleopPolicy(kin)
    assert all(age is None for age in t.input_ages(1.).values())
    feed(t, measured(), 1.)
    t.feedback(measured(), 1.4)
    ages = t.input_ages(1.41)
    assert ages['feedback'] < t.feedback_timeout
    assert ages['pose'] > t.timeout
    assert ages['grip'] > t.timeout
    assert ages['trigger'] > t.timeout


@pytest.mark.parametrize('axis', range(3))
def test_six_axis_relative_rotation_mapping_and_ik(kin, axis):
    import pinocchio as pin
    t = TeleopPolicy(kin, rotation_mode='rpy')
    q = measured()
    initial_hand = pin.exp3(np.array([.15, -.2, .3]))
    def pose(rotation, now):
        assert t.pose([0., 0., 0.], now, pin.Quaternion(rotation).coeffs())
        t.feedback(q, now); t.trigger_state(False, now)
    pose(initial_hand, 0.)
    t.grip(False, 0.); t.grip(True, .01)
    initial_p, initial_r = kin.fk(q)
    p, r = t.requested_pose()
    np.testing.assert_allclose(p, initial_p)
    np.testing.assert_allclose(r, initial_r, atol=1e-12)
    vector = np.zeros(3); vector[axis] = .05
    pose(pin.exp3(vector) @ initial_hand, .02)
    p, r = t.requested_pose()
    axes = np.diag([-1., -1., 1.])
    expected = axes @ pin.exp3(vector) @ axes @ initial_r
    np.testing.assert_allclose(r, expected, atol=1e-12)
    solved = kin.solve(p, r, q)
    assert solved is not None
    actual_p, actual_r = kin.fk(solved)
    assert np.linalg.norm(actual_p - p) < .0005
    assert np.linalg.norm(pin.log3(r @ actual_r.T)) < .005
    # Quaternion sign represents the same rotation; invalid data must disarm.
    assert t.pose([0.,0.,0.], .03, -pin.Quaternion(pin.exp3(vector) @ initial_hand).coeffs())
    np.testing.assert_allclose(t.requested_pose()[1], expected, atol=1e-12)
    assert not t.pose([0.,0.,0.], .04, [0.,0.,0.,0.])
    t.tick(.04,.02)
    assert not t.active


@pytest.mark.parametrize('live', [False, True])
def test_six_axis_hold_reclutch_and_disconnect(kin, live):
    import pinocchio as pin
    t = TeleopPolicy(kin, live=live, rotation_mode='rpy'); q = measured()
    hand = pin.exp3(np.array([.2,.1,-.3]))
    t.feedback(q,0); t.pose([0,0,0],0,pin.Quaternion(hand).coeffs())
    t.trigger_state(False,0); t.grip(False,0); t.grip(True,0)
    for i in range(1,101):
        now=i*.02
        t.feedback(q,now); t.trigger_state(False,now);t.grip(True,now)
        t.pose([-.005,0,.005],now,pin.Quaternion(pin.exp3(np.array([0.,0.,.05]))@hand).coeffs())
        q=t.tick(now,.02)
    assert t.status=='TELEOP_6D'
    p,r=kin.fk(q)
    assert np.linalg.norm(pin.log3(r @ t.rotation.T)) > .03
    t.grip(False,2.02)
    held=t.command.copy()
    t.pose([1,2,3],2.04,pin.Quaternion(hand).coeffs())
    t.feedback(q,2.04);t.trigger_state(False,2.04);t.grip(False,2.04)
    t.tick(2.04,.02)
    np.testing.assert_allclose(t.command[:6],held[:6])
    t.grip(True,2.05)
    np.testing.assert_allclose(t.requested_pose()[0],p)
    np.testing.assert_allclose(t.requested_pose()[1],r,atol=1e-12)
    t.tick(3.,.02)
    assert t.need_release and not t.active


def test_six_axis_blocked_rotation_rebases_without_windup(kin):
    import pinocchio as pin
    t = TeleopPolicy(kin, rotation_mode='rpy'); q = measured()
    t.feedback(q, 0.); t.pose([0,0,0], 0., [0,0,0,1])
    t.trigger_state(False, 0.); t.grip(False, 0.); t.grip(True, 0.)
    turn = pin.exp3(np.array([0.,0.,2.]))
    t.feedback(q,.02); t.trigger_state(False,.02); t.grip(True,.02)
    t.pose([100.,0,0], .02, pin.Quaternion(turn).coeffs())
    t.tick(.02,.02)
    assert t.status == 'SOFT_LIMIT_OR_IK'
    accepted_p, accepted_r = kin.fk(t.command)
    np.testing.assert_allclose(t.requested_pose()[0], accepted_p, atol=1e-10)
    np.testing.assert_allclose(t.requested_pose()[1], accepted_r, atol=1e-10)
    # A small reverse hand rotation produces a small reverse target immediately.
    t.pose([100.,0,0], .04, pin.Quaternion(pin.exp3(np.array([0.,0.,-.01]))@turn).coeffs())
    expected=pin.exp3(np.array([0.,0.,-.01]))@accepted_r
    np.testing.assert_allclose(t.requested_pose()[1],expected,atol=1e-10)


def test_six_axis_live_keeps_tracking_guard_and_rejects_bad_quaternion(kin):
    t = TeleopPolicy(kin, live=True, rotation_mode='rpy')
    q = measured()
    t.feedback(q, 0.); t.pose([0,0,0], 0., [0,0,0,1])
    t.trigger_state(False, 0.); t.grip(False, 0.); t.grip(True, 0.)
    t.command[0] += kin.tracking[0] * .6
    command = t.tick(.02, .02)
    assert t.status == 'TRACKING_GUARD'
    assert t.need_release and not t.active
    np.testing.assert_allclose(command, q)
    assert not t.pose([0,0,0], .04, [np.nan,0,0,1])
    t.tick(.04,.02)
    assert not t.active


@pytest.mark.parametrize('live', [False, True])
def test_a_home_reaches_urdf_zero_with_bounded_motion_and_closes_gripper(kin, live):
    t = TeleopPolicy(kin, live=live)
    q = measured()
    feed(t, q, 0.)
    # A held on first receipt must never start a home motion.
    assert t.home_button_state(True, 0.) is None
    t.home_button_state(False, .01)
    assert t.home_button_state(True, .02) == 'HOME_STARTED'
    before = q.copy()
    for i in range(1, 401):
        now = .02 + i*.02
        feed(t, q, now, trigger=(i > 10))  # Trigger changes must not reopen fingers while homing.
        t.home_button_state(False, now)
        command = t.tick(now, .02)
        assert np.all(np.abs(command - before) <= kin.velocity*.02 + 1e-10)
        assert np.all(command >= kin.lower) and np.all(command <= kin.upper)
        assert command[6] <= before[6] + 1e-10
        before = command.copy()
        if live: q = command.copy()
        if t.status == 'HOME_REACHED': break
    assert t.status == 'HOME_REACHED'
    assert t.home_holding and not t.home_active
    np.testing.assert_allclose(t.command[:6], 0., atol=1e-6)
    assert abs(t.command[6]) < 1e-6
    assert t.home_gripper_closed and not t.home_gripper_hold
    # Home completion needs no second A press: grip starts teleop from encoder.
    q = t.command.copy()
    feed(t, q, now+.01, grip=True, trigger=t.trigger)
    assert t.active and not t.home_active and not t.home_holding
    np.testing.assert_allclose(t.command, q)
    # Restore normal gripper control only on a new trigger transition.
    t.trigger_state(not t.trigger, now+.01)
    assert not t.home_gripper_hold and not t.home_gripper_closed


def test_home_blocked_during_grip_and_cancelled_by_grip_or_stale_button(kin):
    t = TeleopPolicy(kin); q=measured()
    feed(t,q,0.);feed(t,q,.02,grip=True)
    t.home_button_state(False,.02)
    assert t.home_button_state(True,.03) == 'HOME_BLOCKED_RELEASE_GRIP'
    assert not t.home_active
    feed(t,q,.04,grip=False);t.home_button_state(False,.04)
    assert t.home_button_state(True,.05) == 'HOME_STARTED'
    feed(t,q,.06,grip=True)
    assert not t.home_active and not t.active and t.need_release
    np.testing.assert_allclose(t.command,q)
    feed(t,q,.08,grip=False);t.home_button_state(False,.08)
    assert t.home_button_state(True,.09)=='HOME_STARTED'
    # Other inputs are fresh, but loss of A's heartbeat must also cancel home.
    feed(t,q,.5)
    t.tick(.5,.02)
    assert not t.home_active
    assert t.need_release
    # No automatic continuation while A remains held after a disconnect.
    assert t.home_button_state(True,.51) is None


def test_home_rejects_zero_excluded_by_configuration_and_latches_tracking_guard(kin):
    t=TeleopPolicy(kin,live=True);q=measured();feed(t,q,0.)
    t.home_button_state(False,0.)
    kin.lower[1]=.1
    assert t.home_button_state(True,.01)=='HOME_BLOCKED_ZERO_OUTSIDE_LIMITS'
    assert not t.home_active
    kin.lower[1]=0.
    t.home_button_state(False,.02)
    assert t.home_button_state(True,.03)=='HOME_STARTED'
    t.command[0] += .6 * kin.tracking[0]
    t.tick(.03,.02)
    assert t.status=='TRACKING_GUARD'
    assert not t.home_active and not t.home_holding
    np.testing.assert_allclose(t.command,q)


def test_second_a_press_cancels_home_and_held_a_does_not_repeat(kin):
    t=TeleopPolicy(kin);q=measured();feed(t,q,0.)
    t.home_button_state(False,0.)
    assert t.home_button_state(True,.01)=='HOME_STARTED'
    assert t.home_button_state(True,.02) is None
    assert t.home_active
    t.home_button_state(False,.03)
    assert t.home_button_state(True,.04)=='HOME_CANCELLED_BY_A'
    assert not t.home_active and not t.home_holding
    np.testing.assert_allclose(t.command,q)
    feed(t,q,.06)
    assert t.home_button_state(True,.06) is None
    t.tick(.06,.02)
    assert not t.home_active


def test_home_waits_for_gripper_and_cancel_freezes_partial_closure(kin):
    t = TeleopPolicy(kin)
    q = np.zeros(7); q[6] = .04
    feed(t, q, 0.); t.home_button_state(False, 0.)
    assert t.home_button_state(True, .01) == 'HOME_STARTED'
    for i in range(1, 25):
        now = .01 + i*.02
        feed(t, q, now, trigger=True)
        t.home_button_state(False, now)
        q = t.tick(now, .02)
    assert t.home_active and t.status == 'HOME_MOVING'
    assert 0 < q[6] < .04
    # A second press cancels, preserving the partly open actual jaws.
    t.feedback(q, now+.01)
    assert t.home_button_state(True, now+.01) == 'HOME_CANCELLED_BY_A'
    frozen = q.copy()
    for i in range(1, 20):
        stamp = now + .01 + i*.02
        feed(t, q, stamp, trigger=True)
        t.home_button_state(False, stamp)
        q = t.tick(stamp, .02)
    np.testing.assert_allclose(q, frozen)
    assert not t.home_gripper_closed and t.home_gripper_hold


def test_ik_diagnostic_separates_bound_clipping_from_iteration_exhaustion(kin, monkeypatch):
    import pinocchio as pin
    q = measured(); q[0] = kin.upper[0] - .04
    outside = q.copy(); outside[0] = kin.upper[0]
    p, r = kin.fk(outside)
    assert kin.solve(p, r, q) is None
    detail = kin.last_ik_diagnostic
    assert detail['reason'] == 'IK_BOUND_CLIPPED'
    assert 'joint1' in detail['clipped_joints']
    assert detail['evaluated_iteration'] == 20
    assert detail['position_residual_m'] > 0
    assert detail['weighted_jacobian_sigma_min'] >= 0
    # Stalled numerical iteration inside all bounds is not labelled a limit.
    q = measured(); p, r = kin.fk(q)
    monkeypatch.setattr(np.linalg, 'solve', lambda a, b: np.zeros_like(b))
    assert kin.solve(p + [.01,0,0], r, q) is None
    detail = kin.last_ik_diagnostic
    assert detail['reason'] == 'IK_NOT_CONVERGED'
    assert detail['clipped_joints'] == []
    np.testing.assert_allclose(detail['position_residual_m'], .01)
    assert kin.solve(p, r, q) is not None
    assert kin.last_ik_diagnostic is None  # No stale failure after success.


def test_tracking_diagnostic_records_joint_and_pre_hold_values(kin):
    t=TeleopPolicy(kin, live=True); q=measured();feed(t,q,0.)
    arm_error = .6 * kin.tracking[3]
    gripper_error = .6 * kin.tracking[6]
    t.command[3] += arm_error
    t.command[6] += gripper_error
    result=t.tick(.02,.02)
    assert t.status == 'TRACKING_GUARD'
    np.testing.assert_allclose(result,q)
    detail=t.diagnostic
    assert detail['reason']=='TRACKING_GUARD'
    assert 'before_controller_limiter' in detail['comparison']
    arm, finger = detail['joints']
    assert arm['joint']=='joint4' and arm['unit']=='rad'
    np.testing.assert_allclose(arm['signed_error'], arm_error)
    np.testing.assert_allclose(arm['guard_threshold'], .5 * kin.tracking[3])
    assert arm['node_command'] != result[3]
    assert finger['joint']=='gripper_joint1' and finger['unit']=='m_per_finger'
    np.testing.assert_allclose(finger['signed_error'], gripper_error)
    assert not t.active and t.need_release
    t.tick(.04,.02)
    assert t.diagnostic is None


def test_ik_detail_keeps_full_goal_failure_when_partial_goal_succeeds(kin, monkeypatch):
    t=TeleopPolicy(kin);q=measured();feed(t,q,0.);feed(t,q,.02,grip=True)
    original={'reason':'IK_NOT_CONVERGED','position_residual_m':.123}
    calls=[]
    def solve(*args):
        calls.append(args)
        if len(calls)==1:
            kin.last_ik_diagnostic=original.copy()
            return None
        kin.last_ik_diagnostic=None
        return q.copy()
    monkeypatch.setattr(kin,'solve',solve)
    t.tick(.02,.02)
    assert t.status=='SOFT_LIMIT_OR_IK'
    assert t.diagnostic['reason']=='IK_NOT_CONVERGED'
    assert t.diagnostic['position_residual_m']==.123
    assert t.diagnostic['accepted_fraction']==.5
    assert t.diagnostic['response']=='partial_target'
    assert t.active and not t.need_release  # IK warning alone does not disarm.


def test_loop_delay_diagnostic_can_be_serialized_when_period_invalid(kin):
    import json
    t=TeleopPolicy(kin);feed(t,measured(),0.)
    t.tick(.02,float('nan'))
    assert t.diagnostic['reason']=='LOOP_DELAY'
    assert t.diagnostic['period_s'] is None
    json.dumps(t.diagnostic,allow_nan=False)


def _step_position_stream_controller(held, speed, target, dt, lower, upper, velocity, acceleration):
    """Mirror of PositionStreamController::update() braking-distance limiter."""
    delta = target - held
    bound = np.minimum(velocity, np.sqrt(2. * acceleration * np.abs(delta)))
    wanted = np.clip(delta / dt, -bound, bound)
    speed = np.clip(wanted, speed - acceleration * dt, speed + acceleration * dt)
    nxt = held + speed * dt
    crossed = (target - held) * (target - nxt) <= 0
    nxt[crossed] = target[crossed]
    speed[crossed] = 0.
    return np.clip(nxt, lower, upper), speed


def test_kinematics_warmup_leaves_no_stale_diagnostic(kin):
    assert kin.last_ik_diagnostic is None


def test_frax_kinematics_init_does_not_call_subclass_solve(monkeypatch):
    import subprocess
    from frax_kinematics import FraxKinematics

    class DummyProcess:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(subprocess, 'Popen', lambda *args, **kwargs: DummyProcess())
    monkeypatch.setattr(FraxKinematics, 'exchange', lambda self, req, timeout: {'ready': True})

    def fail_solve(self, *args, **kwargs):
        raise AssertionError('FraxKinematics.solve must not be called during Kinematics.__init__')

    monkeypatch.setattr(FraxKinematics, 'solve', fail_solve)
    root = PACKAGE.parent
    motors = yaml.safe_load((root / 'Rebot_Arm_hardware/config/motors.yaml').read_text())
    fk = FraxKinematics(root / 'Rebot_Arm_description/RS_description/urdf/ReBot_Arm_RS.urdf',
                        motors, '/mock/python')
    assert fk.worker_error is None
    assert fk.last_ik_diagnostic is None


def test_command_seeded_ik_ignores_lagging_feedback_and_keeps_boundary_and_guard(kin, monkeypatch):
    t = TeleopPolicy(kin, live=True, acceleration=4., gripper_acceleration=.3)
    q0 = measured()
    feed(t, q0, 0.)
    feed(t, q0, .01, grip=True)
    # Advance command without updating measured (simulating lagging encoder feedback).
    t.command[0] += .05
    expected_seed = t.command.copy()
    seeds = []
    real_solve = kin.solve

    def spy_solve(position, rotation, seed, margin=.02):
        seeds.append(seed.copy())
        return real_solve(position, rotation, seed, margin)

    monkeypatch.setattr(kin, 'solve', spy_solve)
    feed(t, q0, .02, hand=(-.01, 0., 0.), grip=True)
    t.tick(.02, .01)
    assert seeds
    np.testing.assert_allclose(seeds[0], expected_seed)
    assert not np.allclose(seeds[0], q0)
    # Fallback solves must also be seeded from pre-tick self.command, not lagging q0.
    seeds.clear()
    feed(t, q0, .03, hand=(-10., 0., 0.), grip=True)
    expected_fallback_seed = t.command.copy()
    assert not np.allclose(expected_fallback_seed, q0)
    t.tick(.03, .01)
    assert len(seeds) >= 2
    for seed in seeds:
        np.testing.assert_allclose(seed, expected_fallback_seed)
    # Boundary-start non-jump on clutch still holds when starting at a hard limit.
    q_lim = q0.copy(); q_lim[0] = kin.lower[0]
    p_lim, r_lim = kin.fk(q_lim)
    t_lim = TeleopPolicy(kin, live=True, acceleration=4., gripper_acceleration=.3)
    feed(t_lim, q_lim, 0.)
    feed(t_lim, q_lim, .01, grip=True)
    np.testing.assert_allclose(t_lim.command, q_lim)
    np.testing.assert_allclose(kin.solve(p_lim, r_lim, t_lim.command), q_lim)
    # TRACKING_GUARD still disarms when |command - measured| > 0.5 * tracking.
    t.command[0] = q0[0] + .6 * kin.tracking[0]
    feed(t, q0, .04, grip=True)
    t.tick(.04, .01)
    assert t.status == 'TRACKING_GUARD' and t.need_release


def test_decoupled_node_and_controller_latency_bounds(kin):
    dt = .01
    node_accel = np.array([4.] * 6 + [.3])
    ctrl_accel = np.array([15.] * 6 + [.8])
    cfg = yaml.safe_load((PACKAGE / 'config/teleop.yaml').read_text())
    assert cfg['rate_hz'] == 100.
    assert cfg['acceleration_rad_s2'] == 4.
    assert cfg['gripper_acceleration_m_s2'] == .3
    assert cfg['controller_acceleration_rad_s2'] == 15.
    assert cfg['controller_gripper_acceleration_m_s2'] == .8

    # 1. 0.5 rad/s ramp steady-state lag < 0.10 s.
    rate = .5
    q_n, v_n = 0., 0.
    q_c, v_c = 0., 0.
    vel_lim = kin.velocity[0]
    for step in range(1, 201):
        target = rate * step * dt
        q_n_arr, v_n_arr = _step_position_stream_controller(
            np.array([q_n]), np.array([v_n]), np.array([target]), dt,
            np.array([-10.]), np.array([10.]), np.array([vel_lim]), np.array([node_accel[0]]))
        q_n, v_n = float(q_n_arr[0]), float(v_n_arr[0])
        q_c_arr, v_c_arr = _step_position_stream_controller(
            np.array([q_c]), np.array([v_c]), np.array([q_n]), dt,
            np.array([-10.]), np.array([10.]), np.array([vel_lim]), np.array([ctrl_accel[0]]))
        q_c, v_c = float(q_c_arr[0]), float(v_c_arr[0])
        assert abs(v_c) <= vel_lim + 1e-12
    ramp_lag_s = (rate * 200 * dt - q_c) / rate
    assert ramp_lag_s < .10, f'0.5 rad/s ramp lag too high: {ramp_lag_s:.4f} s'

    # 2. 0.30 rad step: t90 < 0.50 s, zero overshoot.
    target = .30
    q_n, v_n, q_c, v_c = 0., 0., 0., 0.
    t90 = None
    for step in range(1, 201):
        q_n_arr, v_n_arr = _step_position_stream_controller(
            np.array([q_n]), np.array([v_n]), np.array([target]), dt,
            np.array([-10.]), np.array([10.]), np.array([vel_lim]), np.array([node_accel[0]]))
        q_n, v_n = float(q_n_arr[0]), float(v_n_arr[0])
        q_c_arr, v_c_arr = _step_position_stream_controller(
            np.array([q_c]), np.array([v_c]), np.array([q_n]), dt,
            np.array([-10.]), np.array([10.]), np.array([vel_lim]), np.array([ctrl_accel[0]]))
        q_c, v_c = float(q_c_arr[0]), float(v_c_arr[0])
        assert q_c <= target + 1e-12, f'Overshoot detected: {q_c}'
        if t90 is None and q_c >= .9 * target:
            t90 = step * dt
    assert t90 is not None and t90 < .50, f'0.30 rad step t90 too high: {t90}'

    # 3. Compliant gripper 0 -> 0.04 m: t90 < 1.0 s, zero overshoot (10 ms encoder lag).
    policy = TeleopPolicy(kin, live=True, acceleration=4., gripper_acceleration=.3, compliant_gripper=True)
    q_meas = np.zeros(7)
    feed(policy, q_meas, 0., trigger=False)
    feed(policy, q_meas, dt, trigger=False)
    q_c = q_meas.copy(); v_c = np.zeros(7)
    prev_c = q_c.copy()
    g_t90 = None
    for step in range(2, 202):
        now = step * dt
        feed(policy, prev_c, now, trigger=True)
        cmd = policy.tick(now, dt)
        prev_c = q_c.copy()
        q_c, v_c = _step_position_stream_controller(
            q_c, v_c, cmd, dt, kin.lower, kin.upper, kin.velocity, ctrl_accel)
        assert q_c[6] <= .04 + 1e-12, f'Gripper overshoot: {q_c[6]}'
        assert abs(v_c[6]) <= kin.velocity[6] + 1e-12
        if g_t90 is None and q_c[6] >= .9 * .04:
            g_t90 = (step - 1) * dt
    assert g_t90 is not None and g_t90 < 1.0, f'Compliant gripper t90 too high: {g_t90}'


def test_launch_tuning_validation_and_defaults():
    import runpy
    launch_mod = runpy.run_path(str(PACKAGE / 'launch/quest_hardware.launch.py'))
    validate = launch_mod['_validate_tuning']
    base = yaml.safe_load((PACKAGE / 'config/teleop.yaml').read_text())
    validate(base)
    for bad_mapping in (None, [], 'bad', 42):
        with pytest.raises(ValueError):
            validate(bad_mapping)
    for bad_rate in (9.9, 100.1):
        with pytest.raises(ValueError):
            validate(dict(base, rate_hz=bad_rate))
    bad_arm = dict(base, controller_acceleration_rad_s2=base['acceleration_rad_s2'] - .1)
    with pytest.raises(ValueError):
        validate(bad_arm)
    bad_grip = dict(base, controller_gripper_acceleration_m_s2=base['gripper_acceleration_m_s2'] - .01)
    with pytest.raises(ValueError):
        validate(bad_grip)
    bad_home_arm = dict(base, home_acceleration_rad_s2=base['controller_acceleration_rad_s2'] + .1)
    with pytest.raises(ValueError):
        validate(bad_home_arm)
    bad_home_grip = dict(base, home_gripper_acceleration_m_s2=base['controller_gripper_acceleration_m_s2'] + .01)
    with pytest.raises(ValueError):
        validate(bad_home_grip)
    for key in ('rate_hz', 'input_timeout_s', 'command_timeout_s', 'soft_margin_rad',
                'acceleration_rad_s2', 'gripper_acceleration_m_s2',
                'controller_acceleration_rad_s2', 'controller_gripper_acceleration_m_s2',
                'home_velocity_rad_s', 'home_acceleration_rad_s2',
                'home_gripper_velocity_m_s', 'home_gripper_acceleration_m_s2'):
        for bad_val in (0, -1., float('nan'), float('inf'), True, '4.0'):
            with pytest.raises(ValueError):
                validate(dict(base, **{key: bad_val}))
        missing = dict(base)
        missing.pop(key)
        with pytest.raises(ValueError):
            validate(missing)
    ld = launch_mod['generate_launch_description']()
    defaults = {}
    for entity in ld.entities:
        if hasattr(entity, 'name') and entity.default_value:
            defaults[entity.name] = entity.default_value[0].text
    assert defaults['ik_backend'] == 'pinocchio'
    assert defaults['mode'] == 'preview'


def test_home_uses_dedicated_velocity_and_acceleration_limits(kin):
    with pytest.raises(ValueError):
        TeleopPolicy(kin, home_velocity=0.)
    with pytest.raises(ValueError):
        TeleopPolicy(kin, home_acceleration=-1.)
    with pytest.raises(ValueError):
        TeleopPolicy(kin, home_gripper_velocity=float('nan'))
    with pytest.raises(ValueError):
        TeleopPolicy(kin, home_gripper_acceleration=float('inf'))
    with pytest.raises(ValueError):
        TeleopPolicy(kin, home_velocity=True)
    for bad in ('bad', None, True):
        with pytest.raises(ValueError):
            TeleopPolicy(kin, home_velocity=bad)
        with pytest.raises(ValueError):
            TeleopPolicy(kin, home_acceleration=bad)
        with pytest.raises(ValueError):
            TeleopPolicy(kin, home_gripper_velocity=bad)
        with pytest.raises(ValueError):
            TeleopPolicy(kin, home_gripper_acceleration=bad)

    dt = .01
    t = TeleopPolicy(kin, live=True, acceleration=4., gripper_acceleration=.3,
                     home_velocity=.7, home_acceleration=1.,
                     home_gripper_velocity=.06, home_gripper_acceleration=.15)
    q = np.array([.8, 1.8, 1.8, 1.4, -1.0, 1.2, .04])
    feed(t, q, 0.)
    t.home_button_state(False, 0.)
    assert t.home_button_state(True, dt) == 'HOME_STARTED'

    prev_cmd = q.copy()
    prev_vel = np.zeros(7)
    max_arm_speed = 0.
    max_arm_accel = 0.
    max_grip_speed = 0.
    max_grip_accel = 0.
    for i in range(1, 500):
        now = (i + 1) * dt
        feed(t, q, now)
        t.home_button_state(False, now)
        cmd = t.tick(now, dt)
        vel = (cmd - prev_cmd) / dt
        acc = (vel - prev_vel) / dt
        max_arm_speed = max(max_arm_speed, float(np.max(np.abs(vel[:6]))))
        max_grip_speed = max(max_grip_speed, float(abs(vel[6])))
        # Exclude the exact crossing-snap tick where a joint lands on 0 and its speed zeroes.
        non_zero_arm = np.abs(cmd[:6]) > 1e-12
        if np.any(non_zero_arm):
            max_arm_accel = max(max_arm_accel, float(np.max(np.abs(acc[:6][non_zero_arm]))))
        if abs(cmd[6]) > 1e-12:
            max_grip_accel = max(max_grip_accel, float(abs(acc[6])))
        prev_cmd = cmd.copy()
        prev_vel = vel.copy()
        q = cmd.copy()
        if t.status == 'HOME_REACHED':
            break
    assert t.status == 'HOME_REACHED'
    assert max_arm_speed <= .7 + 1e-6
    assert max_arm_accel <= 1.0 + 1e-6
    assert max_grip_speed <= .06 + 1e-6
    assert max_grip_accel <= .15 + 1e-6

    # After home finishes, normal TELEOP_XYZ still uses full acceleration=4.0.
    feed(t, q, now + dt, grip=True)
    assert t.active
    t.origin, t.rotation = kin.fk(q)
    t.anchor = np.zeros(3)
    # Move enough in X/Z to require arm acceleration above 1.0 rad/s^2.
    feed(t, q, now + 2 * dt, hand=(-.05, .05, .05), grip=True)
    cmd1 = t.tick(now + 2 * dt, dt)
    assert t.status == 'TELEOP_XYZ'
    arm_accel = float(np.max(np.abs(cmd1[:6] - q[:6])) / (dt * dt))
    assert arm_accel > 1.5, f'Expected TELEOP_XYZ to use full acceleration=4.0, got {arm_accel}'


def test_home_from_far_pose_completes_under_mit_lag_without_tracking_guard(kin):
    dt = .01
    far = np.array([.8, 1.8, 1.8, 1.4, -1.0, 1.2, .04])

    # MIT vel_des=0 damped motor lag: realistic first-order time constants
    # (tau ~ 0.15 s for arm, 0.08 s for gripper). At full teleop speed 3.0 rad/s
    # that lag is ~0.45 rad > 0.30 rad tracking guard; at home speed 0.7 rad/s
    # it stays ~0.105 rad << 0.30 rad.
    tau = np.array([.15] * 6 + [.08])
    alpha = dt / (tau + dt)

    t = TeleopPolicy(kin, live=True, acceleration=4., gripper_acceleration=.3,
                     compliant_gripper=True,
                     home_velocity=.7, home_acceleration=1.,
                     home_gripper_velocity=.06, home_gripper_acceleration=.15)
    q = far.copy()
    feed(t, q, 0.)
    t.home_button_state(False, 0.)
    assert t.home_button_state(True, dt) == 'HOME_STARTED'
    for i in range(1, 1000):
        now = (i + 1) * dt
        feed(t, q, now)
        t.home_button_state(False, now)
        cmd = t.tick(now, dt)
        assert t.status != 'TRACKING_GUARD', f'Unexpected TRACKING_GUARD at step {i}, err={cmd - q}'
        q = q + alpha * (cmd - q)
        if t.status == 'HOME_REACHED':
            break
    assert t.status == 'HOME_REACHED'
    np.testing.assert_allclose(q[:6], 0., atol=.005)
    assert abs(q[6]) < .0005

    # A physically stalled joint during homing must STILL trigger TRACKING_GUARD.
    t_stall = TeleopPolicy(kin, live=True, acceleration=4., gripper_acceleration=.3,
                           compliant_gripper=True,
                           home_velocity=.7, home_acceleration=1.,
                           home_gripper_velocity=.06, home_gripper_acceleration=.15)
    q_stall = far.copy()
    feed(t_stall, q_stall, 0.)
    t_stall.home_button_state(False, 0.)
    assert t_stall.home_button_state(True, dt) == 'HOME_STARTED'
    for i in range(1, 200):
        now = (i + 1) * dt
        feed(t_stall, q_stall, now)
        t_stall.home_button_state(False, now)
        cmd = t_stall.tick(now, dt)
        if t_stall.status == 'TRACKING_GUARD':
            break
        # Freeze joint2 (physically stalled); others track normally.
        nxt = q_stall + alpha * (cmd - q_stall)
        nxt[1] = far[1]
        q_stall = nxt
    assert t_stall.status == 'TRACKING_GUARD'
    assert not t_stall.home_active and not t_stall.home_holding
    assert any(j['joint'] == 'joint2' for j in t_stall.diagnostic['joints'])
