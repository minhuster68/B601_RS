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
