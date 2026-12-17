"""Run with ROS sourced and Python MuJoCo installed: pytest -q <this file>."""
import sys
from pathlib import Path

import mujoco
import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / 'scripts'))
from quest_sim_control import ArmSimulation
from quest_target import RelativeTarget


def test_grip_mapping_and_timeout():
    target = RelativeTarget(.5)
    origin = np.array([.3, 0, .4])
    quat = np.array([1., 0, 0, 0])
    target.pose([0, 0, 0], 0.)
    target.grip(True, 0., origin, quat)
    target.pose([-.1, .1, .1], .1)
    np.testing.assert_allclose(target.update(.1), [.4, -.1, .5])
    target.grip(False, .2, origin, quat)
    target.pose([1, 1, 1], .3)
    np.testing.assert_allclose(target.update(.3), [.4, -.1, .5])
    target.grip(True, .3, origin, quat)
    np.testing.assert_allclose(target.update(.3), origin)
    target.update(1.)
    assert not target.armed
    target.pose([2, 2, 2], 1.1)
    target.grip(True, 1.1, origin, quat)
    assert not target.armed  # Reconnection requires release and a fresh press.


def test_xyz_tracking_orientation_and_unreachable():
    model = mujoco.MjModel.from_xml_path(str(PACKAGE.parent / 'Rebot_Arm_description/RS_description/mjcf/rs_grasp_scene.xml'))
    data = mujoco.MjData(model)
    sim = ArmSimulation(model, data, model.site('tcp').id)
    quat = np.empty(4)
    rotation = data.site_xmat[sim.tcp].copy()
    mujoco.mju_mat2Quat(quat, rotation)
    origin = data.site_xpos[sim.tcp].copy()
    for axis in range(3):
        goal = origin.copy()
        goal[axis] += .03
        assert sim.solve(goal, quat)
        for _ in range(200):
            sim.step()
        assert np.linalg.norm(data.site_xpos[sim.tcp] - goal) < .003
        assert np.linalg.norm(data.site_xmat[sim.tcp] - rotation) < .01
        assert np.isfinite(data.qpos).all()
    last = sim.goal.copy()
    assert not sim.solve(np.array([10., 10, 10]), quat)
    np.testing.assert_array_equal(sim.goal, last)
    sim.hold()
    held = data.site_xpos[sim.tcp].copy()
    for _ in range(100):
        sim.step()
    assert np.linalg.norm(data.site_xpos[sim.tcp] - held) < .003


def test_relative_rotations_and_reanchor():
    from quest_target import multiply_quat
    origin = np.array([np.cos(.2), 0., np.sin(.2), 0.])
    anchor = np.array([np.cos(.3), 0., 0., np.sin(.3)])
    for axis, name in enumerate(['roll', 'pitch', 'yaw']):
        delta = np.zeros(4)
        delta[0] = np.cos(.05)
        delta[axis + 1] = np.sin(.05)
        for mode in [name, 'rpy']:
            t = RelativeTarget(.5, mode)
            t.pose([0, 0, 0], 0, anchor)
            t.grip(True, 0, np.zeros(3), origin)
            np.testing.assert_allclose(t.orientation, origin)
            t.pose([0, 0, 0], .1, -multiply_quat(delta, anchor))
            t.update(.1)
            expected = multiply_quat(delta * [1, -1, -1, 1], origin)
            assert abs(np.dot(t.orientation, expected)) > 1 - 1e-10
            t.grip(False, .2, np.zeros(3), origin)
            held = t.orientation.copy()
            t.pose([0, 0, 0], .3, anchor)
            t.update(.3)
            np.testing.assert_array_equal(t.orientation, held)
            t.grip(True, .3, np.zeros(3), origin)
            t.update(.3)
            assert abs(np.dot(t.orientation, origin)) > 1 - 1e-10


def test_simulated_rpy_tracking():
    from quest_target import multiply_quat
    model = mujoco.MjModel.from_xml_path(str(PACKAGE.parent / 'Rebot_Arm_description/RS_description/mjcf/rs_grasp_scene.xml'))
    data = mujoco.MjData(model)
    sim = ArmSimulation(model, data, model.site('tcp').id)
    p = data.site_xpos[sim.tcp].copy()
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, data.site_xmat[sim.tcp])
    for axis in range(3):
        delta = np.zeros(4)
        delta[0] = np.cos(.05)
        delta[axis + 1] = np.sin(.05)
        goal = multiply_quat(delta, q)
        assert sim.solve(p, goal)
        for _ in range(200):
            sim.step()
        actual = np.empty(4)
        mujoco.mju_mat2Quat(actual, data.site_xmat[sim.tcp])
        assert 2 * np.arccos(np.clip(abs(np.dot(actual, goal)), 0, 1)) < .01
        assert np.linalg.norm(data.site_xpos[sim.tcp] - p) < .003


def test_gripper_button_motion_and_arm_hold():
    model = mujoco.MjModel.from_xml_path(str(PACKAGE.parent / 'Rebot_Arm_description/RS_description/mjcf/rs_grasp_scene.xml'))
    data = mujoco.MjData(model)
    sim = ArmSimulation(model, data, model.site('tcp').id)
    sim.gripper(False)
    for _ in range(250):
        sim.step()
    opened = data.qpos[sim.qadr[6]]
    assert abs(opened - .04) < .002
    sim.gripper(True)
    sim.hold()  # Releasing teleop grip must not cancel the gripper command.
    for _ in range(250):
        sim.step()
    assert abs(data.qpos[sim.qadr[6]]) < .002
    sim.gripper(False)
    for _ in range(30):
        sim.step()
    sim.hold_gripper()
    stopped = data.qpos[sim.qadr[6]]
    for _ in range(100):
        sim.step()
    assert abs(data.qpos[sim.qadr[6]] - stopped) < .002


def test_trigger_default_press_release_and_timeout():
    from quest_target import GripperTrigger
    trigger = GripperTrigger(.5)
    assert trigger.command(0) == 'close'
    trigger.receive(True, 1.)
    assert trigger.command(1.1) == 'open'
    trigger.receive(False, 1.2)
    assert trigger.command(1.3) == 'close'
    trigger.receive(True, 2.)
    assert trigger.command(2.6) == 'hold'
    trigger.receive(False, 3.)
    assert trigger.command(3.1) == 'close'


def test_soft_limit_rejects_boundary_and_allows_return_without_windup():
    model = mujoco.MjModel.from_xml_path(str(PACKAGE.parent / 'Rebot_Arm_description/RS_description/mjcf/rs_grasp_scene.xml'))
    data = mujoco.MjData(model)
    sim = ArmSimulation(model, data, model.site('tcp').id)
    initial = sim.goal.copy()
    # A pose generated outside the soft upper limit must not be accepted there.
    sim.goal[0] = sim.limits[0, 1] - .001
    outside_p, outside_q = sim.goal_pose()
    sim.goal[:] = initial
    sim.teleop_solve(outside_p, outside_q)
    assert np.all(sim.goal[:6] >= sim.soft_limits[:, 0] - 1e-8)
    assert np.all(sim.goal[:6] <= sim.soft_limits[:, 1] + 1e-8)
    assert sim.solve(*ArmSimulation(model, mujoco.MjData(model), sim.tcp).goal_pose())
    # A large unreachable hand displacement is discarded at the accepted pose.
    p, q = sim.goal_pose()
    mapping = RelativeTarget(.5)
    mapping.pose(np.zeros(3), 0.)
    mapping.grip(True, 0., p, q)
    mapping.pose([1., 0, 0], .1)
    mapping.update(.1)
    mapping.limit_to(p, q)
    mapping.pose([.99, 0, 0], .2)
    np.testing.assert_allclose(mapping.update(.2), p + [.01, 0, 0])
