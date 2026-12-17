#!/usr/bin/env python3
"""Grip-relative Quest position/orientation preview and MuJoCo teleoperation."""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from rosidl_runtime_py.utilities import get_message
from rclpy.node import Node


def multiply_quat(a, b):
    result = np.empty(4)
    mujoco.mju_mulQuat(result, a, b)
    return result / np.linalg.norm(result)


class GripperTrigger:
    def __init__(self, timeout):
        self.timeout = timeout
        self.pressed = False
        self.received = None

    def receive(self, pressed, now):
        self.pressed = bool(pressed)
        self.received = now

    def command(self, now):
        if self.received is not None and now - self.received > self.timeout:
            return 'hold'
        return 'open' if self.pressed else 'close'


class RelativeTarget:
    def __init__(self, timeout, rotation='fixed'):
        self.timeout = timeout
        self.rotation = rotation
        self.hand_quat = np.array([1., 0, 0, 0])
        self.hand = None
        self.pose_at = self.grip_at = -float('inf')
        self.pressed = False
        self.armed = False
        self.anchor = None
        self.target = None
        self.orientation = None

    def pose(self, position, now, quaternion=None):
        position = np.asarray(position, dtype=float)
        quat = self.hand_quat if quaternion is None else np.asarray(quaternion, dtype=float)
        if not np.isfinite(position).all() or not np.isfinite(quat).all() or np.linalg.norm(quat) < 1e-8:
            self.armed = False
            self.pose_at = -float('inf')
            return
        self.hand = position
        self.hand_quat = quat / np.linalg.norm(quat)
        self.pose_at = now

    def grip(self, pressed, now, tcp, orientation):
        rising = pressed and not self.pressed
        self.pressed = pressed
        self.grip_at = now
        if not pressed:
            self.armed = False
        elif rising and now - self.pose_at <= self.timeout:
            self.anchor = self.hand.copy()
            self.origin = tcp.copy()
            self.orientation = orientation.copy()
            self.origin_quat = orientation.copy()
            self.anchor_quat = self.hand_quat.copy()
            self.target = tcp.copy()
            self.armed = True

    def update(self, now):
        if now - self.pose_at > self.timeout or now - self.grip_at > self.timeout:
            self.armed = False
        if self.armed:
            self.target = self.origin + (self.hand - self.anchor) * [-1, -1, 1]
            if self.rotation != 'fixed':
                inverse = self.anchor_quat * [1, -1, -1, -1]
                delta = multiply_quat(self.hand_quat, inverse)
                # Conjugation by Rz(pi): same proper rotation as XYZ mapping.
                delta *= [1, -1, -1, 1]
                if self.rotation != 'rpy':
                    vector = np.empty(3)
                    mujoco.mju_quat2Vel(vector, delta, 1.)
                    index = {'roll': 0, 'pitch': 1, 'yaw': 2}[self.rotation]
                    angle = vector[index]
                    delta = np.zeros(4)
                    delta[0] = np.cos(angle / 2)
                    delta[index + 1] = np.sin(angle / 2)
                self.orientation = multiply_quat(delta, self.origin_quat)
        return self.target

    def limit_to(self, position, orientation):
        """Discard blocked travel and keep only the accepted target pose."""
        self.anchor = self.hand.copy()
        self.origin = position.copy()
        self.target = position.copy()
        self.anchor_quat = self.hand_quat.copy()
        self.origin_quat = orientation.copy()
        self.orientation = orientation.copy()


class QuestTarget(Node):
    def __init__(self, scene, timeout, simulate=False, axis='xyz', rotation='rpy'):
        super().__init__('quest_mujoco_target')
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'tcp')
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'ik_target')
        if self.tcp < 0 or body < 0 or self.model.body_mocapid[body] < 0:
            raise ValueError('Scene must contain site tcp and mocap body ik_target')
        self.mocap = self.model.body_mocapid[body]
        self.simulation = None
        if simulate:
            from quest_sim_control import ArmSimulation
            self.simulation = ArmSimulation(self.model, self.data, self.tcp)
        self.axis_mask = np.array([a in axis for a in 'xyz'])
        self.was_armed = False
        self.last_ik_warning = -float('inf')
        self.gripper_trigger = GripperTrigger(timeout)
        self.gripper_command = None
        self.mapping = RelativeTarget(timeout, rotation)
        self.mapping.target = self.data.site_xpos[self.tcp].copy()
        self.mapping.orientation = self.tcp_quat()
        self.declare_parameter('grip_message_type', 'std_msgs/msg/Bool')
        grip_type = get_message(self.get_parameter('grip_message_type').value)
        self.create_subscription(Odometry, '/right_controller_odom', self.on_pose, 1)
        self.create_subscription(grip_type, '/right_grip_button_state', self.on_grip, 1)
        self.create_subscription(Bool, '/right_trigger_button_state', self.on_gripper, 1)
        self.publisher = self.create_publisher(PoseStamped, '/quest/target_pose', 1)
        self.get_logger().info('MuJoCo teleop: hold right grip. Axes: ' + axis if simulate
                               else 'Target preview only; physics paused. Hold grip to move target.')

    def tcp_quat(self):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.tcp])
        return quat

    def on_pose(self, msg):
        if msg.header.frame_id != 'quest':
            self.mapping.armed = False
            return
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.mapping.pose([p.x, p.y, p.z], time.monotonic(), [q.w, q.x, q.y, q.z])

    def on_grip(self, msg):
        self.mapping.grip(bool(msg.data), time.monotonic(),
                          self.data.site_xpos[self.tcp], self.tcp_quat())

    def on_gripper(self, msg):
        self.gripper_trigger.receive(msg.data, time.monotonic())

    def update(self):
        p = self.mapping.update(time.monotonic())
        if self.mapping.anchor is not None and self.mapping.armed:
            p = self.mapping.origin + (p - self.mapping.origin) * self.axis_mask
            self.mapping.target = p.copy()
        q = self.mapping.orientation
        self.data.mocap_pos[self.mocap] = p
        self.data.mocap_quat[self.mocap] = q
        mujoco.mj_forward(self.model, self.data)
        if self.simulation:
            command = self.gripper_trigger.command(time.monotonic())
            if command != self.gripper_command:
                if command == 'hold':
                    self.simulation.hold_gripper()
                else:
                    self.simulation.gripper(command == 'close')
                self.gripper_command = command
            if self.mapping.armed:
                if not self.simulation.teleop_solve(p, q):
                    # Discard rejected hand travel so reversing moves inward
                    # immediately, without unwinding an accumulated remote goal.
                    p, q = self.simulation.goal_pose()
                    self.mapping.limit_to(p, q)
                    self.data.mocap_pos[self.mocap] = p
                    self.data.mocap_quat[self.mocap] = q
                    if time.monotonic() - self.last_ik_warning > 2:
                        self.get_logger().warning('Teleop soft limit / unreachable pose: outward motion blocked, reverse to return.')
                        self.last_ik_warning = time.monotonic()
            elif self.was_armed:
                self.simulation.hold()
            self.was_armed = self.mapping.armed
            self.simulation.step()
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, p)
        msg.pose.orientation.w, msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z = map(float, q)
        self.publisher.publish(msg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path)
    parser.add_argument('--timeout', type=float, default=0.5)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--simulate', action='store_true', help='Enable IK and torque-controlled MuJoCo physics')
    parser.add_argument('--axis', choices=['x', 'y', 'z', 'xyz', 'none'], default='xyz')
    parser.add_argument('--rotation', choices=['fixed', 'roll', 'pitch', 'yaw', 'rpy'], default='rpy',
                        help='Relative rotation in base axes; fixed restores XYZ-only control')
    args, ros_args = parser.parse_known_args()
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    rclpy.init(args=ros_args)
    scene = args.scene or Path(get_package_share_directory('rebot_arm_rs_description')) / 'mjcf/rs_grasp_scene.xml'
    node = QuestTarget(scene, args.timeout, args.simulate, args.axis, args.rotation)
    try:
        if args.headless:
            while rclpy.ok():
                started = time.monotonic()
                rclpy.spin_once(node, timeout_sec=0.)
                node.update()
                time.sleep(max(0., .01 - (time.monotonic() - started)))
        else:
            import mujoco.viewer
            with mujoco.viewer.launch_passive(node.model, node.data) as viewer:
                while rclpy.ok() and viewer.is_running():
                    started = time.monotonic()
                    rclpy.spin_once(node, timeout_sec=0.)
                    with viewer.lock():
                        node.update()
                    viewer.sync()
                    time.sleep(max(0., .01 - (time.monotonic() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
