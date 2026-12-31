#!/usr/bin/env python3
"""Quest XYZ/6D teleop using real encoder feedback; command publication off by default."""
import time
import signal
import json
import site
import sys
from pathlib import Path

# ROS Humble's Pinocchio is compiled against system NumPy 1.x; ignore ~/.local user site (e.g. NumPy 2.x).
_user_site = site.getusersitepackages()
sys.path = [p for p in sys.path if p != _user_site]

import numpy as np
import pinocchio as pin
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rcl_interfaces.msg import ParameterDescriptor
from sensor_msgs.msg import JointState
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Bool, String
from ament_index_python.packages import get_package_share_directory
import yaml

from rebot_arm_teleop_quest.msg import TeleopCommand
from teleop_core import Kinematics, TeleopPolicy, NAMES
from frax_kinematics import FraxKinematics


class QuestHardware(Node):
    def __init__(self):
        super().__init__('quest_hardware_teleop')
        descriptor = ParameterDescriptor(read_only=True)
        def param(name, value):
            return self.declare_parameter(name, value, descriptor).value
        hardware = Path(get_package_share_directory('rebot_arm_rs_hardware'))
        description = Path(get_package_share_directory('rebot_arm_rs_description'))
        motors = yaml.safe_load(Path(param('motors_file', str(hardware / 'config/motors.yaml'))).read_text())
        urdf = description / 'urdf/ReBot_Arm_RS.urdf'
        self.live = param('publish_commands', False)
        self.rate = param('rate_hz', 100.)
        if not 10 <= self.rate <= 100:
            raise ValueError('rate_hz must be in [10,100]')
        rotation_mode = param('rotation_mode', 'fixed')
        ik_backend = param('ik_backend', 'pinocchio')
        frax_python = param('frax_python', str(Path.home() / '.local/share/b601_rs/frax-ik/bin/python'))
        if ik_backend == 'frax':
            self.get_logger().info('Compiling the FRAX IK solver in its Python environment.')
            self.kin = FraxKinematics(urdf, motors, frax_python)
        elif ik_backend == 'pinocchio':
            self.kin = Kinematics(urdf, motors)
        else:
            raise ValueError(f'Unknown Quest IK backend: {ik_backend}')
        self.policy = TeleopPolicy(self.kin, timeout=param('input_timeout_s', .3),
            feedback_timeout=motors['feedback_timeout_s'], live=self.live,
            acceleration=param('acceleration_rad_s2', 4.),
            gripper_acceleration=param('gripper_acceleration_m_s2', .3),
            margin=param('soft_margin_rad', .02), rotation_mode=rotation_mode,
            compliant_gripper=self.live and motors.get('control_mode') == 'mit',
            home_velocity=param('home_velocity_rad_s', .7),
            home_acceleration=param('home_acceleration_rad_s2', 1.),
            home_gripper_velocity=param('home_gripper_velocity_m_s', .06),
            home_gripper_acceleration=param('home_gripper_acceleration_m_s2', .15))
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(JointState, '/joint_states', self.feedback, qos)
        self.create_subscription(Odometry, '/right_controller_odom', self.pose, qos)
        self.create_subscription(Bool, '/right_grip_button_state', self.grip, qos)
        self.create_subscription(Bool, '/right_trigger_button_state', self.trigger, qos)
        self.create_subscription(Bool, '/right_a_button_state', self.home_button, qos)
        self.preview = self.create_publisher(JointState, '/quest/target_joint_states', 1)
        self.target = self.create_publisher(PoseStamped, '/quest/target_pose', 1)
        self.status_pub = self.create_publisher(String, '/quest/teleop_status', 1)
        self.diagnostic_pub = self.create_publisher(String, '/quest/teleop_diagnostics', 10)
        self.command_pub = (self.create_publisher(TeleopCommand, '/quest_joint_controller/commands', 1)
                            if self.live else None)
        self.last = time.monotonic()
        self.last_status = None
        self.last_input_warning = -float('inf')
        self.last_diagnostic_warning = -float('inf')
        self.previous_diagnostic_reason = None
        self.create_timer(1 / self.rate, self.update)
        self.get_logger().info(f'Quest IK backend: {ik_backend}')
        self.get_logger().info('CONTROL publication enabled. Rotation: ' + rotation_mode if self.live else
                               'PREVIEW ONLY: no motor command publisher. Release grip once, then hold to teleop. Rotation: ' + rotation_mode)

    def _invalidate(self, stream):
        was_home_active = self.policy.home_active
        self.policy.invalidate(stream)
        if was_home_active and not self.policy.home_active and self.policy.status != 'HOME_REACHED':
            self.get_logger().warning(f'Home interrupted before reaching zero: {self.policy.status}')

    def feedback(self, msg):
        # Reject stale ROS feedback as well as missing/duplicate/non-finite joints.
        age = (self.get_clock().now().nanoseconds -
               (msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec)) * 1e-9
        values = dict(zip(msg.name, msg.position))
        if len(msg.name) != len(msg.position) or len(values) != len(msg.name) or not all(n in values for n in NAMES) or not -.05 <= age <= self.policy.feedback_timeout:
            self._invalidate('feedback'); return
        if not self.policy.feedback([values[n] for n in NAMES], time.monotonic()):
            self._invalidate('feedback')

    def pose(self, msg):
        if msg.header.frame_id != 'quest':
            self._invalidate('pose'); return
        # Unity source stamps may use a different clock. Use monotonic receipt
        # time for this stream, never subtract the Quest timestamp from ROS time.
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not self.policy.pose([p.x, p.y, p.z], time.monotonic(), [q.x, q.y, q.z, q.w]):
            self._invalidate('pose')

    def grip(self, msg):
        homing = self.policy.home_active
        self.policy.grip(msg.data, time.monotonic())
        if homing and not self.policy.home_active:
            self.get_logger().info('Home cancelled by grip; release and press grip again to teleop.')

    def trigger(self, msg):
        self.policy.trigger_state(msg.data, time.monotonic())

    def home_button(self, msg):
        event = self.policy.home_button_state(msg.data, time.monotonic())
        if event:
            self.get_logger().info(event)

    def update(self):
        now = time.monotonic()
        was_home_active = self.policy.home_active
        q = self.policy.tick(now, now - self.last)
        self.last = now
        if was_home_active and not self.policy.home_active and self.policy.status != 'HOME_REACHED':
            self.get_logger().warning(f'Home interrupted before reaching zero: {self.policy.status}')
        detail = self.policy.diagnostic
        reason = detail['reason'] if detail else None
        # Tracking/loop stops are always logged, even after a recent IK warning.
        # Repeated IK warnings are capped at 1 Hz, including alternating reasons.
        if detail and (reason in ('TRACKING_GUARD', 'LOOP_DELAY') or
                       now - self.last_diagnostic_warning >= 1.):
            payload = json.dumps({'state': self.policy.status, **detail}, allow_nan=False)
            self.get_logger().warning('Teleop diagnostic: ' + payload)
            self.diagnostic_pub.publish(String(data=payload))
            self.last_diagnostic_warning = now
        elif detail is None and self.previous_diagnostic_reason is not None:
            self.diagnostic_pub.publish(String(data=json.dumps({'state': self.policy.status, 'reason': 'NONE'})))
        self.previous_diagnostic_reason = reason
        if self.policy.status != self.last_status:
            self.get_logger().info('Teleop state: ' + self.policy.status)
            self.last_status = self.policy.status
        self.status_pub.publish(String(data=self.policy.status))
        if (self.policy.status == 'WAIT_FEEDBACK' or
                self.policy.status.startswith(('INVALID_', 'STALE_'))) and now - self.last_input_warning >= 5:
            ages = self.policy.input_ages(now)
            missing = []
            for key, age in ages.items():
                limit = self.policy.feedback_timeout if key == 'feedback' else self.policy.timeout
                if age is None:
                    missing.append(key + '=not_received')
                elif age > limit:
                    missing.append(f'{key}=age {age:.3f}s > {limit:.3f}s')
            self.get_logger().warning('Waiting for valid input: ' + (', '.join(missing) or self.policy.status))
            self.last_input_warning = now
        if q is None:
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = NAMES + ['gripper_joint2']
        msg.position = list(map(float, q)) + [float(q[6])]
        self.preview.publish(msg)
        position, rotation = self.kin.fk(q)
        pose = PoseStamped()
        pose.header = msg.header; pose.header.frame_id = 'base_link'
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, position)
        quat = pin.Quaternion(rotation).coeffs()  # x,y,z,w
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = map(float, quat)
        self.target.publish(pose)
        # Stop publication on stale encoder; controller-local watchdog holds.
        if self.command_pub and now - self.policy.at['feedback'] <= self.policy.feedback_timeout:
            command = TeleopCommand()
            command.header = msg.header
            command.joint_names = NAMES
            command.positions = list(map(float, q))
            command.hold_arm = not (self.policy.active or self.policy.home_active or self.policy.home_holding)
            command.hold_gripper = self.policy.frozen or self.policy.need_release or self.policy.home_gripper_hold
            self.command_pub.publish(command)


def main():
    rclpy.init()
    node = None
    try:
        node = QuestHardware()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # No torque disable on shutdown. The controller has its own timeout.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if node is not None:
            if isinstance(node.kin, FraxKinematics):
                node.kin.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
