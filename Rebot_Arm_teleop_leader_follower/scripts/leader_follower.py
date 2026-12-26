#!/usr/bin/env python3
"""Stream relative leader motion to the follower after the operator enables it."""

import math
import os
import time

from controller_manager_msgs.srv import ListControllers
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rebot_arm_teleop_quest.msg import TeleopCommand
from sensor_msgs.msg import JointState
from std_srvs.srv import SetBool

from leader_joint_states import ARM_JOINTS, GRIPPER_JOINT


JOINTS = (*ARM_JOINTS, GRIPPER_JOINT)
INPUT_TIMEOUT = 0.20
MAX_TARGET_LEAD = (0.35,) * 6 + (0.02,)
MAX_SAMPLE_STEP = (0.60,) * 6 + (0.04,)


class LeaderFollower(Node):
    def __init__(self):
        super().__init__('leader_follower')
        self.lower = tuple(self.declare_parameter('lower', [0.0] * 7).value)
        self.upper = tuple(self.declare_parameter('upper', [0.0] * 7).value)
        if len(self.lower) != 7 or len(self.upper) != 7 or any(
            not math.isfinite(low) or not math.isfinite(high) or low >= high
            for low, high in zip(self.lower, self.upper)
        ):
            raise ValueError('Follower requires seven finite joint position ranges.')
        self.leader = None
        self.follower = None
        self.target = None
        self.controller_active = False
        self.controller_checked_at = -math.inf
        self.controller_request = None
        self.controller_check = self.create_client(ListControllers, 'controller_manager/list_controllers')
        self.create_subscription(JointState, 'leader_joint_states', self.receive_leader, qos_profile_sensor_data)
        self.create_subscription(JointState, 'joint_states', self.receive_follower, qos_profile_sensor_data)
        self.commands = self.create_publisher(TeleopCommand, 'follower_joint_controller/commands', 1)
        self.create_service(SetBool, 'enable_following', self.set_following)
        self.create_timer(0.25, self.check_controller)
        self.create_timer(0.01, self.update_command)
        self.terminal = None
        if self.declare_parameter('terminal_enter', False).value:
            try:
                # ros2 launch uses pipes for child stdin. Use its controlling
                # terminal without changing terminal modes or blocking callbacks.
                self.terminal = os.open('/dev/tty', os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            except OSError:
                self.get_logger().info('Không có terminal tương tác. Có thể dùng service enable_following.')
            else:
                self.terminal_timer = self.create_timer(0.05, self.check_enter)
                self.get_logger().info('Bám đang tắt. Nhấn Enter trong terminal này để bật hoặc tắt bám.')

    def check_enter(self):
        try:
            if os.tcgetpgrp(self.terminal) != os.getpgrp():
                return
            line = os.read(self.terminal, 4096)
        except BlockingIOError:
            return
        except OSError:
            self.terminal_timer.cancel()
            os.close(self.terminal)
            self.terminal = None
            return
        if line == b'\n':
            request = SetBool.Request(data=self.target is None)
            response = self.set_following(request, SetBool.Response())
            if response.success:
                self.get_logger().info('Đã bật bám.' if request.data else 'Đã tắt bám, follower giữ vị trí.')
            else:
                self.get_logger().warning(f'Chưa bật bám được. {response.message}')

    def destroy_node(self):
        if self.terminal is not None:
            os.close(self.terminal)
            self.terminal = None
        return super().destroy_node()

    def check_controller(self):
        if not self.controller_check.service_is_ready():
            self.controller_active = False
            return
        if self.controller_request is not None and not self.controller_request.done():
            if time.monotonic() - self.controller_requested_at <= 0.5:
                return
            self.controller_check.remove_pending_request(self.controller_request)
        self.controller_requested_at = time.monotonic()
        self.controller_request = self.controller_check.call_async(ListControllers.Request())
        self.controller_request.add_done_callback(self.controller_response)

    def controller_response(self, future):
        if future is not self.controller_request:
            return
        result = future.result()
        self.controller_active = result is not None and any(
            item.name == 'follower_joint_controller' and item.state == 'active' for item in result.controller)
        self.controller_checked_at = time.monotonic()

    def controller_ready(self):
        return self.controller_active and time.monotonic() - self.controller_checked_at <= 0.5

    def sample(self, message):
        if len(message.name) != len(message.position) or len(set(message.name)) != len(message.name):
            return None
        positions = dict(zip(message.name, message.position))
        if any(name not in positions or not math.isfinite(positions[name]) for name in JOINTS):
            return None
        return (tuple(positions[name] for name in JOINTS), Time.from_msg(message.header.stamp), time.monotonic())

    def receive_leader(self, message):
        sample = self.sample(message)
        if self.target is not None:
            if not self.fresh(self.leader) or not self.fresh(sample):
                self.hold('Leader stream interrupted. Re-enable to resume.')
            else:
                raw_steps = tuple(value - previous for value, previous in zip(sample[0], self.leader[0]))
                # The leader reports arm angles wrapped around each calibrated zero.
                # Use the shortest angular step across that cut. Gripper positions are linear.
                motion = tuple(math.remainder(step, math.tau) if name in ARM_JOINTS and math.isfinite(step)
                               else step for name, step in zip(JOINTS, raw_steps))
                jumped = [
                    f'{name} step={step:+.4f}, raw={raw:+.4f}, limit={limit:.4f} '
                    f'{"m per finger" if name == GRIPPER_JOINT else "rad"}'
                    for name, step, raw, limit in zip(JOINTS, motion, raw_steps, MAX_SAMPLE_STEP)
                    if abs(step) > limit
                ]
                if jumped:
                    gap_ms = (sample[1] - self.leader[1]).nanoseconds / 1e6
                    self.hold(f'Leader encoder jumped between samples ({gap_ms:.1f} ms): '
                              f'{"; ".join(jumped)}. Check joint travel and re-enable.')
                else:
                    # Discard travel beyond the follower range so the next inward step counts.
                    self.target = self.clamp(position + delta for position, delta in zip(self.target, motion))
        self.leader = sample

    def receive_follower(self, message):
        sample = self.sample(message)
        if self.target is not None and (not self.fresh(self.follower) or not self.fresh(sample)):
            self.hold('Follower feedback interrupted. Re-enable to resume.')
        self.follower = sample

    def fresh(self, sample):
        if sample is None:
            return False
        _, stamp, received = sample
        age = (self.get_clock().now() - stamp).nanoseconds * 1e-9
        return -0.02 <= age <= INPUT_TIMEOUT and time.monotonic() - received <= INPUT_TIMEOUT

    def clamp(self, values):
        return tuple(max(low, min(high, value)) for low, high, value in zip(self.lower, self.upper, values))

    def send(self, values, hold):
        command = TeleopCommand()
        command.header.stamp = self.get_clock().now().to_msg()
        command.joint_names = list(JOINTS)
        command.positions = list(self.clamp(values))
        command.hold_arm = hold
        command.hold_gripper = hold
        self.commands.publish(command)

    def hold(self, reason):
        if self.target is not None:
            self.get_logger().warning(reason)
            if self.fresh(self.follower):
                self.send(self.follower[0], hold=True)
        self.target = None

    def set_following(self, request, response):
        if not request.data:
            self.hold('Following disabled by operator.')
            response.success = True
            response.message = 'Following disabled. Follower holds its measured position.'
            return response
        if not self.fresh(self.leader) or not self.fresh(self.follower):
            response.message = 'Waiting for fresh leader and follower encoder data.'
            return response
        if not self.controller_ready() or self.commands.get_subscription_count() == 0:
            response.message = 'Waiting for the follower position controller.'
            return response
        if self.target is None:
            # The latest leader sample is the first reference. Start at the measured follower pose.
            self.target = self.clamp(self.follower[0])
        response.success = True
        response.message = 'Relative following enabled.'
        return response

    def update_command(self):
        if self.target is None:
            return
        if not self.controller_ready():
            self.hold('The follower position controller is inactive. Re-enable after checking the controller.')
            return
        if not self.fresh(self.leader) or not self.fresh(self.follower):
            self.hold('Encoder data timed out. Follower holds position; re-enable to resume.')
            return
        positions = [now + max(-limit, min(limit, target - now))
                     for target, now, limit in zip(self.target, self.follower[0], MAX_TARGET_LEAD)]
        self.send(positions, hold=False)


def main():
    rclpy.init()
    try:
        node = LeaderFollower()
        try:
            rclpy.spin(node)
        finally:
            node.destroy_node()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
