#!/usr/bin/env python3
"""Stream relative leader motion to the follower after the operator enables it."""

import math
import numbers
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
from std_srvs.srv import SetBool, Trigger

from leader_joint_states import ARM_JOINTS, GRIPPER_JOINT


JOINTS = (*ARM_JOINTS, GRIPPER_JOINT)
INPUT_TIMEOUT = 0.20
MAX_TARGET_LEAD = (0.35,) * 6 + (0.02,)
MAX_SAMPLE_STEP = (0.60,) * 6 + (0.04,)


def parse_terminal_lines(buffer: bytes, chunk: bytes) -> tuple[list[str], bytes]:
    data = buffer + chunk
    lines = data.split(b'\n')
    remainder = lines.pop()
    commands = []
    for raw in lines:
        text = raw.decode('utf-8', errors='replace').strip().lower()
        if not text:
            commands.append('toggle_or_cancel')
        elif text in ('h', 'home'):
            commands.append('home')
        else:
            commands.append(f'unknown:{text}')
    return commands, remainder


def step_home_ramp(
    command,
    speed,
    measured,
    dt,
    lower,
    upper,
    max_velocity,
    max_acceleration,
    tracking_limits,
    compliant_gripper: bool = True,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None, str | None]:
    violated = []
    for name, cmd, meas, limit in zip(JOINTS, command, measured, tracking_limits):
        err = cmd - meas
        guard = 0.5 * limit
        if abs(err) > guard:
            unit = 'm per finger' if name == GRIPPER_JOINT else 'rad'
            violated.append(f'{name} err={err:+.4f} {unit} (guard=±{guard:.4f})')
    if violated:
        return None, None, '; '.join(violated)

    desired = [0.0] * 7
    if compliant_gripper:
        lead = 0.25 * tracking_limits[6]
        desired[6] = max(measured[6] - lead, min(measured[6] + lead, 0.0))

    next_command = []
    next_speed = []
    for i in range(7):
        delta = desired[i] - command[i]
        limit_speed = min(max_velocity[i], math.sqrt(2.0 * max_acceleration[i] * abs(delta)))
        wanted = math.copysign(min(abs(delta) / dt, limit_speed), delta) if delta != 0.0 else 0.0
        step_speed = max(speed[i] - max_acceleration[i] * dt, min(speed[i] + max_acceleration[i] * dt, wanted))
        nxt = command[i] + step_speed * dt
        if (desired[i] - command[i]) * (desired[i] - nxt) <= 0.0:
            nxt = desired[i]
            step_speed = 0.0
        nxt = max(lower[i], min(upper[i], nxt))
        next_command.append(nxt)
        next_speed.append(step_speed)
    return tuple(next_command), tuple(next_speed), None


class LeaderFollower(Node):
    def __init__(self):
        super().__init__('leader_follower')
        def _is_finite_real(value):
            return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)

        self.lower = tuple(self.declare_parameter('lower', [0.0] * 7).value)
        self.upper = tuple(self.declare_parameter('upper', [0.0] * 7).value)
        if len(self.lower) != 7 or len(self.upper) != 7 or any(
            not _is_finite_real(low) or not _is_finite_real(high) or low >= high
            for low, high in zip(self.lower, self.upper)
        ):
            raise ValueError('Follower requires seven finite joint position ranges.')

        def _positive_array(name, default):
            values = tuple(self.declare_parameter(name, default).value)
            if len(values) != 7 or any(not _is_finite_real(v) or v <= 0.0 for v in values):
                raise ValueError(f'{name} must contain seven finite positive values.')
            return tuple(float(v) for v in values)

        def _positive_scalar(name, default):
            val = self.declare_parameter(name, default).value
            if not _is_finite_real(val) or val <= 0.0:
                raise ValueError(f'{name} must be finite and positive.')
            return float(val)

        self.max_velocity = _positive_array('max_velocity', [3.0] * 6 + [0.15])
        self.tracking_error = _positive_array('tracking_error', [0.6] * 6 + [0.02])
        self.compliant_gripper = bool(self.declare_parameter('compliant_gripper', True).value)
        home_arm_velocity = _positive_scalar('home_arm_velocity', 0.7)
        home_arm_acceleration = _positive_scalar('home_arm_acceleration', 1.0)
        home_gripper_velocity = _positive_scalar('home_gripper_velocity', 0.06)
        home_gripper_acceleration = _positive_scalar('home_gripper_acceleration', 0.15)
        self.home_settle_time_s = _positive_scalar('home_settle_time_s', 0.5)
        self.home_velocity = tuple(
            min(v, hv) for v, hv in zip(self.max_velocity, (home_arm_velocity,) * 6 + (home_gripper_velocity,))
        )
        self.home_acceleration = (home_arm_acceleration,) * 6 + (home_gripper_acceleration,)

        self.leader = None
        self.follower = None
        self.target = None
        self.home_active = False
        self.home_command = None
        self.home_speed = (0.0,) * 7
        self.home_last_tick = None
        self.home_zero_since = None
        self._tty_buf = b''
        self.controller_active = False
        self.controller_checked_at = -math.inf
        self.controller_request = None
        self.controller_check = self.create_client(ListControllers, 'controller_manager/list_controllers')
        self.create_subscription(JointState, 'leader_joint_states', self.receive_leader, qos_profile_sensor_data)
        self.create_subscription(JointState, 'joint_states', self.receive_follower, qos_profile_sensor_data)
        self.commands = self.create_publisher(TeleopCommand, 'follower_joint_controller/commands', 1)
        self.create_service(SetBool, 'enable_following', self.set_following)
        self.create_service(Trigger, 'go_home', self.handle_go_home)
        self.create_timer(0.25, self.check_controller)
        self.create_timer(0.01, self.update_command)
        self.terminal = None
        if self.declare_parameter('terminal_enter', False).value:
            try:
                # ros2 launch uses pipes for child stdin. Use its controlling
                # terminal without changing terminal modes or blocking callbacks.
                self.terminal = os.open('/dev/tty', os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            except OSError:
                self.get_logger().info('Không có terminal tương tác. Có thể dùng service enable_following / go_home.')
            else:
                self.terminal_timer = self.create_timer(0.05, self.check_enter)
                self.get_logger().info('Bám đang tắt. Nhấn Enter để bật/tắt bám (hoặc hủy home), gõ h / home rồi Enter để về URDF zero.')

    def check_enter(self):
        try:
            if os.tcgetpgrp(self.terminal) != os.getpgrp():
                return
            chunk = os.read(self.terminal, 4096)
        except BlockingIOError:
            return
        except OSError:
            self.terminal_timer.cancel()
            os.close(self.terminal)
            self.terminal = None
            return
        commands, self._tty_buf = parse_terminal_lines(self._tty_buf, chunk)
        for cmd in commands:
            if cmd == 'toggle_or_cancel':
                if self.home_active:
                    self.cancel_home('Homing cancelled by operator.')
                else:
                    request = SetBool.Request(data=self.target is None)
                    response = self.set_following(request, SetBool.Response())
                    if response.success:
                        self.get_logger().info('Đã bật bám.' if request.data else 'Đã tắt bám, follower giữ vị trí.')
                    else:
                        self.get_logger().warning(f'Chưa bật bám được. {response.message}')
            elif cmd == 'home':
                response = self.handle_go_home(Trigger.Request(), Trigger.Response())
                if response.success:
                    self.get_logger().info(response.message)
                else:
                    self.get_logger().warning(f'Chưa về home được. {response.message}')
            else:
                self.get_logger().info('Lệnh terminal: Enter (bật/tắt bám hoặc hủy home), h / home (về URDF zero).')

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
        if self.home_active and (not self.fresh(self.follower) or not self.fresh(sample)):
            self.cancel_home('Follower feedback interrupted during homing.')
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

    def cancel_home(self, reason):
        if self.home_active:
            self.get_logger().warning(reason)
            self.home_active = False
            self.home_command = None
            self.home_speed = (0.0,) * 7
            self.home_last_tick = None
            self.home_zero_since = None
            if self.fresh(self.follower):
                self.send(self.follower[0], hold=True)

    def handle_go_home(self, request, response):
        del request
        if self.home_active:
            self.cancel_home('Homing cancelled by operator.')
            response.success = True
            response.message = 'Homing cancelled. Follower holds its measured position.'
            return response
        if any(low > 0.0 or high < 0.0 for low, high in zip(self.lower, self.upper)):
            response.success = False
            response.message = 'Cannot go home: URDF zero (0.0) is outside configured joint limits.'
            return response
        if not self.fresh(self.follower):
            response.success = False
            response.message = 'Waiting for fresh follower encoder data.'
            return response
        if not self.controller_ready() or self.commands.get_subscription_count() == 0:
            response.success = False
            response.message = 'Waiting for the follower position controller.'
            return response
        if self.target is not None:
            self.get_logger().info('Disengaging following to start homing to URDF zero.')
            self.target = None
        self.home_active = True
        self.home_command = self.clamp(self.follower[0])
        self.home_speed = (0.0,) * 7
        self.home_last_tick = time.monotonic()
        self.home_zero_since = None
        response.success = True
        response.message = 'Homing to URDF zero started.'
        return response

    def set_following(self, request, response):
        if self.home_active:
            self.cancel_home('Homing cancelled by enable_following request.')
            if not request.data:
                response.success = True
                response.message = 'Homing cancelled. Follower holds its measured position.'
            else:
                response.success = False
                response.message = 'Homing cancelled; follower holds position. Call enable_following(true) again to enable following.'
            return response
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
        if self.home_active:
            if not self.controller_ready():
                self.cancel_home('The follower position controller is inactive during homing.')
                return
            if not self.fresh(self.follower):
                self.cancel_home('Follower feedback timed out during homing.')
                return
            now = time.monotonic()
            dt = now - self.home_last_tick if self.home_last_tick is not None else 0.0
            if not math.isfinite(dt) or dt <= 0.0:
                self.cancel_home(f'Homing aborted due to invalid dt ({dt:.4f} s).')
                return
            if dt > 0.05:
                self.cancel_home(f'Homing aborted due to loop delay ({dt:.4f} s > 0.05 s).')
                return
            self.home_last_tick = now
            next_command, next_speed, violation = step_home_ramp(
                self.home_command,
                self.home_speed,
                self.follower[0],
                dt,
                self.lower,
                self.upper,
                self.home_velocity,
                self.home_acceleration,
                self.tracking_error,
                self.compliant_gripper,
            )
            if violation is not None:
                self.cancel_home(f'Homing aborted by tracking guard: {violation}')
                return
            self.home_command = next_command
            self.home_speed = next_speed
            if max(abs(value) for value in self.home_command) < 1e-6:
                measured = self.follower[0]
                exact_zero = max(abs(value) for value in measured[:6]) < 0.005 and abs(measured[6]) < 0.0005
                if self.home_zero_since is None:
                    self.home_zero_since = now
                if exact_zero or (now - self.home_zero_since >= self.home_settle_time_s):
                    self.home_active = False
                    self.home_command = None
                    self.home_speed = (0.0,) * 7
                    self.home_last_tick = None
                    self.home_zero_since = None
                    self.send(measured, hold=True)
                    self.get_logger().info(
                        'Đã về home URDF zero.' if exact_zero
                        else 'Đã hoàn tất giữ home URDF zero (có độ võng tĩnh nhỏ).'
                    )
                    return
            else:
                self.home_zero_since = None
            self.send(self.home_command, hold=False)
            return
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
