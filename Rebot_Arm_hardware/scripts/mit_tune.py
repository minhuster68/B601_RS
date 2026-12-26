#!/usr/bin/env python3
"""Tune one B601-RS MIT joint at a time in a dedicated ros2_control session."""

import argparse
import math
import os
from pathlib import Path
import runpy
import shlex
import statistics
import tempfile
import time
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import DynamicJointState, JointTrajectoryControllerState
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectoryPoint
import yaml


NS = '/mit_tune'
GAINS = ('mit_kp', 'mit_kd')
FRESH_S = .25
HELP = ('show | select 1..7 | gain KP KD | test [DELTA] | restore | save | quit\n'
        'DELTA is in degrees for the arm and mm per finger for the gripper. '
        'Use a negative DELTA to test in the other direction.')


def save_gains(path, joint, values):
    # Preserve calibration comments, ordering and all unrelated YAML fields.
    original = path.read_text(encoding='utf-8')
    root = dict((key.value, value) for key, value in yaml.compose(original).value)
    joints = dict((key.value, value) for key, value in root['joints'].value)
    fields = dict((key.value, value) for key, value in joints[joint].value)
    replacements = []
    for key, value in zip(GAINS, values):
        field = fields[key]
        if not isinstance(field, yaml.ScalarNode) or field.start_mark.line != field.end_mark.line:
            raise ValueError(f'{joint}.{key} must be a single-line scalar')
        replacements.append((field.start_mark.index, field.end_mark.index, repr(float(value))))
    updated = original
    for start, end, text in sorted(replacements, reverse=True):
        updated = updated[:start] + text + updated[end:]
    expected = yaml.safe_load(original)
    expected['joints'][joint].update(zip(GAINS, values))
    if yaml.safe_load(updated) != expected:
        raise ValueError('Saving would change another YAML value')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
            os.chmod(temporary, path.stat().st_mode & 0o777)
            if path.read_text(encoding='utf-8') != original:
                raise ValueError(f'{path} was edited while saving. Retry with the latest file.')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def point(position, seconds):
    nanoseconds = round(seconds * 1e9)
    return JointTrajectoryPoint(
        positions=[position], time_from_start=Duration(
            sec=nanoseconds // 1_000_000_000, nanosec=nanoseconds % 1_000_000_000))


class MitTuner(Node):
    def __init__(self, config, limits):
        super().__init__('mit_tuner')
        self.motors = config['joints']
        self.names = tuple(limits)
        self.limits = limits
        self.selected = self.names[0]
        self.gain_state = {}
        self.controller_state = None
        self.samples = None
        self.gain_time = self.state_time = -math.inf
        self.create_subscription(DynamicJointState, f'{NS}/joint_state_broadcaster/dynamic_joint_states',
                                 self.on_gains, qos_profile_sensor_data)
        self.create_subscription(JointTrajectoryControllerState, f'{NS}/mit_position/controller_state',
                                 self.on_state, qos_profile_sensor_data)
        self.gain_publishers = {gain: self.create_publisher(Float64MultiArray, f'{NS}/{gain}/commands', 1)
                                for gain in GAINS}
        self.trajectory = ActionClient(self, FollowJointTrajectory, f'{NS}/mit_position/follow_joint_trajectory')

    def stamp_is_fresh(self, header):
        stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
        return -.05 <= self.get_clock().now().nanoseconds * 1e-9 - stamp <= FRESH_S

    def on_gains(self, msg):
        if not self.stamp_is_fresh(msg.header):
            return
        gains = {}
        for name, data in zip(msg.joint_names, msg.interface_values):
            if name in self.names:
                values = dict(zip(data.interface_names, data.values))
                if all(math.isfinite(values.get(key, math.nan)) for key in GAINS):
                    gains[name] = tuple(values[key] for key in GAINS)
        if len(gains) == len(self.names):
            self.gain_state = gains
            self.gain_time = time.monotonic()

    def on_state(self, msg):
        if not self.stamp_is_fresh(msg.header):
            return
        # Earlier Humble controller releases used desired/actual.
        reference = msg.reference.positions or msg.desired.positions
        feedback = msg.feedback.positions or msg.actual.positions
        states = dict(zip(msg.joint_names, zip(reference, feedback)))
        if not all(name in states and all(map(math.isfinite, states[name])) for name in self.names):
            return
        self.controller_state = states
        self.state_time = time.monotonic()
        if self.samples is not None:
            self.samples.append(states[self.selected])

    def wait_until(self, predicate, timeout, error):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.04)
            if predicate():
                return
        raise RuntimeError(error)

    def ready(self):
        latest = time.monotonic()
        return (latest - self.gain_time < FRESH_S and latest - self.state_time < FRESH_S
                and self.trajectory.server_is_ready()
                and all(pub.get_subscription_count() for pub in self.gain_publishers.values()))

    def sync(self, timeout=2.):
        self.wait_until(self.ready, timeout, 'Không nhận được phản hồi mới từ launch mit_tune.')

    def apply(self, kp, kd):
        motor = self.motors[self.selected]
        kp_max, kd_max = {'RS06': (5000., 100.), 'RS00': (500., 5.)}[motor['model']]
        if not (0 < kp <= kp_max and 0 < kd <= kd_max):
            raise ValueError(f"{motor['model']}: Kp trong (0, {kp_max:g}], Kd trong (0, {kd_max:g}].")
        self.sync()
        baseline = self.gain_state[self.selected]
        ramp_s = max(abs(kp - baseline[0]) / 10., abs(kd - baseline[1]) / 2.)
        for column, (key, value) in enumerate(zip(GAINS, (kp, kd))):
            values = [value if name == self.selected else self.gain_state[name][column] for name in self.names]
            self.gain_publishers[key].publish(Float64MultiArray(data=values))
        print(f'{self.selected} đang áp dụng Kp={kp:g}, Kd={kd:g}', flush=True)
        self.wait_until(lambda: self.ready() and all(
            math.isclose(actual, requested, abs_tol=1e-6)
            for actual, requested in zip(self.gain_state[self.selected], (kp, kd))),
            ramp_s + 3., 'Chưa xác nhận được gain mới. Dùng show để đọc lại gain hiện tại.')

    def test(self, delta):
        gripper = self.selected == 'gripper_joint1'
        bound, unit, speed = (2., 'mm/ngón', .006) if gripper else (2., 'độ', .10)
        scale = 1000. if gripper else 180. / math.pi
        if not 0 < abs(delta) <= bound:
            raise ValueError(f'Biên độ cần lớn hơn 0 và tối đa {bound:g} {unit}.')
        self.sync()
        start, _ = self.controller_state[self.selected]
        target = start + delta / scale
        lower, upper = self.limits[self.selected]
        if not (lower <= target <= upper and lower <= start <= upper):
            raise ValueError(f'Đích nằm ngoài giới hạn của {self.selected}. Đổi chiều hoặc giảm biên độ.')
        speed = min(speed, self.motors[self.selected]['max_velocity'])
        ramp = max(.5, abs(target - start) / speed)
        points = [point(start, .10), point(target, .10 + ramp), point(target, 1.10 + ramp),
                  point(start, 1.10 + 2 * ramp), point(start, 1.60 + 2 * ramp)]
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [self.selected]
        goal.trajectory.points = points
        print(f'{self.selected} thử {delta:+g} {unit}, giữ 1 giây rồi về mốc.', flush=True)
        self.samples = []
        sent = self.trajectory.send_goal_async(goal)
        handle = None
        try:
            self.wait_until(sent.done, 2., 'Mất phản hồi nhận lệnh thử.')
            handle = sent.result()
            if not handle.accepted:
                raise RuntimeError('Controller từ chối lệnh thử.')
            result = handle.get_result_async()
            deadline = time.monotonic() + 3. + 2 * ramp
            while not result.done():
                rclpy.spin_once(self, timeout_sec=.04)
                if time.monotonic() > deadline or time.monotonic() - self.state_time > FRESH_S:
                    raise RuntimeError('Mất phản hồi hoặc hết thời gian chạy thử.')
            outcome = result.result().result
            if outcome.error_code != FollowJointTrajectory.Result.SUCCESSFUL:
                raise RuntimeError(f'Test dừng với mã {outcome.error_code} {outcome.error_string}')
            if not self.samples:
                raise RuntimeError('Thiếu mẫu encoder cho bài thử.')
            error = [abs(wanted - actual) * scale for wanted, actual in self.samples]
            direction = math.copysign(1., delta)
            overshoot = max(0., max(direction * (actual - target) * scale for _, actual in self.samples))
            rms = math.sqrt(statistics.mean(value ** 2 for value in error))
            at_target = [abs(target - actual) * scale for wanted, actual in self.samples
                         if math.isclose(wanted, target, abs_tol=1e-6)]
            settling_error = f'{at_target[-1]:.3f}' if at_target else 'thiếu mẫu'
            print(f'{len(error)} mẫu | RMS {rms:.3f} | sai số đỉnh {max(error):.3f} | '
                  f'vượt đích {overshoot:.3f} | sai số khi giữ đích {settling_error} | '
                  f'sai số khi về mốc {error[-1]:.3f} [{unit}]')
        except (RuntimeError, KeyboardInterrupt):
            if handle is None and sent.done():
                handle = sent.result()
            if handle is not None and handle.accepted:
                cancelled = handle.cancel_goal_async()
                try:
                    self.wait_until(cancelled.done, 1., 'Chưa nhận xác nhận hủy bài thử.')
                except RuntimeError as error:
                    print(error)
            raise
        finally:
            self.samples = None

    def show(self):
        self.sync()
        for name in self.names:
            kp, kd = self.gain_state[name]
            wanted, actual = self.controller_state[name]
            scale, unit = (1000., 'mm/ngón') if name == 'gripper_joint1' else (180. / math.pi, 'độ')
            selected = '*' if name == self.selected else ' '
            print(f'{selected} {name:<14} Kp={kp:7.3f} Kd={kd:7.3f} '
                  f'encoder={actual * scale:8.3f} sai số={(wanted - actual) * scale:+8.3f} {unit}')


def main():
    share = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motors-file', type=Path, default=share / 'config/motors.yaml')
    args = parser.parse_args()
    path = args.motors_file.expanduser().resolve()
    try:
        config = yaml.safe_load(path.read_text(encoding='utf-8'))
        builder = runpy.run_path(str(share / 'tools/hardware_description.py'))
        description = Path(get_package_share_directory('rebot_arm_rs_description'))
        xml = ET.fromstring(builder['_build_description'](description, config, False, mit_tuning=True))
        limits = {node.get('name'): tuple(float(node.findtext(f"param[@name='{key}']"))
                                        for key in ('position_min', 'position_max'))
                  for node in xml.findall('ros2_control/joint')
                  if node.find("command_interface[@name='position']") is not None}
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f'{error}\n')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    tuner = MitTuner(config, limits)
    try:
        tuner.sync(timeout=12.)
        print(HELP)
        while True:
            try:
                words = shlex.split(input(f'{tuner.selected}> '))
                match words:
                    case ['quit' | 'exit']:
                        return 0
                    case []:
                        continue
                    case ['show']:
                        tuner.show()
                    case ['select', index] if index.isdecimal() and 1 <= int(index) <= len(tuner.names):
                        tuner.selected = tuner.names[int(index) - 1]
                        tuner.show()
                    case ['gain', kp, kd]:
                        tuner.apply(float(kp), float(kd))
                    case ['test', *delta] if len(delta) <= 1:
                        tuner.test(float(delta[0]) if delta else 1.)
                    case ['save']:
                        tuner.sync()
                        save_gains(path, tuner.selected, tuner.gain_state[tuner.selected])
                        print(f'Đã lưu gain của {tuner.selected} vào {path}')
                    case ['restore']:
                        saved = yaml.safe_load(path.read_text(encoding='utf-8'))['joints'][tuner.selected]
                        tuner.apply(*(saved[key] for key in GAINS))
                    case _:
                        print(HELP)
            except (OSError, RuntimeError, ValueError, KeyError, yaml.YAMLError) as error:
                print(error)
    except (KeyboardInterrupt, EOFError):
        return 0
    except RuntimeError as error:
        parser.exit(1, f'{error}\n')
    finally:
        tuner.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
