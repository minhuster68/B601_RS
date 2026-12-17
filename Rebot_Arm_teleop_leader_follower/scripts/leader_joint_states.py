#!/usr/bin/env python3
"""Capture Feetech calibration and publish the leader pose for RViz."""

import argparse
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState

from leader_probe import FeetechReader, ServoReadError


ARM_JOINTS = tuple(f'joint{i}' for i in range(1, 7))
GRIPPER_JOINT = 'gripper_joint1'
TICKS_PER_TURN = 4096
HALF_TURN = TICKS_PER_TURN // 2
MIN_CALIBRATION_TRAVEL = 5


def tick_delta(ticks, reference):
    return (ticks - reference + HALF_TURN) % TICKS_PER_TURN - HALF_TURN


def calibration_delta(ticks, reference, label):
    delta = tick_delta(ticks, reference)
    if not MIN_CALIBRATION_TRAVEL <= abs(delta) < HALF_TURN:
        raise ValueError(f'{label}: cần dịch ít nhất {MIN_CALIBRATION_TRAVEL} tick và dưới nửa vòng servo.')
    return delta


def capture(reader, calibration_file):
    if calibration_file.exists():
        raise ValueError(f'Đã có file {calibration_file}. Chọn tên khác để lưu mốc mới.')

    input('Đặt leader tại dáng URDF zero và đóng kẹp, rồi nhấn Enter: ')
    zero = {name: reader.position(index) for index, name in enumerate(ARM_JOINTS, start=1)}
    closed = reader.position(7)
    joints = {}
    for index, name in enumerate(ARM_JOINTS, start=1):
        while True:
            input(f'{name}: Xoay nhẹ theo chiều góc dương trên RViz, giữ đó rồi nhấn Enter: ')
            try:
                delta = calibration_delta(reader.position(index), zero[name], name)
            except ValueError as error:
                print(error)
                continue
            direction = 1 if delta > 0 else -1
            joints[name] = {'zero_ticks': zero[name], 'direction': direction}
            print(f'  {name}: zero={zero[name]}, direction={direction:+d}')
            break

    while True:
        input('Mở kẹp đến độ mở lớn nhất muốn dùng, giữ đó rồi nhấn Enter: ')
        opened = reader.position(7)
        try:
            calibration_delta(opened, closed, GRIPPER_JOINT)
        except ValueError as error:
            print(error)
            continue
        break

    calibration_file.parent.mkdir(parents=True, exist_ok=True)
    with calibration_file.open('x', encoding='utf-8') as stream:
        json.dump({'joints': joints, 'gripper': {'closed_ticks': closed, 'open_ticks': opened}},
                  stream, indent=2)
        stream.write('\n')
    print(f'Đã lưu mốc tại {calibration_file}')


def load_calibration(calibration_file):
    with calibration_file.open(encoding='utf-8') as stream:
        data = json.load(stream)

    try:
        joints = [(data['joints'][name]['zero_ticks'], data['joints'][name]['direction'])
                  for name in ARM_JOINTS]
        closed = data['gripper']['closed_ticks']
        opened = data['gripper']['open_ticks']
    except (KeyError, TypeError) as error:
        raise ValueError('File hiệu chuẩn phải có mốc cho sáu khớp và hai mốc cho kẹp.') from error

    if any(type(zero) is not int or type(direction) is not int or direction not in (-1, 1)
           for zero, direction in joints):
        raise ValueError('Mỗi khớp cần zero_ticks nguyên và direction bằng +1 hoặc -1.')
    if type(closed) is not int or type(opened) is not int:
        raise ValueError('Mốc đóng và mở kẹp phải là số tick nguyên.')
    return joints, closed, calibration_delta(opened, closed, GRIPPER_JOINT)


def joint_limits():
    share = Path(get_package_share_directory('rebot_arm_rs_description'))
    robot = ET.parse(share / 'urdf' / 'ReBot_Arm_RS.urdf')
    limits = {}
    for name in (*ARM_JOINTS, GRIPPER_JOINT):
        limit = robot.find(f"joint[@name='{name}']/limit")
        limits[name] = float(limit.get('lower')), float(limit.get('upper'))
    return limits


class LeaderJointStates(Node):
    def __init__(self, reader, calibration, limits, unclamped=False):
        super().__init__('leader_joint_states')
        self.reader = reader
        self.joints, self.closed, self.gripper_travel = calibration
        self.limits = limits
        self.unclamped = unclamped
        self.publisher = self.create_publisher(JointState, 'joint_states', 10)
        self.timer = self.create_timer(1.0 / 60.0, self.publish_positions)

    def publish_positions(self):
        try:
            ticks = [self.reader.position(index) for index in range(1, 8)]
        except (ServoReadError, OSError) as error:
            self.get_logger().warning(f'Đang chờ đủ encoder leader. {error}', throttle_duration_sec=2.0)
            return

        positions = []
        for name, tick, (zero, direction) in zip(ARM_JOINTS, ticks, self.joints):
            radians = direction * tick_delta(tick, zero) * math.tau / TICKS_PER_TURN
            low, high = self.limits[name]
            positions.append(radians if self.unclamped else max(low, min(high, radians)))

        opening = tick_delta(ticks[6], self.closed) / self.gripper_travel
        low, high = self.limits[GRIPPER_JOINT]
        if not self.unclamped:
            opening = max(0.0, min(1.0, opening))
        positions.append(low + opening * (high - low))

        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = [*ARM_JOINTS, GRIPPER_JOINT]
        message.position = positions
        self.publisher.publish(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['calibrate', 'preview'])
    parser.add_argument('--port', required=True)
    parser.add_argument('--baud', type=int, default=1_000_000)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--unclamped', action='store_true', help='Publish calibrated travel outside the model range.')
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    calibration_file = args.calibration.expanduser()

    try:
        if args.mode == 'calibrate':
            with FeetechReader(args.port, args.baud) as reader:
                capture(reader, calibration_file)
        else:
            calibration = load_calibration(calibration_file)
            limits = joint_limits()
            with FeetechReader(args.port, args.baud) as reader:
                rclpy.init()
                try:
                    node = LeaderJointStates(reader, calibration, limits, unclamped=args.unclamped)
                    try:
                        rclpy.spin(node)
                    finally:
                        node.destroy_node()
                finally:
                    rclpy.try_shutdown()
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    except (EOFError, OSError, ServoReadError, ValueError) as error:
        parser.exit(1, f'Leader: {error}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
