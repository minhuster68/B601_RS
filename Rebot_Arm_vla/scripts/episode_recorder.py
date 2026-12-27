#!/usr/bin/env python3
"""Record synchronized B601-RS demonstrations to HDF5 for ACT / SmolVLA."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rebot_arm_teleop_quest.msg import TeleopCommand
from sensor_msgs.msg import Image, JointState
from std_srvs.srv import SetBool

from episode_io import (
    JOINT_NAMES,
    image_msg_to_rgb,
    next_episode_index,
    parse_named_topics,
    parse_resize,
    save_episode_hdf5,
)


TELEOP_PRESETS = {
    'leader': (
        '/leader_follower/joint_states',
        '/leader_follower/follower_joint_controller/commands',
    ),
    'quest': (
        '/joint_states',
        '/quest_joint_controller/commands',
    ),
}

HELP_TEXT = (
    'Phím điều khiển:\n'
    '  Enter (hoặc r)   : Bắt đầu ghi / Dừng ghi episode\n'
    '  s                : Lưu episode vừa ghi\n'
    '  d                : Hủy episode vừa ghi\n'
    '  f (hoặc f on/off): Bật / Tắt bám leader-follower (--teleop leader; "f off" dùng được khi đang ghi)\n'
    '  c (hoặc status)  : Kiểm tra trạng thái & độ tươi các stream\n'
    '  bg               : Chụp ảnh nền (10 frame trung bình) cho cảm biến tactile\n'
    '  q                : Thoát'
)


def is_following_active(
    latest_cmd: tuple[Any, bool, bool, float] | None,
    now: float,
    stale_timeout: float,
) -> bool:
    if latest_cmd is None:
        return False
    _, hold_arm, hold_gripper, ts = latest_cmd
    if now - ts > stale_timeout:
        return False
    return not (hold_arm and hold_gripper)


def describe_follow_state(
    latest_cmd: tuple[Any, bool, bool, float] | None,
    now: float,
    stale_timeout: float,
) -> str:
    if latest_cmd is None:
        return 'CHƯA RÕ (chưa nhận TeleopCommand)'
    _, hold_arm, hold_gripper, ts = latest_cmd
    if now - ts > stale_timeout:
        return 'ĐANG TẮT / MẤT TÍN HIỆU (command quá hạn)'
    if hold_arm and hold_gripper:
        return 'ĐANG TẮT (hold)'
    return 'ĐANG BÁM (active)'


def resolve_follow_target(
    enable: bool | None,
    latest_cmd: tuple[Any, bool, bool, float] | None,
    now: float,
    stale_timeout: float,
) -> bool:
    if enable is not None:
        return bool(enable)
    return not is_following_active(latest_cmd, now, stale_timeout)


def parse_follow_command(line: str) -> tuple[bool, bool | None]:
    tokens = line.strip().lower().split()
    if tokens in (['f'], ['follow']):
        return (True, None)
    if tokens in (['f', 'on'], ['follow', 'on'], ['f', '1'], ['follow', '1']):
        return (True, True)
    if tokens in (['f', 'off'], ['follow', 'off'], ['f', '0'], ['follow', '0']):
        return (True, False)
    return (False, None)


class EpisodeRecorder(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__('b601_episode_recorder')
        self.args = args
        self.cameras = parse_named_topics(args.cameras)
        self.tactile = parse_named_topics(args.tactile)
        self.resize = parse_resize(args.resize)
        if not self.cameras:
            raise ValueError('Cần ít nhất 1 camera trong --cameras.')
        if args.rate <= 0 or args.rate > 60:
            raise ValueError('--rate phải nằm trong (0, 60] Hz.')

        preset_js, preset_cmd = TELEOP_PRESETS[args.teleop]
        self.joint_topic = args.joint_states or preset_js
        self.command_topic = args.command_topic or preset_cmd
        self.output_dir = Path(args.output_dir).expanduser()

        qos = QoSProfile(
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.lock = threading.Lock()
        self.latest_images: dict[str, tuple[np.ndarray, float]] = {}
        self.latest_tactile: dict[str, tuple[np.ndarray, float]] = {}
        self.latest_joints: tuple[np.ndarray, np.ndarray, float] | None = None
        self.latest_cmd: tuple[np.ndarray, bool, bool, float] | None = None
        self.backgrounds: dict[str, np.ndarray] = {}

        self.recording = False
        self.samples: list[dict] = []
        self.dropped_ticks = 0
        self.last_progress_at = 0.0
        self.record_error: str | None = None

        for name, topic in self.cameras:
            self.create_subscription(Image, topic, self._make_image_cb(self.latest_images, name), qos)
        for name, topic in self.tactile:
            self.create_subscription(Image, topic, self._make_image_cb(self.latest_tactile, name), qos)
        self.create_subscription(JointState, self.joint_topic, self._on_joints, qos)
        self.create_subscription(TeleopCommand, self.command_topic, self._on_command, qos)
        self.create_timer(1.0 / args.rate, self._on_tick)
        self.follow_client = (
            self.create_client(SetBool, '/leader_follower/enable_following')
            if args.teleop == 'leader'
            else None
        )

    def _make_image_cb(self, store: dict[str, tuple[np.ndarray, float]], name: str):
        def _cb(msg: Image):
            try:
                frame = image_msg_to_rgb(msg, self.resize)
            except ValueError as error:
                self.get_logger().warning(f'Bỏ qua frame lỗi từ {name}: {error}', throttle_duration_sec=2.0)
                return
            with self.lock:
                store[name] = (frame, time.monotonic())
        return _cb

    def _on_joints(self, msg: JointState):
        if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
            return
        pos_map = dict(zip(msg.name, msg.position))
        if any(name not in pos_map for name in JOINT_NAMES):
            return
        qpos = np.asarray([pos_map[name] for name in JOINT_NAMES], dtype=np.float32)
        if not np.isfinite(qpos).all():
            return
        if len(msg.velocity) == len(msg.name):
            vel_map = dict(zip(msg.name, msg.velocity))
            qvel = np.asarray([vel_map[name] for name in JOINT_NAMES], dtype=np.float32)
            if not np.isfinite(qvel).all():
                qvel = np.zeros(len(JOINT_NAMES), dtype=np.float32)
        else:
            qvel = np.zeros(len(JOINT_NAMES), dtype=np.float32)
        with self.lock:
            self.latest_joints = (qpos, qvel, time.monotonic())

    def _on_command(self, msg: TeleopCommand):
        if tuple(msg.joint_names) != JOINT_NAMES:
            return
        positions = np.asarray(msg.positions, dtype=np.float32)
        if positions.shape != (len(JOINT_NAMES),) or not np.isfinite(positions).all():
            return
        with self.lock:
            self.latest_cmd = (positions, bool(msg.hold_arm), bool(msg.hold_gripper), time.monotonic())

    def _missing_or_stale(self, now: float) -> list[str]:
        timeout = self.args.stale_timeout
        issues = []
        for name, _ in self.cameras:
            entry = self.latest_images.get(name)
            if entry is None:
                issues.append(f'{name}=chưa nhận')
            elif now - entry[1] > timeout:
                issues.append(f'{name}=trễ {(now - entry[1]) * 1000:.0f} ms')
        for name, _ in self.tactile:
            entry = self.latest_tactile.get(name)
            if entry is None:
                issues.append(f'{name}=chưa nhận')
            elif now - entry[1] > timeout:
                issues.append(f'{name}=trễ {(now - entry[1]) * 1000:.0f} ms')
        if self.latest_joints is None:
            issues.append('joint_states=chưa nhận')
        elif now - self.latest_joints[2] > timeout:
            issues.append(f'joint_states=trễ {(now - self.latest_joints[2]) * 1000:.0f} ms')
        if self.args.require_command:
            if self.latest_cmd is None:
                issues.append('command=chưa nhận')
            elif now - self.latest_cmd[3] > timeout:
                issues.append(f'command=trễ {(now - self.latest_cmd[3]) * 1000:.0f} ms')
        return issues

    def _on_tick(self):
        now = time.monotonic()
        with self.lock:
            if not self.recording:
                return
            issues = self._missing_or_stale(now)
            if issues:
                self.dropped_ticks += 1
                self.record_error = ', '.join(issues)
                return
            qpos, qvel, j_time = self.latest_joints
            images = {name: self.latest_images[name][0] for name, _ in self.cameras}
            tactile = {name: self.latest_tactile[name][0] for name, _ in self.tactile}
            stamp_list = [j_time]
            stamp_list.extend(self.latest_images[name][1] for name, _ in self.cameras)
            stamp_list.extend(self.latest_tactile[name][1] for name, _ in self.tactile)
            skew_ms = (max(stamp_list) - min(stamp_list)) * 1000.0

            if self.latest_cmd is not None and now - self.latest_cmd[3] <= self.args.stale_timeout:
                cmd_pos, hold_arm, hold_gripper, _ = self.latest_cmd
                action = cmd_pos.copy()
                if hold_arm:
                    action[:6] = qpos[:6]
                if hold_gripper:
                    action[6] = qpos[6]
                cmd_label = 'HOLD' if (hold_arm and hold_gripper) else 'LIVE'
            else:
                action = qpos.copy()
                hold_arm = True
                hold_gripper = True
                cmd_label = 'FALLBACK_QPOS'

            self.samples.append({
                'time': now,
                'qpos': qpos.copy(),
                'qvel': qvel.copy(),
                'action': action,
                'action_is_hold': [hold_arm, hold_gripper],
                'images': images,
                'tactile': tactile,
                'sync_skew_ms': skew_ms,
            })
            if now - self.last_progress_at >= 1.0:
                elapsed = now - self.samples[0]['time']
                print(
                    f'  [ĐANG GHI] {len(self.samples)} frames | {elapsed:.1f}s | '
                    f'lệch={skew_ms:.1f} ms | drop={self.dropped_ticks} | cmd={cmd_label}',
                    flush=True,
                )
                self.last_progress_at = now

    def toggle_following(self, enable: bool | None = None):
        if self.follow_client is None:
            print('Chế độ Quest bật/tắt bám bằng nút Grip trên tay cầm phải.')
            return
        if not self.follow_client.wait_for_service(timeout_sec=1.0):
            print('Chưa thấy service /leader_follower/enable_following (hãy đợi teleop khởi động xong).')
            return
        with self.lock:
            target = resolve_follow_target(enable, self.latest_cmd, time.monotonic(), self.args.stale_timeout)
        future = self.follow_client.call_async(SetBool.Request(data=target))
        deadline = time.monotonic() + 2.0
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            self.follow_client.remove_pending_request(future)
            print('Quá thời gian chờ phản hồi từ /leader_follower/enable_following.')
            return
        try:
            response = future.result()
        except Exception as error:
            print(f'Lỗi gọi service enable_following: {error}')
            return
        if response is None:
            print('Không nhận được phản hồi hợp lệ từ /leader_follower/enable_following.')
            return
        if response.success:
            state = 'ĐÃ BẬT BÁM' if target else 'ĐÃ TẮT BÁM (follower giữ vị trí)'
            print(f'[Leader-Follower] {state}: {response.message}')
        else:
            print(f'[Leader-Follower] Chưa đổi được trạng thái bám: {response.message}')

    def print_status(self):
        now = time.monotonic()
        with self.lock:
            images = dict(self.latest_images)
            tactile = dict(self.latest_tactile)
            bg_names = set(self.backgrounds.keys())
            latest_joints = self.latest_joints
            latest_cmd = self.latest_cmd
        print(f'Teleop mode: {self.args.teleop} | Output: {self.output_dir}')
        print(f'  Joint topic  : {self.joint_topic}')
        print(f'  Command topic: {self.command_topic}')
        if self.args.teleop == 'leader':
            print(f'  Following    : {describe_follow_state(latest_cmd, now, self.args.stale_timeout)}')
        for name, topic in self.cameras:
            entry = images.get(name)
            if entry is None:
                print(f'  [THIẾU] {name:<14} ({topic})')
            else:
                frame, ts = entry
                print(f'  [OK]    {name:<14} {frame.shape[1]}x{frame.shape[0]} | tuổi={(now - ts) * 1000:.0f} ms')
        for name, topic in self.tactile:
            entry = tactile.get(name)
            bg_state = 'có bg' if name in bg_names else 'chưa có bg'
            if entry is None:
                print(f'  [THIẾU] {name:<14} ({topic}) | {bg_state}')
            else:
                frame, ts = entry
                print(
                    f'  [OK]    {name:<14} {frame.shape[1]}x{frame.shape[0]} | '
                    f'tuổi={(now - ts) * 1000:.0f} ms | {bg_state}'
                )
        if latest_joints is None:
            print('  [THIẾU] joint_states')
        else:
            qpos, _, ts = latest_joints
            print(
                f'  [OK]    joint_states   tuổi={(now - ts) * 1000:.0f} ms | '
                f'q={np.round(qpos, 3).tolist()}'
            )
        if latest_cmd is None:
            print('  [INFO]  command        chưa nhận (nếu chưa bật bám thì sẽ fallback qpos)')
        else:
            _, hold_arm, hold_gripper, ts = latest_cmd
            age = now - ts
            if age > self.args.stale_timeout:
                tag = '[STALE]'
            elif hold_arm and hold_gripper:
                tag = '[HOLD] '
            else:
                tag = '[OK]   '
            print(
                f'  {tag} command        tuổi={age * 1000:.0f} ms | '
                f'hold_arm={hold_arm} hold_gripper={hold_gripper}'
            )

    def capture_backgrounds(self, count: int = 10):
        if not self.tactile:
            print('Không có stream tactile nào được bật (--tactile đang để trống).')
            return
        print(f'Đang chụp trung bình {count} frame nền (đảm bảo ngón kẹp không chạm vật)...', flush=True)
        accum: dict[str, list[np.ndarray]] = {name: [] for name, _ in self.tactile}
        deadline = time.monotonic() + 5.0
        last_seen: dict[str, float] = {}
        while time.monotonic() < deadline and any(len(v) < count for v in accum.values()):
            with self.lock:
                for name, _ in self.tactile:
                    entry = self.latest_tactile.get(name)
                    if entry is not None and entry[1] != last_seen.get(name) and len(accum[name]) < count:
                        accum[name].append(entry[0].astype(np.float32))
                        last_seen[name] = entry[1]
            time.sleep(0.02)
        for name, frames in accum.items():
            if not frames:
                print(f'  [LỖI] Không nhận được frame nền từ {name}')
                continue
            bg = np.clip(np.round(np.mean(frames, axis=0)), 0, 255).astype(np.uint8)
            with self.lock:
                self.backgrounds[name] = bg
            print(f'  [OK] Đã lưu ảnh nền {name} ({len(frames)} frame, {bg.shape[1]}x{bg.shape[0]})')

    def start_recording(self) -> bool:
        now = time.monotonic()
        with self.lock:
            issues = self._missing_or_stale(now)
            if issues:
                print('Chưa thể bắt đầu ghi — stream thiếu/trễ: ' + ', '.join(issues))
                return False
            self.samples = []
            self.dropped_ticks = 0
            self.record_error = None
            self.last_progress_at = now
            self.recording = True
        print('>>> BẮT ĐẦU GHI. Nhấn Enter lần nữa để dừng.', flush=True)
        return True

    def stop_recording(self) -> tuple[list[dict], int, str | None]:
        with self.lock:
            self.recording = False
            samples = self.samples
            dropped = self.dropped_ticks
            err = self.record_error
            self.samples = []
        return samples, dropped, err

    def save_samples(self, samples: list[dict], dropped: int) -> Path:
        index = next_episode_index(self.output_dir)
        out_path = self.output_dir / f'episode_{index:04d}.hdf5'
        metadata = {
            'task': self.args.task,
            'language_instruction': self.args.instruction,
            'fps': self.args.rate,
            'teleop_mode': self.args.teleop,
            'joint_names': list(JOINT_NAMES),
            'camera_names': [name for name, _ in self.cameras],
            'tactile_names': [name for name, _ in self.tactile],
            'created_at': datetime.now(timezone.utc).isoformat(),
            'dropped_ticks': dropped,
        }
        with self.lock:
            bgs = {k: v.copy() for k, v in self.backgrounds.items()}
        compression = None if self.args.compression == 'none' else self.args.compression
        return save_episode_hdf5(out_path, samples, metadata, backgrounds=bgs, compression=compression)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teleop', choices=('leader', 'quest'), default='leader')
    parser.add_argument('--joint-states', default='', help='Ghi đè topic JointState của follower.')
    parser.add_argument('--command-topic', default='', help='Ghi đè topic TeleopCommand.')
    parser.add_argument(
        '--cameras',
        default='cam_ext:/cam_ext/color/image_raw,cam_wrist:/cam_wrist/color/image_raw',
        help='Danh sách camera dạng name:/topic, phân cách bởi dấu phẩy.',
    )
    parser.add_argument(
        '--tactile',
        default='',
        help='Danh sách tactile DIGIT tùy chọn, ví dụ: tactile_left:/tactile/left/image_raw,tactile_right:/tactile/right/image_raw',
    )
    parser.add_argument('--output-dir', default='~/b601_datasets/pick_and_place_tray')
    parser.add_argument('--task', default='pick_and_place_tray')
    parser.add_argument('--instruction', default='pick up the object and place it into the tray')
    parser.add_argument('--rate', type=float, default=20.0)
    parser.add_argument('--resize', default='', help='Resize ảnh trước khi lưu, dạng WxH (ví dụ 320x240).')
    parser.add_argument('--compression', choices=('lzf', 'gzip', 'none'), default='lzf')
    parser.add_argument('--stale-timeout', type=float, default=0.35)
    parser.add_argument('--require-command', action='store_true', help='Bắt buộc phải có luồng TeleopCommand khi ghi.')
    return parser


def main() -> int:
    args = build_parser().parse_args()
    rclpy.init()
    node = EpisodeRecorder(args)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        time.sleep(0.5)
        print(HELP_TEXT)
        node.print_status()
        while rclpy.ok():
            prompt = '[REC] Enter=dừng> ' if node.recording else f'[Sẵn sàng #{next_episode_index(node.output_dir):04d}]> '
            line = input(prompt).strip().lower()
            if node.recording:
                if line in ('', 'r', 'stop'):
                    samples, dropped, last_err = node.stop_recording()
                    if not samples:
                        print(f'Không thu được frame nào (lỗi gần nhất: {last_err}).')
                        continue
                    duration = samples[-1]['time'] - samples[0]['time']
                    actual_fps = (len(samples) - 1) / duration if duration > 0 else 0.0
                    max_skew = max(s['sync_skew_ms'] for s in samples)
                    print(
                        f'Đã dừng: {len(samples)} frames | {duration:.2f}s | '
                        f'FPS={actual_fps:.1f} | lệch max={max_skew:.1f} ms | drop={dropped}'
                    )
                    if last_err:
                        print(f'  Cảnh báo có lúc mất/trễ stream: {last_err}')
                    while True:
                        choice = input('Lưu episode này? [s=lưu / d=hủy]: ').strip().lower()
                        if choice == 's':
                            saved = node.save_samples(samples, dropped)
                            size_mb = saved.stat().st_size / (1024 * 1024)
                            print(f'Đã lưu: {saved} ({size_mb:.1f} MB)')
                            break
                        if choice == 'd':
                            print('Đã hủy episode.')
                            break
                elif line in ('q', 'quit', 'exit'):
                    node.stop_recording()
                    return 0
                else:
                    is_follow_cmd, follow_target = parse_follow_command(line)
                    if is_follow_cmd and follow_target is False:
                        node.toggle_following(False)
                    else:
                        print('Đang ghi — nhấn Enter để dừng (hoặc "f off" để ngắt bám).')
                continue

            if line in ('q', 'quit', 'exit'):
                return 0
            if line in ('c', 'status'):
                node.print_status()
            elif line == 'bg':
                node.capture_backgrounds()
            elif line in ('', 'r', 'start'):
                node.start_recording()
            else:
                is_follow_cmd, follow_target = parse_follow_command(line)
                if is_follow_cmd:
                    node.toggle_following(follow_target)
                else:
                    print(HELP_TEXT)
    except (KeyboardInterrupt, EOFError):
        return 0
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
