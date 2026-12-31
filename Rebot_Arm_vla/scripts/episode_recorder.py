#!/usr/bin/env python3
"""Record synchronized B601-RS demonstrations to HDF5 for ACT / SmolVLA."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
from datetime import datetime, timezone
import math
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
from std_srvs.srv import SetBool, Trigger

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

FPS_WINDOW_SEC = 2.0
HEALTH_CHECK_PERIOD_SEC = 0.5
HEALTH_WARMUP_SEC = 0.5
DROP_ALERT_THROTTLE_SEC = 1.0
MAX_STAMP_HISTORY = 256

HELP_TEXT = (
    'Phím điều khiển:\n'
    '  Enter (hoặc r)   : Bắt đầu ghi / Dừng ghi episode\n'
    '  s                : Lưu episode vừa ghi\n'
    '  d                : Hủy episode vừa ghi\n'
    '  f (hoặc f on/off): Bật / Tắt bám leader-follower (--teleop leader; "f off" dùng được khi đang ghi)\n'
    '  h (hoặc home)    : Đưa follower về home URDF zero / hủy khi chưa ghi (--teleop leader; khi đang ghi dùng "f off" để hủy)\n'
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


def parse_home_command(line: str) -> bool:
    tokens = line.strip().lower().split()
    return tokens in (['h'], ['home'])


def compute_rolling_fps(
    timestamps: Sequence[float],
    now: float,
    window_sec: float = FPS_WINDOW_SEC,
) -> float:
    if window_sec <= 0.0:
        return 0.0
    cutoff = now - window_sec
    recent = sorted(t for t in timestamps if cutoff <= t <= now)
    if len(recent) < 2:
        return 0.0
    span = max(recent[-1] - recent[0], now - recent[0])
    if span <= 0.0:
        return 0.0
    return (len(recent) - 1) / span


def classify_stream_health(
    last_ts: float | None,
    now: float,
    fps: float,
    stale_timeout: float,
    min_fps: float,
) -> str:
    if last_ts is None:
        return 'MISSING'
    if now - last_ts > stale_timeout:
        return 'STALE'
    if min_fps > 0.0 and fps < min_fps:
        return 'LOW_FPS'
    return 'OK'


def evaluate_health_transition(
    prev_state: str | None,
    new_state: str,
    *,
    sample_count: int = 2,
    span_sec: float = 1.0,
) -> tuple[str | None, str | None]:
    if (
        prev_state in (None, 'MISSING')
        and new_state == 'LOW_FPS'
        and (sample_count < 3 or span_sec < HEALTH_WARMUP_SEC)
    ):
        return (prev_state, None)
    if new_state == prev_state:
        return (new_state, None)
    if new_state == 'MISSING':
        return ('MISSING', None)
    if new_state in ('STALE', 'LOW_FPS'):
        return (new_state, 'WARN')
    if new_state == 'OK':
        return ('OK', 'RECOVER') if prev_state in ('STALE', 'LOW_FPS') else ('OK', None)
    return (new_state, None)


def _format_low_fps(fps: float, min_fps: float) -> str:
    return f'{fps:.2f}' if round(fps, 1) >= round(min_fps, 1) else f'{fps:.1f}'


def format_stream_alert(
    name: str,
    alert_kind: str,
    new_state: str,
    *,
    fps: float,
    age_ms: float | None,
    min_fps: float,
) -> str:
    if alert_kind == 'RECOVER':
        return f'[OK CAM] {name} đã hồi phục ({fps:.1f} Hz)'
    if alert_kind == 'WARN' and new_state == 'STALE':
        return (
            f'[CẢNH BÁO CAM] {name}: mất khung hình / STALE '
            f'(trễ {0.0 if age_ms is None else age_ms:.0f} ms, {fps:.1f} Hz)'
        )
    if alert_kind == 'WARN' and new_state == 'LOW_FPS':
        fps_str = _format_low_fps(fps, min_fps)
        return f'[CẢNH BÁO CAM] {name}: FPS thấp / LOW_FPS ({fps_str} Hz < {min_fps:.1f} Hz)'
    raise ValueError(f'Unexpected alert_kind={alert_kind!r}, new_state={new_state!r}')


def format_stream_fps_summary(stream_fps: Sequence[tuple[str, float]], min_fps: float) -> str:
    parts = [
        f'{name}={_format_low_fps(fps, min_fps)}Hz(!)'
        if (min_fps > 0.0 and fps < min_fps)
        else f'{name}={fps:.1f}Hz'
        for name, fps in stream_fps
    ]
    return ' '.join(parts)


class EpisodeRecorder(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__('b601_episode_recorder')
        self.args = args
        self.cameras = parse_named_topics(args.cameras)
        self.tactile = parse_named_topics(args.tactile)
        self.resize = parse_resize(args.resize)
        if not self.cameras:
            raise ValueError('Cần ít nhất 1 camera trong --cameras.')
        if not math.isfinite(args.rate) or args.rate <= 0 or args.rate > 60:
            raise ValueError('--rate phải nằm trong (0, 60] Hz.')
        if not math.isfinite(args.min_cam_fps) or args.min_cam_fps < 0:
            raise ValueError('--min-cam-fps phải là số hữu hạn >= 0.')
        if not math.isfinite(args.stale_timeout) or args.stale_timeout <= 0:
            raise ValueError('--stale-timeout phải là số hữu hạn > 0.')

        preset_js, preset_cmd = TELEOP_PRESETS[args.teleop]
        self.joint_topic = args.joint_states or preset_js
        self.command_topic = args.command_topic or preset_cmd
        self.output_dir = Path(args.output_dir).expanduser()

        def _reliability(mode: str):
            return (
                ReliabilityPolicy.RELIABLE
                if mode == 'reliable'
                else ReliabilityPolicy.BEST_EFFORT
            )

        image_qos = QoSProfile(
            depth=2,
            reliability=_reliability(args.image_qos),
            durability=DurabilityPolicy.VOLATILE,
        )
        tactile_qos = QoSProfile(
            depth=2,
            reliability=_reliability(args.tactile_qos),
            durability=DurabilityPolicy.VOLATILE,
        )
        state_qos = QoSProfile(
            depth=2,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.lock = threading.Lock()
        self.latest_images: dict[str, tuple[np.ndarray, float]] = {}
        self.latest_tactile: dict[str, tuple[np.ndarray, float]] = {}
        self.image_stamps: dict[str, deque[float]] = {
            name: deque(maxlen=MAX_STAMP_HISTORY) for name, _ in self.cameras
        }
        self.tactile_stamps: dict[str, deque[float]] = {
            name: deque(maxlen=MAX_STAMP_HISTORY) for name, _ in self.tactile
        }
        self._stream_health: dict[tuple[str, str], str | None] = {}
        self.latest_joints: tuple[np.ndarray, np.ndarray, float] | None = None
        self.latest_cmd: tuple[np.ndarray, bool, bool, float] | None = None
        self.backgrounds: dict[str, np.ndarray] = {}

        self.recording = False
        self.samples: list[dict] = []
        self.dropped_ticks = 0
        self.last_progress_at = 0.0
        self.last_drop_alert_at = -float('inf')
        self.record_error: str | None = None

        for name, topic in self.cameras:
            self.create_subscription(
                Image, topic, self._make_image_cb(self.latest_images, self.image_stamps, name), image_qos
            )
        for name, topic in self.tactile:
            self.create_subscription(
                Image, topic, self._make_image_cb(self.latest_tactile, self.tactile_stamps, name), tactile_qos
            )
        self.create_subscription(JointState, self.joint_topic, self._on_joints, state_qos)
        self.create_subscription(TeleopCommand, self.command_topic, self._on_command, state_qos)
        self.create_timer(1.0 / args.rate, self._on_tick)
        self.create_timer(HEALTH_CHECK_PERIOD_SEC, self._on_health_check)
        self.follow_client = (
            self.create_client(SetBool, '/leader_follower/enable_following')
            if args.teleop == 'leader'
            else None
        )
        self.home_client = (
            self.create_client(Trigger, '/leader_follower/go_home')
            if args.teleop == 'leader'
            else None
        )

    def _make_image_cb(
        self,
        store: dict[str, tuple[np.ndarray, float]],
        stamps: dict[str, deque[float]],
        name: str,
    ):
        def _cb(msg: Image):
            try:
                frame = image_msg_to_rgb(msg, self.resize)
            except ValueError as error:
                self.get_logger().warning(f'Bỏ qua frame lỗi từ {name}: {error}', throttle_duration_sec=2.0)
                return
            with self.lock:
                now = time.monotonic()
                cutoff = now - FPS_WINDOW_SEC
                store[name] = (frame, now)
                dq = stamps[name]
                dq.append(now)
                while dq and dq[0] < cutoff:
                    dq.popleft()
        return _cb

    def _on_health_check(self):
        alerts: list[str] = []
        with self.lock:
            if self.recording:
                return
            now = time.monotonic()
            cutoff = now - FPS_WINDOW_SEC
            streams = [
                (('camera', name), name, self.latest_images.get(name), self.image_stamps[name])
                for name, _ in self.cameras
            ]
            streams.extend(
                (('tactile', name), name, self.latest_tactile.get(name), self.tactile_stamps[name])
                for name, _ in self.tactile
            )
            for key, name, entry, dq in streams:
                last_ts = entry[1] if entry is not None else None
                recent = sorted(t for t in dq if cutoff <= t <= now)
                sample_count = len(recent)
                span_sec = (now - recent[0]) if recent else 0.0
                fps = compute_rolling_fps(recent, now)
                new_state = classify_stream_health(
                    last_ts, now, fps, self.args.stale_timeout, self.args.min_cam_fps
                )
                next_state, alert_kind = evaluate_health_transition(
                    self._stream_health.get(key),
                    new_state,
                    sample_count=sample_count,
                    span_sec=span_sec,
                )
                self._stream_health[key] = next_state
                if alert_kind is not None:
                    age_ms = None if last_ts is None else (now - last_ts) * 1000.0
                    alerts.append(
                        format_stream_alert(
                            name,
                            alert_kind,
                            new_state,
                            fps=fps,
                            age_ms=age_ms,
                            min_fps=self.args.min_cam_fps,
                        )
                    )
        for msg in alerts:
            print(msg, flush=True)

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
        drop_alert_msg: str | None = None
        progress_data: tuple[float, int, float, float, int, str, list[tuple[str, tuple[float, ...]]]] | None = None
        with self.lock:
            if not self.recording:
                return
            now = time.monotonic()
            issues = self._missing_or_stale(now)
            if issues:
                self.dropped_ticks += 1
                self.record_error = ', '.join(issues)
                if now - self.last_drop_alert_at >= DROP_ALERT_THROTTLE_SEC:
                    self.last_drop_alert_at = now
                    drop_alert_msg = (
                        f'  [CẢNH BÁO LÚC GHI] drop={self.dropped_ticks} ({self.record_error})'
                    )
            else:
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
                    stamp_snapshots = [
                        (name, tuple(self.image_stamps[name])) for name, _ in self.cameras
                    ]
                    stamp_snapshots.extend(
                        (name, tuple(self.tactile_stamps[name])) for name, _ in self.tactile
                    )
                    progress_data = (
                        now,
                        len(self.samples),
                        elapsed,
                        skew_ms,
                        self.dropped_ticks,
                        cmd_label,
                        stamp_snapshots,
                    )
                    self.last_progress_at = now

        if drop_alert_msg is not None:
            print(drop_alert_msg, flush=True)
        elif progress_data is not None:
            tick_now, n_frames, elapsed, skew_ms, dropped, cmd_label, stamp_snapshots = progress_data
            stream_fps = [(name, compute_rolling_fps(ts_hist, tick_now)) for name, ts_hist in stamp_snapshots]
            stream_summary = format_stream_fps_summary(stream_fps, self.args.min_cam_fps)
            print(
                f'  [ĐANG GHI] {n_frames} frames | {elapsed:.1f}s | '
                f'lệch={skew_ms:.1f} ms | drop={dropped} | cmd={cmd_label} | {stream_summary}',
                flush=True,
            )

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

    def go_home(self):
        if self.home_client is None:
            print('Chế độ Quest về home bằng nút A trên tay cầm phải.')
            return
        if not self.home_client.wait_for_service(timeout_sec=1.0):
            print('Chưa thấy service /leader_follower/go_home (hãy đợi teleop khởi động xong).')
            return
        future = self.home_client.call_async(Trigger.Request())
        deadline = time.monotonic() + 2.0
        while rclpy.ok() and not future.done() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not future.done():
            self.home_client.remove_pending_request(future)
            print('Quá thời gian chờ phản hồi từ /leader_follower/go_home.')
            return
        try:
            response = future.result()
        except Exception as error:
            print(f'Lỗi gọi service go_home: {error}')
            return
        if response is None:
            print('Không nhận được phản hồi hợp lệ từ /leader_follower/go_home.')
            return
        if response.success:
            print(f'[Leader-Follower] HOME: {response.message}')
        else:
            print(f'[Leader-Follower] Chưa về home được: {response.message}')

    def print_status(self):
        with self.lock:
            now = time.monotonic()
            images = dict(self.latest_images)
            tactile = dict(self.latest_tactile)
            image_stamps = {k: tuple(v) for k, v in self.image_stamps.items()}
            tactile_stamps = {k: tuple(v) for k, v in self.tactile_stamps.items()}
            bg_names = set(self.backgrounds.keys())
            latest_joints = self.latest_joints
            latest_cmd = self.latest_cmd
        tag_map = {
            'OK': '[OK]     ',
            'LOW_FPS': '[LOW_FPS]',
            'STALE': '[STALE]  ',
            'MISSING': '[THIẾU]  ',
        }
        print(f'Teleop mode: {self.args.teleop} | Output: {self.output_dir}')
        print(f'  Joint topic  : {self.joint_topic}')
        print(f'  Command topic: {self.command_topic}')
        if self.args.teleop == 'leader':
            print(f'  Following    : {describe_follow_state(latest_cmd, now, self.args.stale_timeout)}')
        for name, topic in self.cameras:
            entry = images.get(name)
            if entry is None:
                print(f'  {tag_map["MISSING"]} {name:<14} ({topic})')
            else:
                frame, ts = entry
                fps = compute_rolling_fps(image_stamps[name], now)
                health = classify_stream_health(ts, now, fps, self.args.stale_timeout, self.args.min_cam_fps)
                print(
                    f'  {tag_map[health]} {name:<14} {frame.shape[1]}x{frame.shape[0]} | '
                    f'{fps:4.1f} Hz | tuổi={(now - ts) * 1000:.0f} ms'
                )
        for name, topic in self.tactile:
            entry = tactile.get(name)
            bg_state = 'có bg' if name in bg_names else 'chưa có bg'
            if entry is None:
                print(f'  {tag_map["MISSING"]} {name:<14} ({topic}) | {bg_state}')
            else:
                frame, ts = entry
                fps = compute_rolling_fps(tactile_stamps[name], now)
                health = classify_stream_health(ts, now, fps, self.args.stale_timeout, self.args.min_cam_fps)
                print(
                    f'  {tag_map[health]} {name:<14} {frame.shape[1]}x{frame.shape[0]} | '
                    f'{fps:4.1f} Hz | tuổi={(now - ts) * 1000:.0f} ms | {bg_state}'
                )
        if latest_joints is None:
            print('  [THIẾU]   joint_states')
        else:
            qpos, _, ts = latest_joints
            j_age = now - ts
            j_tag = '[STALE]  ' if j_age > self.args.stale_timeout else '[OK]     '
            print(
                f'  {j_tag} joint_states   tuổi={j_age * 1000:.0f} ms | '
                f'q={np.round(qpos, 3).tolist()}'
            )
        if latest_cmd is None:
            print('  [INFO]    command        chưa nhận (nếu chưa bật bám thì sẽ fallback qpos)')
        else:
            _, hold_arm, hold_gripper, ts = latest_cmd
            age = now - ts
            if age > self.args.stale_timeout:
                tag = '[STALE]  '
            elif hold_arm and hold_gripper:
                tag = '[HOLD]   '
            else:
                tag = '[OK]     '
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
        low_fps_streams: list[tuple[str, float]] = []
        with self.lock:
            now = time.monotonic()
            issues = self._missing_or_stale(now)
            if issues:
                error_msg = 'Chưa thể bắt đầu ghi — stream thiếu/trễ: ' + ', '.join(issues)
            else:
                error_msg = None
                if self.args.min_cam_fps > 0.0:
                    for name, _ in self.cameras:
                        entry = self.latest_images.get(name)
                        ts = entry[1] if entry is not None else None
                        fps = compute_rolling_fps(self.image_stamps[name], now)
                        if (
                            classify_stream_health(
                                ts, now, fps, self.args.stale_timeout, self.args.min_cam_fps
                            )
                            == 'LOW_FPS'
                        ):
                            low_fps_streams.append((name, fps))
                    for name, _ in self.tactile:
                        entry = self.latest_tactile.get(name)
                        ts = entry[1] if entry is not None else None
                        fps = compute_rolling_fps(self.tactile_stamps[name], now)
                        if (
                            classify_stream_health(
                                ts, now, fps, self.args.stale_timeout, self.args.min_cam_fps
                            )
                            == 'LOW_FPS'
                        ):
                            low_fps_streams.append((name, fps))
                self.samples = []
                self.dropped_ticks = 0
                self.record_error = None
                self.last_progress_at = now
                self.last_drop_alert_at = -float('inf')
                self.recording = True
        if error_msg is not None:
            print(error_msg)
            return False
        print('>>> BẮT ĐẦU GHI. Nhấn Enter lần nữa để dừng.', flush=True)
        if low_fps_streams:
            summary = format_stream_fps_summary(low_fps_streams, self.args.min_cam_fps)
            print(f'[CẢNH BÁO] Camera đang FPS thấp: {summary}', flush=True)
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
    parser.add_argument(
        '--image-qos',
        choices=('reliable', 'best_effort'),
        default='reliable',
        help='QoS reliability cho topic camera (reliable khớp mặc định RealSense; best_effort khớp publisher SENSOR_DATA).',
    )
    parser.add_argument(
        '--tactile-qos',
        choices=('best_effort', 'reliable'),
        default='best_effort',
        help='QoS reliability cho topic tactile (best_effort tương thích cả publisher SENSOR_DATA lẫn RELIABLE).',
    )
    parser.add_argument('--stale-timeout', type=float, default=0.35)
    parser.add_argument(
        '--min-cam-fps',
        type=float,
        default=15.0,
        help='Ngưỡng FPS tối thiểu cho cảnh báo LOW_FPS (Hz); đặt 0 để tắt kiểm tra LOW_FPS.',
    )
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
                    elif parse_home_command(line):
                        print('Đang ghi — dừng ghi trước khi dùng lệnh "home" (hoặc gõ "f off" để ngắt bám / hủy về home).')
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
            elif parse_home_command(line):
                node.go_home()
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
