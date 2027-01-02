#!/usr/bin/env python3
"""ROS 2 closed-loop VLA inference runner talking to isolated ``policy_worker.py``.

This script runs in ROS 2 system Python and imports only stdlib, NumPy,
``policy_common``, and (lazily when spinning the ROS node) ``rclpy`` / ROS
message packages. It never imports ``h5py``, ``torch``, or ``lerobot``.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys
import threading
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

# Ensure sibling policy_common.py is importable regardless of cwd.
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from policy_common import (  # noqa: E402
    JOINT_NAMES,
    AsyncActionChunkQueue,
    SafetyController,
    image_msg_to_rgb,
    read_frame,
    validate_checkpoint_dir,
    write_frame,
)

DEFAULT_CAMERAS = 'cam_ext:/cam_ext/color/image_raw,cam_wrist:/cam_wrist/color/image_raw'
DEFAULT_LEROBOT_PYTHON = str(Path.home() / 'miniforge3/envs/lerobot/bin/python')
DEFAULT_WORKER_SCRIPT = str(Path(__file__).resolve().parent / 'policy_worker.py')
DEFAULT_MOTORS_FILE = ''

HELP_TEXT = (
    'Phím điều khiển (VLA Policy Runner):\n'
    '  g / go     : ARM — cho phép chạy policy (reset policy + neo vị trí hiện tại)\n'
    '  h / Enter  : HOLD — ngắt ARM ngay lập tức và giữ vị trí hiện tại\n'
    '  reset      : Reset bộ đệm/temporal ensemble của policy (chỉ khi đang HOLD)\n'
    '  c / status : Xem trạng thái stream, safety, độ trễ suy luận\n'
    '  q          : Disarm, gửi lệnh HOLD cuối và thoát an toàn'
)


def parse_named_topics(spec: str | None) -> list[tuple[str, str]]:
    """Parse ``name:/topic,name2:/topic2`` into validated ``(name, topic)`` pairs."""
    if not spec or not spec.strip():
        return []
    result: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in spec.split(','):
        entry = item.strip()
        if not entry:
            continue
        if ':' not in entry:
            raise ValueError(f'Cần định dạng name:/topic, nhận được: {entry!r}')
        name, topic = (part.strip() for part in entry.split(':', 1))
        if not name or not re.fullmatch(r'[A-Za-z0-9_]+', name):
            raise ValueError(f'Tên stream không hợp lệ: {name!r}')
        if not topic or not topic.startswith('/'):
            raise ValueError(f'Tên topic cho {name!r} phải bắt đầu bằng "/": {topic!r}')
        if name in seen:
            raise ValueError(f'Trùng tên stream: {name!r}')
        seen.add(name)
        result.append((name, topic))
    return result


def parse_rename_map(spec: str | None) -> dict[str, str]:
    """Parse optional JSON dict or comma-separated ``src:dst`` observation key rename map."""
    if not spec or not spec.strip():
        return {}
    raw = spec.strip()
    if raw.startswith('{'):
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError('--rename-map JSON must be an object mapping src -> dst')
        return {str(k): str(v) for k, v in data.items()}
    mapping: dict[str, str] = {}
    for item in raw.split(','):
        entry = item.strip()
        if not entry:
            continue
        if ':' not in entry:
            raise ValueError(
                f'Invalid --rename-map entry {entry!r}; expected JSON or src:dst pairs'
            )
        src, dst = (part.strip() for part in entry.split(':', 1))
        if not src or not dst:
            raise ValueError(f'Invalid --rename-map entry {entry!r}; empty key or value')
        mapping[src] = dst
    return mapping


def reorder_joint_state(msg: Any) -> np.ndarray | None:
    """Extract ordered ``JOINT_NAMES`` positions as finite ``float64`` (7,) or ``None``."""
    names = list(msg.name)
    positions = list(msg.position)
    if len(names) != len(positions) or len(set(names)) != len(names):
        return None
    pos_map = dict(zip(names, positions))
    if any(name not in pos_map for name in JOINT_NAMES):
        return None
    qpos = np.asarray([pos_map[name] for name in JOINT_NAMES], dtype=np.float64)
    if qpos.shape != (len(JOINT_NAMES),) or not np.isfinite(qpos).all():
        return None
    return qpos


def resolve_joint_limits(
    lower_arg: Sequence[float] | None,
    upper_arg: Sequence[float] | None,
    motors_file: str = '',
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve joint ``(lower, upper)`` limits from CLI args, motors YAML, and URDF."""
    if (lower_arg is None) != (upper_arg is None):
        raise ValueError('Must specify both --lower and --upper, or neither.')
    if lower_arg is not None and upper_arg is not None:
        lo = np.asarray(lower_arg, dtype=np.float64)
        hi = np.asarray(upper_arg, dtype=np.float64)
        if lo.shape != (len(JOINT_NAMES),) or hi.shape != (len(JOINT_NAMES),):
            raise ValueError(f'--lower and --upper must each have {len(JOINT_NAMES)} values.')
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo < hi)):
            raise ValueError('--lower and --upper must be finite with lower < upper.')
        return lo, hi

    import yaml
    from ament_index_python.packages import get_package_share_directory

    hardware_share = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    description_share = Path(get_package_share_directory('rebot_arm_rs_description'))
    motors_path = (
        Path(motors_file).expanduser()
        if motors_file
        else hardware_share / 'config' / 'motors.yaml'
    )
    if not motors_path.is_file():
        raise FileNotFoundError(f'motors.yaml not found: {motors_path}')
    motors = yaml.safe_load(motors_path.read_text(encoding='utf-8'))
    builder = runpy.run_path(str(hardware_share / 'tools' / 'hardware_description.py'))
    root = ET.fromstring(builder['_build_description'](description_share, motors, True))
    controls = root.find('ros2_control')
    if controls is None:
        raise RuntimeError('Generated robot description is missing <ros2_control>.')
    lower: list[float] = []
    upper: list[float] = []
    for name in JOINT_NAMES:
        joint = controls.find(f"joint[@name='{name}']")
        if joint is None:
            raise RuntimeError(f'Joint {name!r} missing from generated robot description.')
        lo_el = joint.find("param[@name='position_min']")
        hi_el = joint.find("param[@name='position_max']")
        if lo_el is None or hi_el is None or lo_el.text is None or hi_el.text is None:
            raise RuntimeError(f'Joint {name!r} missing position_min/position_max limits.')
        lower.append(float(lo_el.text))
        upper.append(float(hi_el.text))
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)


class PolicyWorkerClient:
    """Subprocess client managing framed binary IPC with ``policy_worker.py``."""

    def __init__(
        self,
        lerobot_python: str | Path,
        worker_script: str | Path,
        *,
        stderr_prefix: str = '[worker]',
    ) -> None:
        self.lerobot_python = str(Path(lerobot_python).expanduser())
        self.worker_script = str(Path(worker_script).expanduser())
        self._stderr_prefix = stderr_prefix
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closed = False
        if not Path(self.lerobot_python).is_file():
            raise FileNotFoundError(f'LeRobot Python not found: {self.lerobot_python}')
        if not Path(self.worker_script).is_file():
            raise FileNotFoundError(f'Policy worker script not found: {self.worker_script}')

        self._proc = subprocess.Popen(
            [self.lerobot_python, self.worker_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._pump_stderr,
            name='policy-worker-stderr',
            daemon=True,
        )
        self._stderr_thread.start()

    def _pump_stderr(self) -> None:
        stderr = self._proc.stderr
        if stderr is None:
            return
        try:
            for raw_line in iter(stderr.readline, b''):
                line = raw_line.decode('utf-8', errors='replace').rstrip()
                if line:
                    print(f'{self._stderr_prefix} {line}', flush=True)
        except Exception:  # noqa: BLE001
            pass

    @property
    def returncode(self) -> int | None:
        return self._proc.poll()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _is_closed(self) -> bool:
        with self._state_lock:
            return self._closed

    def _kill_process_group(self, sig: int) -> None:
        if self._proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(self._proc.pid), sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                if sig == signal.SIGKILL:
                    self._proc.kill()
                else:
                    self._proc.terminate()
            except OSError:
                pass

    def request(
        self,
        header: dict[str, Any],
        payloads: Sequence[bytes | bytearray | memoryview] = (),
    ) -> dict[str, Any]:
        """Send one framed request and return the JSON reply header."""
        if self._is_closed():
            raise RuntimeError('Policy worker đã đóng')
        with self._lock:
            if self._is_closed():
                raise RuntimeError('Policy worker đã đóng')
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f'Policy worker exited unexpectedly (code={self._proc.returncode})'
                )
            assert self._proc.stdin is not None and self._proc.stdout is not None
            try:
                write_frame(self._proc.stdin, header, payloads)
                frame = read_frame(self._proc.stdout)
            except (BrokenPipeError, EOFError, OSError, ValueError) as exc:
                raise RuntimeError(
                    f'IPC failure with policy worker (code={self._proc.poll()}): {exc}'
                ) from exc
            if frame is None:
                raise RuntimeError(
                    f'Policy worker closed stdout unexpectedly (code={self._proc.poll()})'
                )
            reply, _ = frame
            if not reply.get('ok', False):
                raise RuntimeError(reply.get('error', 'Policy worker returned ok=False'))
            return reply

    def init(
        self,
        checkpoint: str | Path,
        *,
        device: str = 'cuda',
        use_amp: bool | None = None,
        task: str = '',
        rename_map: dict[str, str] | None = None,
        temporal_ensemble_coeff: float | None = None,
        n_action_steps: int | None = None,
        rtc_enabled: bool = False,
        rtc_execution_horizon: int = 10,
        rtc_max_guidance_weight: float = 10.0,
    ) -> dict[str, Any]:
        ckpt = validate_checkpoint_dir(checkpoint)
        req: dict[str, Any] = {
            'op': 'init',
            'checkpoint': str(ckpt),
            'device': str(device),
            'task': str(task or ''),
            'rename_map': dict(rename_map or {}),
        }
        if use_amp is not None:
            req['use_amp'] = bool(use_amp)
        if temporal_ensemble_coeff is not None:
            req['temporal_ensemble_coeff'] = float(temporal_ensemble_coeff)
        if n_action_steps is not None:
            req['n_action_steps'] = int(n_action_steps)
        if rtc_enabled:
            req['rtc_enabled'] = True
            req['rtc_execution_horizon'] = int(rtc_execution_horizon)
            req['rtc_max_guidance_weight'] = float(rtc_max_guidance_weight)
        return self.request(req)

    def predict_chunk(
        self,
        frames: Sequence[tuple[Sequence[float] | np.ndarray, dict[str, np.ndarray]]],
        *,
        task: str | None = None,
        rename_map: dict[str, str] | None = None,
        prev_chunk_id: int | None = None,
        prev_chunk_index: int = 0,
        inference_delay: int = 0,
        execution_horizon: int | None = None,
    ) -> tuple[int, np.ndarray, float, bool]:
        if not frames:
            raise ValueError('frames must be non-empty for predict_chunk')
        frames_meta: list[dict[str, Any]] = []
        blobs_meta: list[dict[str, Any]] = []
        payloads: list[memoryview] = []
        for qpos, images in frames:
            q_arr = np.asarray(qpos, dtype=np.float32).reshape(-1)
            if q_arr.shape != (len(JOINT_NAMES),) or not np.isfinite(q_arr).all():
                raise ValueError(f'Invalid qpos for predict_chunk: shape={q_arr.shape}')
            blob_count = 0
            for key, img in images.items():
                arr = np.ascontiguousarray(img, dtype=np.uint8)
                if arr.ndim != 3:
                    raise ValueError(f'Image {key!r} must be 3D (H, W, C), got shape {arr.shape}')
                h, w, c = (int(dim) for dim in arr.shape)
                view = memoryview(arr).cast('B')
                blobs_meta.append(
                    {
                        'key': str(key),
                        'height': h,
                        'width': w,
                        'channels': c,
                        'nbytes': view.nbytes,
                    }
                )
                payloads.append(view)
                blob_count += 1
            frames_meta.append(
                {
                    'qpos': [float(v) for v in q_arr],
                    'blob_count': blob_count,
                }
            )
        req: dict[str, Any] = {
            'op': 'predict_chunk',
            'frames': frames_meta,
            'blobs': blobs_meta,
            'prev_chunk_index': int(prev_chunk_index),
            'inference_delay': int(inference_delay),
        }
        if prev_chunk_id is not None:
            req['prev_chunk_id'] = int(prev_chunk_id)
        if execution_horizon is not None:
            req['execution_horizon'] = int(execution_horizon)
        if task is not None:
            req['task'] = str(task)
        if rename_map is not None:
            req['rename_map'] = dict(rename_map)
        reply = self.request(req, payloads)
        actions = np.asarray(reply['actions'], dtype=np.float64)
        if (
            actions.ndim != 2
            or actions.shape[0] < 1
            or actions.shape[1] != len(JOINT_NAMES)
            or not np.isfinite(actions).all()
        ):
            raise RuntimeError(f'Worker returned invalid actions chunk: shape={actions.shape}')
        return (
            int(reply['chunk_id']),
            actions,
            float(reply.get('infer_ms', 0.0)),
            bool(reply.get('rtc_guided', False)),
        )

    def predict(
        self,
        qpos: Sequence[float] | np.ndarray,
        images: dict[str, np.ndarray],
        *,
        task: str | None = None,
        rename_map: dict[str, str] | None = None,
    ) -> tuple[np.ndarray, float]:
        q_arr = np.asarray(qpos, dtype=np.float32).reshape(-1)
        if q_arr.shape != (len(JOINT_NAMES),) or not np.isfinite(q_arr).all():
            raise ValueError(f'Invalid qpos for predict: shape={q_arr.shape}')
        blobs_meta: list[dict[str, Any]] = []
        payloads: list[memoryview] = []
        for key, img in images.items():
            arr = np.ascontiguousarray(img, dtype=np.uint8)
            if arr.ndim != 3:
                raise ValueError(f'Image {key!r} must be 3D (H, W, C), got shape {arr.shape}')
            h, w, c = (int(dim) for dim in arr.shape)
            view = memoryview(arr).cast('B')
            blobs_meta.append(
                {
                    'key': str(key),
                    'height': h,
                    'width': w,
                    'channels': c,
                    'nbytes': view.nbytes,
                }
            )
            payloads.append(view)
        req: dict[str, Any] = {
            'op': 'predict',
            'qpos': [float(v) for v in q_arr],
            'blobs': blobs_meta,
        }
        if task is not None:
            req['task'] = str(task)
        if rename_map is not None:
            req['rename_map'] = dict(rename_map)
        reply = self.request(req, payloads)
        action = np.asarray(reply['action'], dtype=np.float64)
        if action.shape != (len(JOINT_NAMES),) or not np.isfinite(action).all():
            raise RuntimeError(f'Worker returned invalid action: {reply.get("action")!r}')
        return action, float(reply.get('infer_ms', 0.0))

    def reset(self) -> None:
        self.request({'op': 'reset'})

    def close(self, timeout_s: float = 2.0) -> int | None:
        """Gracefully shut down the worker without deadlocking if a read is hung."""
        with self._state_lock:
            already_closed = self._closed
            self._closed = True
        if already_closed:
            return self._proc.poll()

        acquired = self._lock.acquire(timeout=0.3)
        try:
            if acquired:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    try:
                        write_frame(self._proc.stdin, {'op': 'shutdown'})
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    if self._proc.stdin is not None:
                        self._proc.stdin.close()
                except (OSError, ValueError):
                    pass
                try:
                    self._proc.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    self._kill_process_group(signal.SIGTERM)
                    try:
                        self._proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self._kill_process_group(signal.SIGKILL)
                        try:
                            self._proc.wait(timeout=1.0)
                        except subprocess.TimeoutExpired:
                            pass
            else:
                # Worker is likely hung inside a blocking read_frame(); kill process group
                # immediately without waiting for self._lock so read_frame() unblocks via EOF.
                self._kill_process_group(signal.SIGTERM)
                try:
                    self._proc.wait(timeout=min(timeout_s, 1.0))
                except subprocess.TimeoutExpired:
                    self._kill_process_group(signal.SIGKILL)
                    try:
                        self._proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
                try:
                    if self._proc.stdin is not None:
                        self._proc.stdin.close()
                except (OSError, ValueError):
                    pass
            # If we couldn't acquire self._lock, wait briefly after kill so the blocked reader
            # can exit cleanly before closing stdout/stderr.
            if not acquired:
                if self._lock.acquire(timeout=0.5):
                    try:
                        for pipe in (self._proc.stdout, self._proc.stderr):
                            if pipe is not None:
                                try:
                                    pipe.close()
                                except (OSError, ValueError):
                                    pass
                    finally:
                        self._lock.release()
            else:
                for pipe in (self._proc.stdout, self._proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except (OSError, ValueError):
                            pass
        finally:
            if acquired:
                self._lock.release()
        self._stderr_thread.join(timeout=1.0)
        return self._proc.returncode

    def __enter__(self) -> 'PolicyWorkerClient':
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, help='Extracted LeRobot checkpoint directory.')
    parser.add_argument('--lerobot-python', default=DEFAULT_LEROBOT_PYTHON)
    parser.add_argument('--worker-script', default=DEFAULT_WORKER_SCRIPT)
    parser.add_argument('--joint-topic', default='/joint_states')
    parser.add_argument('--cameras', default=DEFAULT_CAMERAS)
    parser.add_argument('--tactile', default='')
    parser.add_argument('--image-qos', choices=('reliable', 'best_effort'), default='reliable')
    parser.add_argument('--tactile-qos', choices=('reliable', 'best_effort'), default='best_effort')
    parser.add_argument('--command-topic', default='/vla_joint_controller/commands')
    parser.add_argument('--target-topic', default='/vla/target_joint_states')
    parser.add_argument('--fps', type=float, default=20.0)
    parser.add_argument('--publish-hz', type=float, default=50.0)
    parser.add_argument('--max-stream-age-ms', type=float, default=250.0)
    parser.add_argument('--infer-timeout-s', type=float, default=0.5)
    parser.add_argument('--max-arm-step-rad', type=float, default=0.04)
    parser.add_argument('--max-gripper-step-m', type=float, default=0.005)
    parser.add_argument('--max-action-jump-rad', type=float, default=1.0)
    parser.add_argument('--abort-on-large-jump', action='store_true')
    parser.add_argument('--temporal-ensemble-coeff', type=float, default=None)
    parser.add_argument('--rtc', action='store_true', help='Enable async RTC chunk prefetching.')
    parser.add_argument('--rtc-execution-horizon', type=int, default=10)
    parser.add_argument('--rtc-max-guidance-weight', type=float, default=10.0)
    parser.add_argument(
        '--rtc-prefetch-steps',
        type=int,
        default=0,
        help='Trigger next chunk prefetch when remaining steps <= N (0 = auto from infer latency).',
    )
    parser.add_argument('--rtc-blend-steps', type=int, default=4)
    parser.add_argument('--n-action-steps', type=int, default=None)
    parser.add_argument('--task', default='')
    parser.add_argument('--rename-map', default='')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--lower', type=float, nargs=len(JOINT_NAMES), default=None)
    parser.add_argument('--upper', type=float, nargs=len(JOINT_NAMES), default=None)
    parser.add_argument('--motors-file', default=DEFAULT_MOTORS_FILE)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument(
        '--auto-preview',
        action='store_true',
        help='Automatically run inference for RViz target preview (ONLY allowed with --dry-run).',
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.auto_preview and not args.dry_run:
        raise ValueError('--auto-preview is only allowed together with --dry-run.')
    for name, value in (
        ('--fps', args.fps),
        ('--publish-hz', args.publish_hz),
        ('--max-stream-age-ms', args.max_stream_age_ms),
        ('--infer-timeout-s', args.infer_timeout_s),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f'{name} must be finite and positive, got {value!r}')
    if args.temporal_ensemble_coeff is not None and (
        not math.isfinite(args.temporal_ensemble_coeff) or args.temporal_ensemble_coeff < 0.0
    ):
        raise ValueError('--temporal-ensemble-coeff must be finite and >= 0.')
    if args.rtc and args.temporal_ensemble_coeff is not None:
        raise ValueError('--rtc cannot be combined with --temporal-ensemble-coeff.')
    if args.rtc_execution_horizon < 1:
        raise ValueError('--rtc-execution-horizon must be a positive integer.')
    if not math.isfinite(args.rtc_max_guidance_weight) or args.rtc_max_guidance_weight <= 0.0:
        raise ValueError('--rtc-max-guidance-weight must be finite and > 0.')
    if args.rtc_prefetch_steps < 0:
        raise ValueError('--rtc-prefetch-steps must be >= 0.')
    if args.rtc_blend_steps < 0:
        raise ValueError('--rtc-blend-steps must be >= 0.')
    if args.n_action_steps is not None and args.n_action_steps <= 0:
        raise ValueError('--n-action-steps must be a positive integer.')
    validate_checkpoint_dir(args.checkpoint)


def _create_runner_node_class(
    node_cls: Any,
    qos_profile_cls: Any,
    reliability_policy_cls: Any,
    durability_policy_cls: Any,
    time_cls: Any,
    image_msg_cls: Any,
    joint_state_msg_cls: Any,
    teleop_cmd_msg_cls: Any,
    set_bool_srv_cls: Any,
) -> Any:
    """Create the ``PolicyRunnerNode`` class bound to the provided ROS types."""

    def _reliability(mode: str) -> Any:
        return (
            reliability_policy_cls.RELIABLE
            if mode == 'reliable'
            else reliability_policy_cls.BEST_EFFORT
        )

    class PolicyRunnerNode(node_cls):
        def __init__(
            self,
            args: argparse.Namespace,
            worker: Any,
            safety: SafetyController,
            cameras: list[tuple[str, str]],
            tactile: list[tuple[str, str]],
            rename_map: dict[str, str],
            init_info: dict[str, Any] | None = None,
        ) -> None:
            super().__init__('b601_policy_runner')
            self.args = args
            self.worker = worker
            self.safety = safety
            self.cameras = cameras
            self.tactile = tactile
            self.max_stream_age_s = args.max_stream_age_ms / 1000.0
            self.rename_map = rename_map

            info = init_info or {}
            self.rtc_enabled = bool(getattr(args, 'rtc', False))
            self.rtc_guided = bool(info.get('rtc_guided', False))
            self.n_obs_steps = max(1, int(info.get('n_obs_steps', 1) or 1))
            self.rtc_execution_horizon = int(getattr(args, 'rtc_execution_horizon', 10))
            self.rtc_prefetch_steps = int(getattr(args, 'rtc_prefetch_steps', 0))
            self.rtc_blend_steps = int(getattr(args, 'rtc_blend_steps', 4))
            self.chunk_queue = AsyncActionChunkQueue()
            self.obs_history: deque[tuple[np.ndarray, dict[str, np.ndarray]]] = deque(
                maxlen=self.n_obs_steps
            )
            self.rtc_last_delay_steps = 0
            self.rtc_last_skipped_steps = 0
            self.rtc_last_blended_steps = 0
            self.rtc_last_delay_clamped = False
            self.rtc_chunk_count = 0
            self.rtc_underrun_count = 0
            self._rtc_est_infer_ms: float | None = None

            self.lock = threading.Lock()
            self._pub_lock = threading.Lock()
            self.latest_images: dict[str, tuple[np.ndarray, float]] = {}
            self.latest_tactile: dict[str, tuple[np.ndarray, float]] = {}
            self.latest_qpos: tuple[np.ndarray, float] | None = None
            self.latest_cmd: tuple[np.ndarray, bool, bool] | None = None
            self.last_infer_ms: float | None = None
            self.last_raw_jump_rad: float | None = None
            self.last_error: str | None = None
            self.pred_count = 0
            self.infer_inflight = False
            self.infer_started_at = 0.0
            self._stopping = False
            self._destroyed = False
            self._arm_epoch = 0
            self._arming_in_progress = False

            image_qos = qos_profile_cls(
                depth=2,
                reliability=_reliability(args.image_qos),
                durability=durability_policy_cls.VOLATILE,
            )
            tactile_qos = qos_profile_cls(
                depth=2,
                reliability=_reliability(args.tactile_qos),
                durability=durability_policy_cls.VOLATILE,
            )
            state_qos = qos_profile_cls(
                depth=2,
                reliability=reliability_policy_cls.BEST_EFFORT,
                durability=durability_policy_cls.VOLATILE,
            )
            cmd_qos = qos_profile_cls(
                depth=1,
                reliability=reliability_policy_cls.RELIABLE,
                durability=durability_policy_cls.VOLATILE,
            )

            for name, topic in self.cameras:
                self.create_subscription(
                    image_msg_cls,
                    topic,
                    self._make_image_cb(self.latest_images, name),
                    image_qos,
                )
            for name, topic in self.tactile:
                self.create_subscription(
                    image_msg_cls,
                    topic,
                    self._make_image_cb(self.latest_tactile, name),
                    tactile_qos,
                )
            self.create_subscription(
                joint_state_msg_cls, args.joint_topic, self._on_joints, state_qos
            )

            self.cmd_pub = (
                None
                if args.dry_run
                else self.create_publisher(teleop_cmd_msg_cls, args.command_topic, cmd_qos)
            )
            self.target_pub = self.create_publisher(joint_state_msg_cls, args.target_topic, 10)
            self.create_service(set_bool_srv_cls, '~/set_armed', self._on_set_armed)
            self.create_timer(1.0 / args.publish_hz, self._on_publish_timer)
            self.create_timer(1.0 / args.fps, self._on_infer_timer)

        def _make_image_cb(self, store: dict[str, tuple[np.ndarray, float]], name: str):
            def _cb(msg: Any) -> None:
                try:
                    rgb = image_msg_to_rgb(msg)
                except ValueError as exc:
                    self.get_logger().warning(
                        f'Bỏ qua frame lỗi từ {name}: {exc}', throttle_duration_sec=2.0
                    )
                    return
                with self.lock:
                    store[name] = (rgb, time.monotonic())

            return _cb

        def _on_joints(self, msg: Any) -> None:
            qpos = reorder_joint_state(msg)
            if qpos is None:
                return
            stamp = msg.header.stamp
            if stamp.sec != 0 or stamp.nanosec != 0:
                age_s = (self.get_clock().now() - time_cls.from_msg(stamp)).nanoseconds * 1e-9
                if age_s < -0.05 or age_s > self.max_stream_age_s:
                    self.get_logger().warning(
                        f'Bỏ qua /joint_states stamp bất thường/cũ (age={age_s * 1000:.0f} ms)',
                        throttle_duration_sec=2.0,
                    )
                    return
            with self.lock:
                self.latest_qpos = (qpos, time.monotonic())

        def _stale_streams_locked(self, now: float) -> list[str]:
            issues: list[str] = []
            for name, _ in self.cameras:
                entry = self.latest_images.get(name)
                if entry is None:
                    issues.append(f'{name}=chưa nhận')
                elif now - entry[1] > self.max_stream_age_s:
                    issues.append(f'{name}=trễ {(now - entry[1]) * 1000:.0f} ms')
            for name, _ in self.tactile:
                entry = self.latest_tactile.get(name)
                if entry is None:
                    issues.append(f'{name}=chưa nhận')
                elif now - entry[1] > self.max_stream_age_s:
                    issues.append(f'{name}=trễ {(now - entry[1]) * 1000:.0f} ms')
            if self.latest_qpos is None:
                issues.append('joint_states=chưa nhận')
            elif now - self.latest_qpos[1] > self.max_stream_age_s:
                issues.append(f'joint_states=trễ {(now - self.latest_qpos[1]) * 1000:.0f} ms')
            return issues

        def _hold_q_locked(self) -> np.ndarray:
            if self.latest_qpos is not None:
                return np.clip(self.latest_qpos[0], self.safety.lower, self.safety.upper)
            if self.safety.smooth_q is not None:
                return self.safety.smooth_q.copy()
            return 0.5 * (self.safety.lower + self.safety.upper)

        def _publish_command_unlocked(
            self, q: np.ndarray, hold_arm: bool, hold_gripper: bool
        ) -> None:
            if self.cmd_pub is None or self._destroyed:
                return
            msg = teleop_cmd_msg_cls()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.joint_names = list(JOINT_NAMES)
            clamped = np.clip(np.asarray(q, dtype=np.float64), self.safety.lower, self.safety.upper)
            msg.positions = [float(v) for v in clamped]
            msg.hold_arm = bool(hold_arm)
            msg.hold_gripper = bool(hold_gripper)
            try:
                self.cmd_pub.publish(msg)
            except Exception:  # noqa: BLE001
                pass

        def _publish_command(self, q: np.ndarray, hold_arm: bool, hold_gripper: bool) -> None:
            if self.cmd_pub is None:
                return
            with self._pub_lock:
                if self._stopping or self._destroyed:
                    return
                self._publish_command_unlocked(q, hold_arm, hold_gripper)

        def _publish_target(self, q: np.ndarray) -> None:
            with self._pub_lock:
                if self._stopping or self._destroyed:
                    return
                msg = joint_state_msg_cls()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.name = list(JOINT_NAMES) + ['gripper_joint2']
                msg.position = [float(v) for v in q] + [float(q[6])]
                try:
                    self.target_pub.publish(msg)
                except Exception:  # noqa: BLE001
                    pass

        def _rtc_clear_locked(self) -> None:
            self.chunk_queue.clear()
            self.obs_history.clear()

        def _rtc_prefetch_margin_locked(self) -> int:
            if self.rtc_prefetch_steps > 0:
                return self.rtc_prefetch_steps
            if self._rtc_est_infer_ms is not None:
                est_steps = math.ceil((self._rtc_est_infer_ms / 1000.0) * self.args.fps)
                return max(4, min(20, est_steps + 3))
            return 8

        def _rtc_estimated_delay_steps_locked(self, remaining: int) -> int:
            if remaining <= 0:
                return 0
            if self._rtc_est_infer_ms is not None:
                est_steps = math.ceil((self._rtc_est_infer_ms / 1000.0) * self.args.fps)
                return max(1, min(remaining, est_steps))
            return max(1, min(remaining, 4))

        def _rtc_apply_action_locked(self, action: np.ndarray) -> np.ndarray | None:
            if self.safety.armed:
                current_q = self.latest_qpos[0]
                cmd_q, hold_arm, hold_gripper, info = self.safety.step(action, current_q)
                self.last_raw_jump_rad = info.get('raw_jump_rad')
                self.latest_cmd = (cmd_q, hold_arm, hold_gripper)
                if hold_arm and hold_gripper:
                    self._arm_epoch += 1
                    self._rtc_clear_locked()
                    print(f'[HOLD] Safety đã ngắt ARM: {info.get("reason")}', flush=True)
                    return None
                return cmd_q
            if self.args.dry_run and self.args.auto_preview and np.isfinite(action).all():
                return np.clip(action, self.safety.lower, self.safety.upper)
            return None

        def _disarm_locked(self, reason: str, *, log: bool = True) -> None:
            was_armed = self.safety.armed
            self.safety.disarm(reason)
            self._arm_epoch += 1
            if self.rtc_enabled:
                self._rtc_clear_locked()
            self.latest_cmd = (self._hold_q_locked(), True, True)
            if log and was_armed:
                print(f'[HOLD] Đã ngắt ARM (lý do: {reason})', flush=True)

        def set_armed(self, enable: bool, reason: str = 'user') -> tuple[bool, str]:
            if not enable:
                with self.lock:
                    self._disarm_locked(reason, log=False)
                return True, f'HOLD ({reason})'

            with self.lock:
                if self._stopping:
                    return False, 'Đang dừng policy runner.'
                if self._arming_in_progress:
                    return False, 'Đang thực hiện ARM, vui lòng chờ.'
                if self.infer_inflight:
                    return False, 'Worker đang bận/treo — thử lại sau khi HOLD ổn định'
                if not self.worker.is_alive():
                    return False, 'Policy worker đã thoát — không thể ARM'
                now = time.monotonic()
                issues = self._stale_streams_locked(now)
                if issues:
                    return False, 'Không thể ARM — stream thiếu/trễ: ' + ', '.join(issues)
                epoch_before = self._arm_epoch
                self._arming_in_progress = True

            # Reset policy before arming so old action queue / temporal state cannot jump.
            try:
                self.worker.reset()
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self._arming_in_progress = False
                    self._disarm_locked(f'reset_error:{exc}', log=False)
                return False, f'Lỗi reset policy: {exc}'

            with self.lock:
                self._arming_in_progress = False
                if self._stopping or self._arm_epoch != epoch_before:
                    return False, 'Đã hủy bật chạy do lệnh HOLD/thoát trong lúc reset'
                if not self.worker.is_alive():
                    self._disarm_locked('worker_exited', log=False)
                    return False, 'Policy worker đã thoát trong lúc reset'
                now = time.monotonic()
                issues = self._stale_streams_locked(now)
                if issues:
                    return False, 'Stream trở nên trễ khi ARM: ' + ', '.join(issues)
                anchor = self.safety.arm(self.latest_qpos[0])
                self._arm_epoch += 1
                if self.rtc_enabled:
                    self._rtc_clear_locked()
                self.last_error = None
                self.latest_cmd = (anchor, True, True)
                mode_label = 'DRY-RUN preview' if self.args.dry_run else 'LIVE control'
                return True, f'ĐÃ ARM ({mode_label}), neo q={np.round(anchor, 3).tolist()}'

        def reset_policy(self) -> tuple[bool, str]:
            with self.lock:
                if self.safety.armed or self._arming_in_progress:
                    return False, 'Không thể reset khi đang ARM. Nhấn h / Enter để HOLD trước.'
                if self.infer_inflight:
                    return False, 'Worker đang bận/treo — thử lại sau khi HOLD ổn định'
            try:
                self.worker.reset()
            except Exception as exc:  # noqa: BLE001
                return False, f'Lỗi reset policy: {exc}'
            if self.rtc_enabled:
                with self.lock:
                    self._rtc_clear_locked()
            return True, 'Đã reset bộ đệm policy.'

        def _on_set_armed(self, request: Any, response: Any):
            ok, msg = self.set_armed(
                bool(request.data), reason='service_arm' if request.data else 'service_disarm'
            )
            response.success = ok
            response.message = msg
            print(f'[Service ~/set_armed={request.data}] {msg}', flush=True)
            return response

        def _on_publish_timer(self) -> None:
            if self.cmd_pub is None:
                return
            with self.lock:
                if self._stopping:
                    return
                now = time.monotonic()
                if self.safety.armed:
                    if not self.worker.is_alive():
                        self._disarm_locked('worker_exited')
                    else:
                        issues = self._stale_streams_locked(now)
                        if issues:
                            self._disarm_locked('stream_stale:' + ','.join(issues))
                        elif (
                            self.infer_inflight
                            and (now - self.infer_started_at) > self.args.infer_timeout_s
                        ):
                            self._disarm_locked(
                                f'infer_timeout:{(now - self.infer_started_at):.2f}s'
                            )
                if self.safety.armed and self.latest_cmd is not None:
                    q, hold_arm, hold_gripper = self.latest_cmd
                else:
                    q, hold_arm, hold_gripper = self._hold_q_locked(), True, True
            self._publish_command(q, hold_arm, hold_gripper)

        def _on_infer_timer(self) -> None:
            if self.rtc_enabled:
                self._on_infer_timer_rtc()
                return
            with self.lock:
                if self._stopping:
                    return
                now = time.monotonic()
                should_infer = self.safety.armed or (self.args.dry_run and self.args.auto_preview)
                if not should_infer:
                    return
                if not self.worker.is_alive():
                    if self.safety.armed:
                        self._disarm_locked('worker_exited')
                    return
                issues = self._stale_streams_locked(now)
                if issues:
                    if self.safety.armed:
                        self._disarm_locked('stream_stale:' + ','.join(issues))
                    return
                if self.infer_inflight:
                    if (
                        self.safety.armed
                        and (now - self.infer_started_at) > self.args.infer_timeout_s
                    ):
                        self._disarm_locked(
                            f'infer_timeout:{(now - self.infer_started_at):.2f}s'
                        )
                    return

                qpos_snap = self.latest_qpos[0].copy()
                images_snap: dict[str, np.ndarray] = {}
                for name, _ in self.cameras:
                    images_snap[f'observation.images.{name}'] = self.latest_images[name][0]
                for name, _ in self.tactile:
                    images_snap[f'observation.images.{name}'] = self.latest_tactile[name][0]
                self.infer_inflight = True
                self.infer_started_at = now
                epoch = self._arm_epoch

            threading.Thread(
                target=self._run_infer_once,
                args=(qpos_snap, images_snap, epoch),
                daemon=True,
            ).start()

        def _on_infer_timer_rtc(self) -> None:
            preview_q: np.ndarray | None = None
            launch_args: tuple[Any, ...] | None = None
            with self.lock:
                if self._stopping:
                    return
                now = time.monotonic()
                should_infer = self.safety.armed or (self.args.dry_run and self.args.auto_preview)
                if not should_infer:
                    return
                if not self.worker.is_alive():
                    if self.safety.armed:
                        self._disarm_locked('worker_exited')
                    return
                issues = self._stale_streams_locked(now)
                if issues:
                    if self.safety.armed:
                        self._disarm_locked('stream_stale:' + ','.join(issues))
                    return
                if (
                    self.infer_inflight
                    and self.safety.armed
                    and (now - self.infer_started_at) > self.args.infer_timeout_s
                ):
                    self._disarm_locked(
                        f'infer_timeout:{(now - self.infer_started_at):.2f}s'
                    )
                    return

                qpos_snap = self.latest_qpos[0].copy()
                images_snap: dict[str, np.ndarray] = {}
                for name, _ in self.cameras:
                    images_snap[f'observation.images.{name}'] = self.latest_images[name][0]
                for name, _ in self.tactile:
                    images_snap[f'observation.images.{name}'] = self.latest_tactile[name][0]
                self.obs_history.append((qpos_snap, images_snap))

                popped = self.chunk_queue.pop()
                if popped is not None:
                    preview_q = self._rtc_apply_action_locked(popped)
                    # Safety could disarm while applying popped action.
                    if not (self.safety.armed or (self.args.dry_run and self.args.auto_preview)):
                        return
                elif self.infer_inflight:
                    self.rtc_underrun_count += 1

                if (
                    not self.infer_inflight
                    and self.chunk_queue.remaining() <= self._rtc_prefetch_margin_locked()
                ):
                    frames_snap = list(self.obs_history)
                    cursor_at_start = self.chunk_queue.cursor
                    rem_after_pop = self.chunk_queue.remaining()
                    prev_chunk_id = self.chunk_queue.chunk_id if rem_after_pop > 0 else None
                    prev_chunk_index = self.chunk_queue.index
                    inference_delay = self._rtc_estimated_delay_steps_locked(rem_after_pop)
                    self.infer_inflight = True
                    self.infer_started_at = now
                    epoch = self._arm_epoch
                    launch_args = (
                        frames_snap,
                        epoch,
                        cursor_at_start,
                        prev_chunk_id,
                        prev_chunk_index,
                        inference_delay,
                    )

            if preview_q is not None:
                with self.lock:
                    stopping = self._stopping
                if not stopping:
                    self._publish_target(preview_q)

            if launch_args is not None:
                threading.Thread(
                    target=self._run_chunk_infer_once,
                    args=launch_args,
                    daemon=True,
                ).start()

        def _run_chunk_infer_once(
            self,
            frames_snap: list[tuple[np.ndarray, dict[str, np.ndarray]]],
            epoch: int,
            cursor_at_start: int,
            prev_chunk_id: int | None,
            prev_chunk_index: int,
            inference_delay: int,
        ) -> None:
            try:
                chunk_id, actions, infer_ms, _rtc_guided = self.worker.predict_chunk(
                    frames_snap,
                    prev_chunk_id=prev_chunk_id,
                    prev_chunk_index=prev_chunk_index,
                    inference_delay=inference_delay,
                    execution_horizon=self.rtc_execution_horizon,
                )
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self.infer_inflight = False
                    self.last_error = str(exc)
                    if self.safety.armed:
                        reason = (
                            'worker_exited'
                            if not self.worker.is_alive()
                            else f'worker_error:{exc}'
                        )
                        self._disarm_locked(reason)
                print(f'[LỖI WORKER] {exc}', flush=True)
                return

            preview_q: np.ndarray | None = None
            with self.lock:
                self.infer_inflight = False
                self.last_infer_ms = infer_ms
                self._rtc_est_infer_ms = (
                    infer_ms
                    if self._rtc_est_infer_ms is None
                    else (0.5 * self._rtc_est_infer_ms + 0.5 * infer_ms)
                )
                self.pred_count += 1
                self.rtc_chunk_count += 1
                if not self._stopping:
                    now = time.monotonic()
                    issues = self._stale_streams_locked(now)
                    active_ok = (
                        self.safety.armed
                        or (
                            self.args.dry_run
                            and self.args.auto_preview
                            and not self.safety.armed
                        )
                    )
                    if active_ok and epoch == self._arm_epoch:
                        if self.safety.armed and not self.worker.is_alive():
                            self._disarm_locked('worker_exited')
                        elif issues:
                            if self.safety.armed:
                                self._disarm_locked('stream_stale:' + ','.join(issues))
                        else:
                            real_delay = max(0, self.chunk_queue.cursor - cursor_at_start)
                            was_empty = self.chunk_queue.remaining() == 0
                            merge_info = self.chunk_queue.merge(
                                chunk_id,
                                actions,
                                real_delay=real_delay,
                                blend_steps=self.rtc_blend_steps,
                            )
                            self.rtc_last_delay_steps = real_delay
                            self.rtc_last_skipped_steps = merge_info['skipped_steps']
                            self.rtc_last_blended_steps = merge_info['blended_steps']
                            self.rtc_last_delay_clamped = bool(merge_info['delay_clamped'])
                            if was_empty:
                                popped = self.chunk_queue.pop()
                                if popped is not None:
                                    preview_q = self._rtc_apply_action_locked(popped)

            if preview_q is not None:
                with self.lock:
                    stopping = self._stopping
                if not stopping:
                    self._publish_target(preview_q)

        def _run_infer_once(
            self,
            qpos_snap: np.ndarray,
            images_snap: dict[str, np.ndarray],
            epoch: int,
        ) -> None:
            try:
                action, infer_ms = self.worker.predict(qpos_snap, images_snap)
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self.infer_inflight = False
                    self.last_error = str(exc)
                    if self.safety.armed:
                        reason = 'worker_exited' if not self.worker.is_alive() else f'worker_error:{exc}'
                        self._disarm_locked(reason)
                print(f'[LỖI WORKER] {exc}', flush=True)
                return

            preview_q: np.ndarray | None = None
            with self.lock:
                self.infer_inflight = False
                self.last_infer_ms = infer_ms
                self.pred_count += 1
                if not self._stopping:
                    now = time.monotonic()
                    issues = self._stale_streams_locked(now)
                    if self.safety.armed and epoch == self._arm_epoch:
                        if not self.worker.is_alive():
                            self._disarm_locked('worker_exited')
                        elif issues:
                            self._disarm_locked('stream_stale:' + ','.join(issues))
                        else:
                            current_q = self.latest_qpos[0]
                            cmd_q, hold_arm, hold_gripper, info = self.safety.step(
                                action, current_q
                            )
                            self.last_raw_jump_rad = info.get('raw_jump_rad')
                            self.latest_cmd = (cmd_q, hold_arm, hold_gripper)
                            if hold_arm and hold_gripper:
                                self._arm_epoch += 1
                                print(
                                    f'[HOLD] Safety đã ngắt ARM: {info.get("reason")}',
                                    flush=True,
                                )
                            else:
                                preview_q = cmd_q
                    elif (
                        self.args.dry_run
                        and self.args.auto_preview
                        and not self.safety.armed
                        and epoch == self._arm_epoch
                        and not issues
                        and np.isfinite(action).all()
                    ):
                        preview_q = np.clip(action, self.safety.lower, self.safety.upper)

            if preview_q is not None:
                with self.lock:
                    stopping = self._stopping
                if not stopping:
                    self._publish_target(preview_q)

        def publish_final_hold(self) -> None:
            with self.lock:
                self._disarm_locked('shutdown', log=False)
                q = self._hold_q_locked()
            with self._pub_lock:
                with self.lock:
                    if self._stopping:
                        return
                    self._stopping = True
                self._publish_command_unlocked(q, True, True)

        def mark_destroyed(self) -> None:
            with self._pub_lock:
                self._destroyed = True

        def print_status(self) -> None:
            with self.lock:
                now = time.monotonic()
                armed = self.safety.armed
                reason = self.safety.last_disarm_reason
                infer_ms = self.last_infer_ms
                raw_jump = self.last_raw_jump_rad
                pred_count = self.pred_count
                last_err = self.last_error
                images = dict(self.latest_images)
                tactile = dict(self.latest_tactile)
                latest_q = self.latest_qpos
                rtc_info = (
                    self.rtc_guided,
                    self.chunk_queue.remaining(),
                    self.rtc_chunk_count,
                    self.rtc_last_delay_steps,
                    self.rtc_last_skipped_steps,
                    self.rtc_last_blended_steps,
                    self.rtc_last_delay_clamped,
                    self.rtc_underrun_count,
                )
            mode = 'DRY-RUN' if self.args.dry_run else 'LIVE'
            state_str = 'ARMED' if armed else f'HOLD ({reason})'
            print(f'Trạng thái: {state_str} | Mode: {mode} | Dự đoán: {pred_count}', flush=True)
            if infer_ms is not None:
                print(
                    f'  infer_ms={infer_ms:.1f} ms | last_raw_jump={raw_jump if raw_jump is not None else "n/a"} rad',
                    flush=True,
                )
            if self.rtc_enabled:
                guided, q_rem, chunks, delay, skip, blend, clamped, underrun = rtc_info
                clamped_tag = ', clamped' if clamped else ''
                print(
                    f'  [RTC] guided={guided} | q_rem={q_rem} | chunks={chunks} | '
                    f'delay={delay} (skip={skip}, blend={blend}{clamped_tag}) | underrun={underrun}',
                    flush=True,
                )
            if last_err:
                print(f'  Lỗi gần nhất: {last_err}', flush=True)
            for label, store, specs in (
                ('cam', images, self.cameras),
                ('tac', tactile, self.tactile),
            ):
                for name, topic in specs:
                    entry = store.get(name)
                    if entry is None:
                        print(f'  [THIẾU] {label} {name:<12} ({topic})', flush=True)
                    else:
                        frame, ts = entry
                        age_ms = (now - ts) * 1000.0
                        tag = '[STALE]' if age_ms > self.args.max_stream_age_ms else '[OK]   '
                        print(
                            f'  {tag} {label} {name:<12} {frame.shape[1]}x{frame.shape[0]} | tuổi={age_ms:.0f} ms',
                            flush=True,
                        )
            if latest_q is None:
                print(f'  [THIẾU] joint_states ({self.args.joint_topic})', flush=True)
            else:
                q, ts = latest_q
                age_ms = (now - ts) * 1000.0
                tag = '[STALE]' if age_ms > self.args.max_stream_age_ms else '[OK]   '
                print(
                    f'  {tag} joint_states tuổi={age_ms:.0f} ms | q={np.round(q, 3).tolist()}',
                    flush=True,
                )

    return PolicyRunnerNode


def _run_ros(args: argparse.Namespace) -> int:
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from rebot_arm_teleop_quest.msg import TeleopCommand
    from sensor_msgs.msg import Image, JointState
    from std_srvs.srv import SetBool

    cameras = parse_named_topics(args.cameras)
    tactile = parse_named_topics(args.tactile)
    if not cameras:
        raise ValueError('At least one camera stream is required in --cameras.')
    rename_map = parse_rename_map(args.rename_map)
    lower, upper = resolve_joint_limits(args.lower, args.upper, args.motors_file)
    safety = SafetyController(
        lower=lower,
        upper=upper,
        max_arm_step_rad=args.max_arm_step_rad,
        max_gripper_step_m=args.max_gripper_step_m,
        max_action_jump_rad=args.max_action_jump_rad,
        abort_on_large_jump=args.abort_on_large_jump,
    )

    print('Đang khởi động policy worker & tải checkpoint...', flush=True)
    worker = PolicyWorkerClient(args.lerobot_python, args.worker_script)
    try:
        init_info = worker.init(
            args.checkpoint,
            device=args.device,
            use_amp=False if args.no_amp else None,
            task=args.task,
            rename_map=rename_map,
            temporal_ensemble_coeff=args.temporal_ensemble_coeff,
            n_action_steps=args.n_action_steps,
            rtc_enabled=args.rtc,
            rtc_execution_horizon=args.rtc_execution_horizon,
            rtc_max_guidance_weight=args.rtc_max_guidance_weight,
        )
    except Exception:
        worker.close()
        raise

    print(
        f'Worker sẵn sàng: type={init_info.get("policy_type")} | '
        f'device={init_info.get("device")} | '
        f'chunk={init_info.get("chunk_size")} | '
        f'n_action_steps={init_info.get("n_action_steps")} | '
        f'n_obs_steps={init_info.get("n_obs_steps", 1)} | '
        f'te={init_info.get("temporal_ensemble_coeff")} | '
        f'rtc={init_info.get("rtc_enabled", False)} (guided={init_info.get("rtc_guided", False)}) | '
        f'expected_images={init_info.get("expected_image_keys")}',
        flush=True,
    )

    PolicyRunnerNode = _create_runner_node_class(
        Node,
        QoSProfile,
        ReliabilityPolicy,
        DurabilityPolicy,
        Time,
        Image,
        JointState,
        TeleopCommand,
        SetBool,
    )

    rclpy.init()
    node = PolicyRunnerNode(args, worker, safety, cameras, tactile, rename_map, init_info=init_info)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    def _input_loop() -> None:
        print(HELP_TEXT, flush=True)
        if args.dry_run and args.auto_preview:
            print('[DRY-RUN] --auto-preview đang bật: target preview sẽ tự cập nhật khi stream sẵn sàng.', flush=True)
        while not stop_event.is_set() and rclpy.ok():
            try:
                line = input('vla> ').strip().lower()
            except EOFError:
                return
            except KeyboardInterrupt:
                stop_event.set()
                return
            if line in ('g', 'go'):
                _, msg = node.set_armed(True, reason='user_arm')
                print(msg, flush=True)
            elif line in ('', 'h', 'hold'):
                _, msg = node.set_armed(False, reason='user_hold')
                print(msg, flush=True)
            elif line == 'reset':
                _, msg = node.reset_policy()
                print(msg, flush=True)
            elif line in ('c', 'status'):
                node.print_status()
            elif line in ('q', 'quit', 'exit'):
                stop_event.set()
                return
            else:
                print('Lệnh không hợp lệ. Dùng: g / h (Enter) / reset / c / q', flush=True)

    stdin_thread: threading.Thread | None = None
    if sys.stdin.isatty():
        stdin_thread = threading.Thread(target=_input_loop, daemon=True)
        stdin_thread.start()
    else:
        print('stdin không phải TTY; dùng service ~/set_armed hoặc Ctrl+C để thoát.', flush=True)

    try:
        while not stop_event.is_set() and rclpy.ok():
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        print('\nĐang dừng policy runner (HOLD -> shutdown worker)...', flush=True)
        try:
            node.publish_final_hold()
        except Exception:  # noqa: BLE001
            pass
        worker.close()
        executor.shutdown()
        node.mark_destroyed()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    return _run_ros(args)


if __name__ == '__main__':
    raise SystemExit(main())
