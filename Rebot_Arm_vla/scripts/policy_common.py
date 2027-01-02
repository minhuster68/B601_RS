"""Pure-stdlib + NumPy IPC, image decoding, checkpoint, and safety helpers for VLA inference.

This module intentionally has zero imports of ``rclpy``, ``h5py``, ``torch``, or
``lerobot`` so it can be imported safely in both ROS 2 system Python and the
LeRobot conda environment.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import struct
from typing import Any, BinaryIO

import numpy as np

JOINT_NAMES = (
    'joint1',
    'joint2',
    'joint3',
    'joint4',
    'joint5',
    'joint6',
    'gripper_joint1',
)

MAX_HEADER_BYTES = 1 * 1024 * 1024
MAX_PAYLOAD_BYTES = 32 * 1024 * 1024
REQUIRED_CHECKPOINT_FILES = (
    'config.json',
    'model.safetensors',
    'policy_preprocessor.json',
    'policy_postprocessor.json',
)

_HEADER_PREFIX = struct.Struct('>I')


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_blobs_meta(header: dict[str, Any]) -> list[int]:
    blobs = header.get('blobs', [])
    if not isinstance(blobs, list):
        raise ValueError(f'Header "blobs" must be a list, got {type(blobs).__name__}')
    sizes: list[int] = []
    total = 0
    for idx, entry in enumerate(blobs):
        if not isinstance(entry, dict):
            raise ValueError(f'Blob metadata entry {idx} must be a dict')
        nbytes = entry.get('nbytes')
        if not _is_non_negative_int(nbytes):
            raise ValueError(f'Blob entry {idx} has invalid nbytes: {nbytes!r}')
        total += nbytes
        if total > MAX_PAYLOAD_BYTES:
            raise ValueError(
                f'IPC payload exceeds maximum size ({total} > {MAX_PAYLOAD_BYTES} bytes)'
            )
        sizes.append(nbytes)
    return sizes


def write_frame(
    stream: BinaryIO,
    header: dict[str, Any],
    payloads: Sequence[bytes | bytearray | memoryview] = (),
) -> None:
    """Write a length-prefixed JSON header + raw binary payload frame to ``stream``."""
    if not isinstance(header, dict):
        raise ValueError(f'IPC header must be a dict, got {type(header).__name__}')
    declared_sizes = _validate_blobs_meta(header)
    if len(declared_sizes) != len(payloads):
        raise ValueError(
            f'Header declares {len(declared_sizes)} blob(s) but {len(payloads)} payload(s) were supplied'
        )
    normalized_payloads: list[bytes | bytearray | memoryview] = []
    for idx, (expected_len, payload) in enumerate(zip(declared_sizes, payloads)):
        view = memoryview(payload).cast('B')
        if view.nbytes != expected_len:
            raise ValueError(
                f'Blob {idx} length mismatch: header declares {expected_len}, payload has {view.nbytes}'
            )
        normalized_payloads.append(view)

    header_bytes = json.dumps(header, ensure_ascii=False, allow_nan=False).encode('utf-8')
    if len(header_bytes) == 0 or len(header_bytes) > MAX_HEADER_BYTES:
        raise ValueError(
            f'IPC header size {len(header_bytes)} out of bounds (1..{MAX_HEADER_BYTES})'
        )

    stream.write(_HEADER_PREFIX.pack(len(header_bytes)))
    stream.write(header_bytes)
    for view in normalized_payloads:
        if view.nbytes:
            stream.write(view)
    stream.flush()


def _read_exact(stream: BinaryIO, nbytes: int) -> bytes:
    if nbytes == 0:
        return b''
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError(
                f'Truncated IPC frame: expected {nbytes} bytes, got {nbytes - remaining}'
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b''.join(chunks)


def read_frame(stream: BinaryIO) -> tuple[dict[str, Any], list[bytes]] | None:
    """Read one framed message from ``stream``.

    Returns ``None`` on a clean EOF before the 4-byte length prefix. Raises
    ``EOFError`` on truncated frames and ``ValueError`` on oversized or
    malformed headers / blob declarations.
    """
    prefix = stream.read(_HEADER_PREFIX.size)
    if not prefix:
        return None
    if len(prefix) < _HEADER_PREFIX.size:
        prefix += _read_exact(stream, _HEADER_PREFIX.size - len(prefix))

    (header_len,) = _HEADER_PREFIX.unpack(prefix)
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise ValueError(
            f'IPC header length {header_len} out of bounds (1..{MAX_HEADER_BYTES})'
        )

    header_bytes = _read_exact(stream, header_len)
    try:
        header = json.loads(header_bytes.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Malformed IPC JSON header: {exc}') from exc
    if not isinstance(header, dict):
        raise ValueError(f'IPC header must decode to a JSON object, got {type(header).__name__}')

    declared_sizes = _validate_blobs_meta(header)
    payloads = [_read_exact(stream, size) for size in declared_sizes]
    return header, payloads


def image_msg_to_rgb(msg: Any) -> np.ndarray:
    """Decode ``sensor_msgs/Image`` to a contiguous ``uint8`` RGB ``(H, W, 3)`` array."""
    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    encoding = str(msg.encoding).lower()
    if height <= 0 or width <= 0:
        raise ValueError(f'Invalid image dimensions: {width}x{height}')
    if encoding in ('rgb8', 'bgr8'):
        channels = 3
    elif encoding in ('rgba8', 'bgra8'):
        channels = 4
    elif encoding == 'mono8':
        channels = 1
    else:
        raise ValueError(f'Unsupported image encoding: {msg.encoding!r}')
    min_step = width * channels
    if step < min_step:
        raise ValueError(f'Invalid image step {step} < {min_step} for {width}x{height} {encoding}')
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    expected = height * step
    if raw.size < expected:
        raise ValueError(f'Truncated image buffer: got {raw.size}, expected at least {expected}')
    rows = raw[:expected].reshape((height, step))
    image = rows[:, :min_step].reshape((height, width, channels))
    if encoding == 'rgb8':
        return np.ascontiguousarray(image)
    if encoding == 'bgr8':
        return np.ascontiguousarray(image[:, :, ::-1])
    if encoding == 'rgba8':
        return np.ascontiguousarray(image[:, :, :3])
    if encoding == 'bgra8':
        return np.ascontiguousarray(image[:, :, 2::-1])
    # mono8 -> repeat across RGB channels
    return np.ascontiguousarray(np.repeat(image, 3, axis=2))


def _as_joint_vector(value: Any, name: str) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (len(JOINT_NAMES),):
        return None
    if not np.isfinite(arr).all():
        return None
    return arr


def _validate_positive_finite(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f'{name} must be finite and positive, got {value!r}')
    return fval


class SafetyController:
    """Disarm-by-default joint limit clamp, slew-rate limiter, and jump guard."""

    def __init__(
        self,
        lower: Sequence[float] | np.ndarray,
        upper: Sequence[float] | np.ndarray,
        max_arm_step_rad: float = 0.04,
        max_gripper_step_m: float = 0.005,
        max_action_jump_rad: float = 1.0,
        abort_on_large_jump: bool = False,
        max_arm_lead_rad: float = 0.15,
        max_gripper_lead_m: float = 0.015,
    ) -> None:
        lo = _as_joint_vector(lower, 'lower')
        hi = _as_joint_vector(upper, 'upper')
        if lo is None or hi is None:
            raise ValueError(f'lower and upper must be finite length-{len(JOINT_NAMES)} vectors')
        if not np.all(lo < hi):
            raise ValueError('All joint lower limits must be strictly less than upper limits')
        self.lower = lo.copy()
        self.upper = hi.copy()
        self.max_arm_step_rad = _validate_positive_finite(max_arm_step_rad, 'max_arm_step_rad')
        self.max_gripper_step_m = _validate_positive_finite(max_gripper_step_m, 'max_gripper_step_m')
        self.max_action_jump_rad = _validate_positive_finite(
            max_action_jump_rad, 'max_action_jump_rad'
        )
        self.abort_on_large_jump = bool(abort_on_large_jump)
        self.max_arm_lead_rad = _validate_positive_finite(max_arm_lead_rad, 'max_arm_lead_rad')
        self.max_gripper_lead_m = _validate_positive_finite(
            max_gripper_lead_m, 'max_gripper_lead_m'
        )
        self._max_step = np.array(
            [self.max_arm_step_rad] * 6 + [self.max_gripper_step_m], dtype=np.float64
        )
        self._max_lead = np.array(
            [self.max_arm_lead_rad] * 6 + [self.max_gripper_lead_m], dtype=np.float64
        )
        self._midpoint = 0.5 * (self.lower + self.upper)

        self.armed: bool = False
        self.smooth_q: np.ndarray | None = None
        self.last_disarm_reason: str | None = 'startup'

    def arm(self, current_qpos: Sequence[float] | np.ndarray) -> np.ndarray:
        """Arm the controller anchored at the clamped current joint position."""
        qpos = _as_joint_vector(current_qpos, 'current_qpos')
        if qpos is None:
            raise ValueError(
                f'current_qpos must be a finite length-{len(JOINT_NAMES)} vector to arm'
            )
        clamped = np.clip(qpos, self.lower, self.upper)
        self.smooth_q = clamped.copy()
        self.armed = True
        self.last_disarm_reason = None
        return self.smooth_q.copy()

    def disarm(self, reason: str) -> None:
        """Immediately disarm the controller and record the reason."""
        self.armed = False
        self.last_disarm_reason = str(reason)

    def step(
        self,
        raw_action: Sequence[float] | np.ndarray | None,
        current_qpos: Sequence[float] | np.ndarray | None,
    ) -> tuple[np.ndarray, bool, bool, dict[str, Any]]:
        """Filter ``raw_action`` and return ``(cmd_q, hold_arm, hold_gripper, info)``."""
        qpos = _as_joint_vector(current_qpos, 'current_qpos')
        if qpos is None:
            self.disarm('non_finite_qpos')
            fallback_q = (
                self.smooth_q.copy() if self.smooth_q is not None else self._midpoint.copy()
            )
            return fallback_q, True, True, {'armed': False, 'reason': self.last_disarm_reason}

        clamped_qpos = np.clip(qpos, self.lower, self.upper)
        if not self.armed:
            return clamped_qpos, True, True, {'armed': False, 'reason': self.last_disarm_reason}

        action = _as_joint_vector(raw_action, 'raw_action')
        if action is None:
            self.disarm('non_finite_action')
            return clamped_qpos, True, True, {'armed': False, 'reason': self.last_disarm_reason}

        raw_jump = float(np.max(np.abs(action[:6] - qpos[:6])))
        if self.abort_on_large_jump and raw_jump > self.max_action_jump_rad:
            self.disarm(f'large_jump:{raw_jump:.3f}rad')
            return clamped_qpos, True, True, {
                'armed': False,
                'reason': self.last_disarm_reason,
                'raw_jump_rad': raw_jump,
            }

        target = np.clip(action, self.lower, self.upper)
        clamped = bool(not np.array_equal(target, action))
        base = self.smooth_q if self.smooth_q is not None else clamped_qpos
        delta = target - base
        limited_delta = np.clip(delta, -self._max_step, self._max_step)
        rate_limited = bool(not np.array_equal(limited_delta, delta))
        next_q = base + limited_delta
        # Anti-windup: bound smooth_q relative to measured joint positions.
        lead_bounded = np.clip(next_q, clamped_qpos - self._max_lead, clamped_qpos + self._max_lead)
        lead_limited = bool(not np.array_equal(lead_bounded, next_q))
        self.smooth_q = np.clip(lead_bounded, self.lower, self.upper)
        return self.smooth_q.copy(), False, False, {
            'armed': True,
            'raw_jump_rad': raw_jump,
            'clamped': clamped,
            'rate_limited': rate_limited,
            'lead_limited': lead_limited,
        }


class AsyncActionChunkQueue:
    """Thread-external queue for async action chunks with delay-skip and linear cross-fade."""

    def __init__(self) -> None:
        self._actions: np.ndarray | None = None
        self._chunk_id: int | None = None
        self._index: int = 0
        self._cursor: int = 0

    @property
    def cursor(self) -> int:
        return self._cursor

    @property
    def chunk_id(self) -> int | None:
        return self._chunk_id

    @property
    def index(self) -> int:
        return self._index

    def clear(self) -> None:
        self._actions = None
        self._chunk_id = None
        self._index = 0
        self._cursor = 0

    def remaining(self) -> int:
        if self._actions is None:
            return 0
        return max(0, int(self._actions.shape[0]) - self._index)

    def pop(self) -> np.ndarray | None:
        if self._actions is None or self._index >= self._actions.shape[0]:
            return None
        action = self._actions[self._index].copy()
        self._index += 1
        self._cursor += 1
        return action

    def merge(
        self,
        chunk_id: int,
        new_actions: Sequence[Sequence[float]] | np.ndarray,
        *,
        real_delay: int,
        blend_steps: int = 0,
    ) -> dict[str, Any]:
        """Replace queued actions with ``new_actions`` after skipping ``real_delay`` steps."""
        if not _is_non_negative_int(real_delay):
            raise ValueError(f'real_delay must be a non-negative int, got {real_delay!r}')
        if not _is_non_negative_int(blend_steps):
            raise ValueError(f'blend_steps must be a non-negative int, got {blend_steps!r}')
        arr = np.asarray(new_actions, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != len(JOINT_NAMES):
            raise ValueError(
                f'new_actions must have shape (T>=1, {len(JOINT_NAMES)}), got {arr.shape}'
            )
        if not np.isfinite(arr).all():
            raise ValueError('new_actions contains non-finite values')

        delay_clamped = real_delay >= arr.shape[0]
        skip = min(int(real_delay), int(arr.shape[0]) - 1)
        candidate = arr[skip:].copy()

        blended_steps = 0
        if blend_steps > 0 and self._actions is not None and self._index < self._actions.shape[0]:
            old_tail = self._actions[self._index :]
            n_blend = min(int(blend_steps), int(old_tail.shape[0]), int(candidate.shape[0]))
            if n_blend > 0:
                alpha = (np.arange(1, n_blend + 1, dtype=np.float64) / (n_blend + 1.0))[:, None]
                candidate[:n_blend] = (
                    (1.0 - alpha) * old_tail[:n_blend] + alpha * candidate[:n_blend]
                )
                blended_steps = n_blend

        self._actions = candidate
        self._chunk_id = int(chunk_id)
        self._index = 0
        return {
            'skipped_steps': skip,
            'delay_clamped': delay_clamped,
            'blended_steps': blended_steps,
            'remaining': int(candidate.shape[0]),
        }


def validate_checkpoint_dir(path: str | Path) -> Path:
    """Validate an extracted local LeRobot policy checkpoint directory."""
    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        lower_name = resolved.name.lower()
        if lower_name.endswith('.tar') or '.tar.' in lower_name or lower_name.endswith('.tgz'):
            raise ValueError(
                f'Checkpoint path is a tar archive, not a directory: {resolved}. '
                f'Extract it first, e.g.: tar -xf {resolved}'
            )
        raise ValueError(f'Checkpoint path is a file, expected a directory: {resolved}')
    if not resolved.exists():
        raise ValueError(f'Checkpoint directory does not exist: {resolved}')
    if not resolved.is_dir():
        raise ValueError(f'Checkpoint path is not a directory: {resolved}')
    missing = [name for name in REQUIRED_CHECKPOINT_FILES if not (resolved / name).is_file()]
    if missing:
        raise ValueError(
            f'Checkpoint directory {resolved} is missing required file(s): {", ".join(missing)}'
        )
    return resolved
