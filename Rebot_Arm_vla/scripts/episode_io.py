"""Shared HDF5 schema, image decoding, and verification helpers for B601-RS VLA data."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import h5py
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
MAX_SYNC_SKEW_WARN_MS = 100.0
_EPISODE_RE = re.compile(r'^episode_(\d+)\.hdf5$')


def parse_resize(spec: str | None) -> tuple[int, int] | None:
    """Parse optional 'WxH' resize string into (width, height)."""
    if not spec or not spec.strip():
        return None
    parts = spec.lower().split('x')
    if len(parts) != 2:
        raise ValueError(f'Định dạng --resize không hợp lệ: {spec!r} (cần dạng WxH, ví dụ 320x240)')
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError(f'Kích thước --resize phải dương: {spec!r}')
    return width, height


def parse_named_topics(spec: str | None) -> list[tuple[str, str]]:
    """Parse 'name:/topic,name2:/topic2' into validated (name, topic) pairs."""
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


def image_msg_to_rgb(msg: Any, resize: tuple[int, int] | None = None) -> np.ndarray:
    """Decode sensor_msgs/Image to contiguous uint8 RGB (H, W, 3) without cv_bridge."""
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
        rgb = np.ascontiguousarray(image)
    elif encoding == 'bgr8':
        rgb = np.ascontiguousarray(image[:, :, ::-1])
    elif encoding == 'rgba8':
        rgb = np.ascontiguousarray(image[:, :, :3])
    else:  # bgra8
        rgb = np.ascontiguousarray(image[:, :, 2::-1])
    if resize is not None and (rgb.shape[1], rgb.shape[0]) != resize:
        import cv2

        rgb = np.ascontiguousarray(cv2.resize(rgb, resize, interpolation=cv2.INTER_AREA))
    return rgb


def next_episode_index(output_dir: Path) -> int:
    """Return the next unused episode index in output_dir."""
    if not output_dir.exists():
        return 0
    indices = []
    for child in output_dir.iterdir():
        match = _EPISODE_RE.match(child.name)
        if match:
            indices.append(int(match.group(1)))
    return max(indices, default=-1) + 1


def save_episode_hdf5(
    path: Path,
    samples: list[dict[str, Any]],
    metadata: dict[str, Any],
    backgrounds: dict[str, np.ndarray] | None = None,
    compression: str | None = 'lzf',
) -> Path:
    """Atomically write a recorded B601-RS episode to HDF5."""
    if not samples:
        raise ValueError('Cannot save an empty episode')
    if compression == 'none':
        compression = None
    if compression not in (None, 'lzf', 'gzip'):
        raise ValueError(f'Unsupported compression: {compression!r}')

    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite existing episode: {path}')

    camera_names = list(metadata.get('camera_names', sorted(samples[0].get('images', {}))))
    tactile_names = list(metadata.get('tactile_names', sorted(samples[0].get('tactile', {}))))

    t0 = float(samples[0]['time'])
    timestamps = np.asarray([float(s['time']) - t0 for s in samples], dtype=np.float64)
    qpos = np.asarray([s['qpos'] for s in samples], dtype=np.float32)
    qvel = np.asarray([s['qvel'] for s in samples], dtype=np.float32)
    action = np.asarray([s['action'] for s in samples], dtype=np.float32)
    action_is_hold = np.asarray([s['action_is_hold'] for s in samples], dtype=bool)
    skews = [float(s.get('sync_skew_ms', 0.0)) for s in samples]
    duration = float(timestamps[-1]) if len(timestamps) > 1 else 0.0
    actual_fps = float((len(samples) - 1) / duration) if duration > 0 else 0.0

    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with h5py.File(tmp_path, 'w') as root:
            root.attrs['sim'] = False
            root.attrs['task'] = str(metadata.get('task', ''))
            root.attrs['language_instruction'] = str(metadata.get('language_instruction', ''))
            root.attrs['fps'] = float(metadata.get('fps', 0.0))
            root.attrs['actual_fps'] = actual_fps
            root.attrs['teleop_mode'] = str(metadata.get('teleop_mode', ''))
            root.attrs['joint_names'] = np.asarray(
                list(metadata.get('joint_names', JOINT_NAMES)), dtype=h5py.string_dtype('utf-8')
            )
            root.attrs['camera_names'] = np.asarray(camera_names, dtype=h5py.string_dtype('utf-8'))
            root.attrs['tactile_names'] = np.asarray(tactile_names, dtype=h5py.string_dtype('utf-8'))
            root.attrs['created_at'] = str(
                metadata.get('created_at', datetime.now(timezone.utc).isoformat())
            )
            skew_arr = np.asarray(skews, dtype=np.float64)
            root.attrs['max_sync_skew_ms'] = float(np.max(skew_arr)) if skew_arr.size else 0.0
            root.attrs['dropped_ticks'] = int(metadata.get('dropped_ticks', 0))

            root.create_dataset('timestamps', data=timestamps)
            root.create_dataset('action', data=action)
            root.create_dataset('action_is_hold', data=action_is_hold)

            obs = root.create_group('observations')
            obs.create_dataset('qpos', data=qpos)
            obs.create_dataset('qvel', data=qvel)

            images_grp = obs.create_group('images')
            for name in camera_names:
                frames = np.asarray([s['images'][name] for s in samples], dtype=np.uint8)
                chunks = (1, *frames.shape[1:])
                images_grp.create_dataset(
                    name, data=frames, chunks=chunks, compression=compression
                )

            if tactile_names:
                tactile_grp = obs.create_group('tactile')
                for name in tactile_names:
                    frames = np.asarray([s['tactile'][name] for s in samples], dtype=np.uint8)
                    chunks = (1, *frames.shape[1:])
                    tactile_grp.create_dataset(
                        name, data=frames, chunks=chunks, compression=compression
                    )
                    if backgrounds and name in backgrounds:
                        bg = np.asarray(backgrounds[name], dtype=np.uint8)
                        tactile_grp.create_dataset(f'bg_{name}', data=bg)

            root.flush()
        with tmp_path.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def _analyze_video_dataset(ds: h5py.Dataset) -> dict[str, Any]:
    count = int(ds.shape[0])
    shape = tuple(int(v) for v in ds.shape)
    if count == 0:
        return {'shape': shape, 'dtype': str(ds.dtype), 'mean_brightness': 0.0, 'frozen_ratio': 0.0}
    prev = np.asarray(ds[0])
    brightness_sum = float(prev.mean())
    identical = 0
    for idx in range(1, count):
        curr = np.asarray(ds[idx])
        brightness_sum += float(curr.mean())
        if np.array_equal(curr, prev):
            identical += 1
        prev = curr
    frozen_ratio = float(identical / (count - 1)) if count > 1 else 0.0
    return {
        'shape': shape,
        'dtype': str(ds.dtype),
        'mean_brightness': brightness_sum / count,
        'frozen_ratio': frozen_ratio,
    }


def inspect_hdf5(path: Path, max_sync_skew_ms: float = MAX_SYNC_SKEW_WARN_MS) -> dict[str, Any]:
    """Validate an episode HDF5 file and return structured diagnostics."""
    path = Path(path).expanduser()
    issues: list[str] = []
    with h5py.File(path, 'r') as root:
        attrs = {}
        for key, value in root.attrs.items():
            if isinstance(value, np.ndarray):
                attrs[key] = [
                    v.decode('utf-8')
                    if isinstance(v, (bytes, np.bytes_))
                    else (v.item() if isinstance(v, np.generic) else v)
                    for v in value
                ]
            elif isinstance(value, (bytes, np.bytes_)):
                attrs[key] = value.decode('utf-8')
            elif isinstance(value, np.generic):
                attrs[key] = value.item()
            else:
                attrs[key] = value

        timestamps = np.asarray(root['timestamps'])
        action = np.asarray(root['action'])
        qpos = np.asarray(root['observations/qpos'])
        qvel = np.asarray(root['observations/qvel'])
        hold = np.asarray(root['action_is_hold']) if 'action_is_hold' in root else None

        num_frames = int(action.shape[0])
        duration_s = float(timestamps[-1] - timestamps[0]) if num_frames > 1 else 0.0
        has_non_finite = bool(
            not np.isfinite(timestamps).all()
            or not np.isfinite(action).all()
            or not np.isfinite(qpos).all()
            or not np.isfinite(qvel).all()
        )
        if has_non_finite:
            issues.append('Phát hiện giá trị NaN/Inf trong timestamps/action/qpos/qvel.')
        if num_frames > 1 and np.any(np.diff(timestamps) <= 0):
            issues.append('timestamps không tăng đơn điệu.')

        if 'dropped_ticks' in attrs:
            raw_dropped = attrs['dropped_ticks']
            if isinstance(raw_dropped, (bool, np.bool_)):
                issues.append(f'Giá trị dropped_ticks không hợp lệ ({raw_dropped!r}).')
            elif isinstance(raw_dropped, (int, np.integer)):
                dropped_ticks = int(raw_dropped)
                if dropped_ticks < 0:
                    issues.append(f'Giá trị dropped_ticks âm không hợp lệ ({dropped_ticks}).')
                elif dropped_ticks > 0:
                    issues.append(
                        f'Có {dropped_ticks} tick bị drop khi ghi (mất/trễ stream — không nên dùng để train).'
                    )
            elif isinstance(raw_dropped, (float, np.floating)):
                dropped_float = float(raw_dropped)
                if not np.isfinite(dropped_float):
                    issues.append(f'Giá trị dropped_ticks không hữu hạn ({raw_dropped!r}).')
                elif not dropped_float.is_integer():
                    issues.append(f'Giá trị dropped_ticks không phải số nguyên ({raw_dropped!r}).')
                elif dropped_float < 0:
                    issues.append(f'Giá trị dropped_ticks âm không hợp lệ ({int(dropped_float)}).')
                elif dropped_float > 0:
                    issues.append(
                        f'Có {int(dropped_float)} tick bị drop khi ghi (mất/trễ stream — không nên dùng để train).'
                    )
            else:
                issues.append(f'Giá trị dropped_ticks không hợp lệ ({raw_dropped!r}).')

        if 'max_sync_skew_ms' in attrs:
            raw_skew = attrs['max_sync_skew_ms']
            if isinstance(raw_skew, (bool, np.bool_)) or not isinstance(
                raw_skew, (int, float, np.integer, np.floating)
            ):
                issues.append(f'Giá trị max_sync_skew_ms không hợp lệ ({raw_skew!r}).')
            else:
                sync_skew_ms = float(raw_skew)
                if not np.isfinite(sync_skew_ms):
                    issues.append(f'Độ lệch đồng bộ tối đa không hữu hạn ({sync_skew_ms}).')
                elif sync_skew_ms < 0.0:
                    issues.append(
                        f'Độ lệch đồng bộ tối đa âm không hợp lệ ({sync_skew_ms:.1f} ms).'
                    )
                elif sync_skew_ms > max_sync_skew_ms:
                    issues.append(
                        f'Độ lệch đồng bộ tối đa quá cao ({sync_skew_ms:.1f} ms > {max_sync_skew_ms:.1f} ms).'
                    )

        action_span = np.ptp(action, axis=0) if num_frames > 0 else np.zeros(7)
        if num_frames > 1 and float(np.max(action_span)) < 1e-4:
            issues.append('action gần như đứng yên toàn episode (không có chuyển động).')

        diff = np.abs(action - qpos)
        action_qpos_diff_max = [float(v) for v in np.max(diff, axis=0)] if num_frames > 0 else []
        hold_ratio = (
            {'arm': float(np.mean(hold[:, 0])), 'gripper': float(np.mean(hold[:, 1]))}
            if hold is not None and num_frames > 0
            else None
        )

        camera_stats: dict[str, Any] = {}
        if 'observations/images' in root:
            for name, ds in root['observations/images'].items():
                stats = _analyze_video_dataset(ds)
                camera_stats[name] = stats
                if stats['shape'][0] != num_frames:
                    issues.append(f'Camera {name}: số frame ({stats["shape"][0]}) != action ({num_frames}).')
                if stats['mean_brightness'] < 5.0:
                    issues.append(f'Camera {name}: ảnh quá tối (mean={stats["mean_brightness"]:.1f}).')
                if num_frames > 1 and stats['frozen_ratio'] > 0.5:
                    issues.append(
                        f'Camera {name}: {stats["frozen_ratio"] * 100:.1f}% frame liên tiếp giống hệt nhau (có thể đơ hình).'
                    )

        tactile_stats: dict[str, Any] = {}
        num_backgrounds = 0
        if 'observations/tactile' in root:
            for name, ds in root['observations/tactile'].items():
                if name.startswith('bg_'):
                    num_backgrounds += 1
                    continue
                stats = _analyze_video_dataset(ds)
                tactile_stats[name] = stats
                if stats['shape'][0] != num_frames:
                    issues.append(f'Tactile {name}: số frame ({stats["shape"][0]}) != action ({num_frames}).')

        return {
            'path': str(path),
            'size_mb': path.stat().st_size / (1024 * 1024),
            'num_frames': num_frames,
            'duration_s': duration_s,
            'attrs': attrs,
            'qpos_shape': tuple(int(v) for v in qpos.shape),
            'qvel_shape': tuple(int(v) for v in qvel.shape),
            'action_shape': tuple(int(v) for v in action.shape),
            'has_non_finite': has_non_finite,
            'action_qpos_diff_max': action_qpos_diff_max,
            'hold_ratio': hold_ratio,
            'camera_stats': camera_stats,
            'tactile_stats': tactile_stats,
            'num_backgrounds': num_backgrounds,
            'issues': issues,
        }
