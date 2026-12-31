#!/usr/bin/env python3
"""Convert B601-RS HDF5 episode recordings to LeRobot 0.7.1 MP4 dataset format.

Pure-Python/NumPy helpers (``trim_hold_slice``, ``trim_still_leading_slice``,
``build_lerobot_features``, ``scan_hdf5_episodes``) do not import ``lerobot``
so they can be unit-tested in ROS system Python. ``lerobot`` is imported lazily
inside ``convert_hdf5_to_lerobot``.

Future tactile streams under ``observations/tactile/<name>`` (listed in the
``tactile_names`` HDF5 attr) must follow the same RGB ``uint8`` ``(T, H, W, 3)``
contract as camera streams; they are mapped to ``observation.images.<name>``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import time
from typing import Any
import uuid

import h5py
import numpy as np

_EPISODE_GLOB = "episode_*.hdf5"
_RESIZE_RE = re.compile(r"^(\d+)[xX](\d+)$")
_MIN_FREE_DISK_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
_WARN_FREE_DISK_BYTES = 10 * 1024 * 1024 * 1024  # 10 GiB
_ARCHIVE_MARGIN_BYTES = 256 * 1024 * 1024  # 256 MiB


def _decode_attr_str(value: Any) -> str:
    """Decode an HDF5 scalar string/bytes attribute to ``str``."""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8")
    return str(value)


def _decode_attr_str_list(value: Any) -> list[str]:
    """Decode an HDF5 array/sequence attribute into a list of UTF-8 strings."""
    if value is None:
        return []
    if isinstance(value, (str, bytes, np.bytes_)):
        val = _decode_attr_str(value)
        return [val] if val else []
    arr = np.asarray(value)
    if arr.ndim == 0:
        val = _decode_attr_str(arr.item())
        return [val] if val else []
    return [_decode_attr_str(v) for v in arr.tolist()]


def parse_resize(spec: str | None) -> tuple[int, int] | None:
    """Parse optional ``WxH`` resize string into ``(width, height)``."""
    if not spec or not spec.strip():
        return None
    match = _RESIZE_RE.match(spec.strip())
    if not match:
        raise ValueError(f"Invalid --resize format: {spec!r} (expected WxH, e.g. 320x240)")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise ValueError(f"--resize dimensions must be positive: {spec!r}")
    return width, height


def trim_hold_slice(
    action_is_hold: np.ndarray,
    trim_leading: bool = True,
    trim_trailing: bool = True,
    keep_margin: int = 2,
) -> slice:
    """Return a contiguous ``slice(start, stop)`` trimming leading/trailing hold frames.

    Only contiguous leading and/or trailing runs where BOTH arm and gripper are
    in hold (``action_is_hold[:, 0] & action_is_hold[:, 1]``) are trimmed.
    Mid-episode hold frames are always preserved. Up to ``keep_margin`` boundary
    hold frames are kept on each trimmed side.

    Raises:
        ValueError: If ``action_is_hold`` has invalid shape, ``keep_margin < 0``,
            the array is empty, or every frame is hold.
    """
    if keep_margin < 0:
        raise ValueError(f"keep_margin must be >= 0, got {keep_margin}")

    arr = np.asarray(action_is_hold)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"action_is_hold must have shape (T, 2), got {arr.shape}"
        )

    if arr.dtype == np.bool_:
        bool_arr = arr
    elif np.issubdtype(arr.dtype, np.integer):
        if arr.size > 0 and not np.all((arr == 0) | (arr == 1)):
            raise ValueError(
                "action_is_hold integer values must be strictly in {0, 1}"
            )
        bool_arr = arr.astype(bool)
    else:
        raise ValueError(
            f"action_is_hold must have bool or {{0, 1}} integer dtype, got {arr.dtype}"
        )

    total = int(bool_arr.shape[0])
    if total == 0:
        raise ValueError("Episode is 100% hold")

    both_hold = bool_arr[:, 0] & bool_arr[:, 1]
    non_hold_indices = np.flatnonzero(~both_hold)
    if non_hold_indices.size == 0:
        raise ValueError("Episode is 100% hold")

    first_active = int(non_hold_indices[0])
    last_active = int(non_hold_indices[-1])

    start = max(0, first_active - keep_margin) if trim_leading else 0
    stop = min(total, last_active + 1 + keep_margin) if trim_trailing else total
    return slice(start, stop)


def _validate_positive_real(name: str, value: Any) -> float:
    """Validate that ``value`` is a finite positive non-bool real number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"{name} must be a finite positive real number, got {value!r}"
        )
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(
            f"{name} must be a finite positive real number, got {value!r}"
        ) from exc
    if not np.isfinite(val) or val <= 0:
        raise ValueError(
            f"{name} must be a finite positive real number, got {value!r}"
        )
    return val


def _validate_nonneg_int(name: str, value: Any) -> int:
    """Validate that ``value`` is a non-bool integer >= 0."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def trim_still_leading_slice(
    qpos: np.ndarray,
    action: np.ndarray,
    base_slice: slice | None = None,
    arm_eps: float = 0.015,
    gripper_eps: float = 0.002,
    keep_margin: int = 2,
) -> slice:
    """Return a contiguous ``slice(start, stop)`` trimming leading still frames.

    Inside ``base_slice`` (defaulting to the full episode), compares ``qpos`` and
    ``action`` against the starting pose ``q0 = qpos[start]``. When ``D == 7``,
    indices ``:6`` are checked against ``arm_eps`` and index ``6`` (gripper) is
    checked against ``gripper_eps``. For any other ``D >= 1``, all dimensions
    are checked against ``arm_eps``. Up to ``keep_margin`` leading frames before
    the first moved frame are preserved, never stepping earlier than
    ``base_slice.start``.

    Raises:
        ValueError: On invalid shapes, invalid dtypes, thresholds, ``keep_margin``,
            ``base_slice``, non-finite values in the slice, or if no motion exceeds
            thresholds.
    """
    qpos_arr = np.asarray(qpos)
    action_arr = np.asarray(action)
    for name, arr in (("qpos", qpos_arr), ("action", action_arr)):
        if not (
            np.issubdtype(arr.dtype, np.floating)
            or np.issubdtype(arr.dtype, np.integer)
        ):
            raise ValueError(
                f"{name} must have a real numeric dtype (float or int), got {arr.dtype}"
            )
    if qpos_arr.ndim != 2 or action_arr.ndim != 2:
        raise ValueError(
            f"qpos and action must be 2D arrays, got qpos={qpos_arr.shape}, action={action_arr.shape}"
        )
    if qpos_arr.shape != action_arr.shape:
        raise ValueError(
            f"qpos shape {qpos_arr.shape} != action shape {action_arr.shape}"
        )
    total, dim = int(qpos_arr.shape[0]), int(qpos_arr.shape[1])
    if total <= 0 or dim < 1:
        raise ValueError(
            f"qpos and action must have shape (T, D) with T > 0 and D >= 1, got {qpos_arr.shape}"
        )

    arm_eps_val = _validate_positive_real("arm_eps", arm_eps)
    gripper_eps_val = _validate_positive_real("gripper_eps", gripper_eps)
    margin = _validate_nonneg_int("keep_margin", keep_margin)

    base = slice(0, total) if base_slice is None else base_slice
    if not isinstance(base, slice):
        raise ValueError(f"base_slice must be a slice or None, got {type(base).__name__}")
    if base.step is not None and (
        isinstance(base.step, (bool, np.bool_)) or base.step != 1
    ):
        raise ValueError(f"base_slice.step must be None or 1, got {base.step!r}")
    if isinstance(base.start, (bool, np.bool_)) or isinstance(
        base.stop, (bool, np.bool_)
    ):
        raise ValueError(
            f"base_slice start/stop must not be bool, got start={base.start!r}, stop={base.stop!r}"
        )
    try:
        start, stop, _step = base.indices(total)
    except TypeError as exc:
        raise ValueError(f"invalid base_slice bounds: {base!r}") from exc
    if start >= stop:
        raise ValueError(
            f"base_slice resolves to an empty range: slice({start}, {stop}) for T={total}"
        )

    qpos_seg = qpos_arr[start:stop].astype(np.float64, copy=False)
    action_seg = action_arr[start:stop].astype(np.float64, copy=False)
    if not np.isfinite(qpos_seg).all():
        raise ValueError("non-finite values in qpos slice")
    if not np.isfinite(action_seg).all():
        raise ValueError("non-finite values in action slice")

    q0 = qpos_seg[0]
    if dim == 7:
        arm_moved = (
            (np.max(np.abs(qpos_seg[:, :6] - q0[:6]), axis=1) > arm_eps_val)
            | (np.max(np.abs(action_seg[:, :6] - q0[:6]), axis=1) > arm_eps_val)
        )
        grip_moved = (
            (np.abs(qpos_seg[:, 6] - q0[6]) > gripper_eps_val)
            | (np.abs(action_seg[:, 6] - q0[6]) > gripper_eps_val)
        )
        moved = arm_moved | grip_moved
    else:
        moved = (
            (np.max(np.abs(qpos_seg - q0), axis=1) > arm_eps_val)
            | (np.max(np.abs(action_seg - q0), axis=1) > arm_eps_val)
        )

    moved_indices = np.flatnonzero(moved)
    if moved_indices.size == 0:
        raise ValueError("Episode has no motion above still threshold")

    first_rel = int(moved_indices[0])
    return slice(max(start, start + first_rel - margin), stop)


def build_lerobot_features(
    joint_names: list[str],
    camera_shapes: dict[str, tuple[int, int, int]],
    use_videos: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build the LeRobot 0.7.1 feature dict for B601-RS episodes.

    Deliberately excludes ``observation.qvel`` so ``dataset_to_policy_features``
    does not emit a second ``FeatureType.STATE`` feature.
    """
    if not joint_names:
        raise ValueError("joint_names must be non-empty")
    if not camera_shapes:
        raise ValueError("camera_shapes must be non-empty")

    names = list(joint_names)
    state_shape = (len(names),)
    features: dict[str, dict[str, Any]] = {
        "observation.state": {
            "dtype": "float32",
            "shape": state_shape,
            "names": list(names),
        },
        "action": {
            "dtype": "float32",
            "shape": state_shape,
            "names": list(names),
        },
    }

    media_dtype = "video" if use_videos else "image"
    for cam_name, shape in camera_shapes.items():
        if len(shape) != 3 or any(int(dim) <= 0 for dim in shape):
            raise ValueError(
                f"Camera {cam_name!r} shape must be positive (H, W, C), got {shape!r}"
            )
        h, w, c = (int(shape[0]), int(shape[1]), int(shape[2]))
        features[f"observation.images.{cam_name}"] = {
            "dtype": media_dtype,
            "shape": (h, w, c),
            "names": ["height", "width", "channels"],
        }
    return features


def _read_episode_metadata(root: h5py.File) -> dict[str, Any]:
    """Extract and validate core schema metadata from an open HDF5 episode."""
    if "observations/qpos" not in root:
        raise ValueError("missing dataset observations/qpos")
    if "action" not in root:
        raise ValueError("missing dataset action")
    if "observations/images" not in root:
        raise ValueError("missing group observations/images")

    qpos_ds = root["observations/qpos"]
    action_ds = root["action"]
    if qpos_ds.ndim != 2 or action_ds.ndim != 2:
        raise ValueError(
            f"qpos/action must be 2D, got qpos={qpos_ds.shape}, action={action_ds.shape}"
        )
    if qpos_ds.shape != action_ds.shape:
        raise ValueError(
            f"qpos shape {qpos_ds.shape} != action shape {action_ds.shape}"
        )

    num_frames, num_joints = int(qpos_ds.shape[0]), int(qpos_ds.shape[1])
    if num_joints <= 0:
        raise ValueError(f"invalid joint dimension: {num_joints}")

    if "action_is_hold" in root:
        hold_ds = root["action_is_hold"]
        if hold_ds.ndim != 2 or hold_ds.shape != (num_frames, 2):
            raise ValueError(
                f"action_is_hold shape {hold_ds.shape} != ({num_frames}, 2)"
            )

    if "fps" not in root.attrs:
        raise ValueError("missing attr fps")
    raw_fps = root.attrs["fps"]
    if isinstance(raw_fps, (bool, np.bool_)):
        raise ValueError(f"invalid fps attr: {raw_fps!r}")
    fps = float(raw_fps)
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"invalid fps attr: {fps!r}")

    if "joint_names" in root.attrs:
        joint_names = _decode_attr_str_list(root.attrs["joint_names"])
        if len(joint_names) != num_joints:
            raise ValueError(
                f"joint_names length ({len(joint_names)}) != qpos dim ({num_joints})"
            )
    else:
        joint_names = [f"joint_{i}" for i in range(num_joints)]

    images_grp = root["observations/images"]
    available_cameras = sorted(images_grp.keys())
    if not available_cameras:
        raise ValueError("observations/images is empty")

    if "camera_names" in root.attrs:
        camera_names = [s for s in _decode_attr_str_list(root.attrs["camera_names"]) if s]
        if not camera_names:
            camera_names = available_cameras
    else:
        camera_names = available_cameras

    if len(camera_names) != len(set(camera_names)):
        raise ValueError(f"duplicate entries in camera_names: {camera_names}")

    camera_shapes: dict[str, tuple[int, int, int]] = {}
    for cam in camera_names:
        if cam not in images_grp:
            raise ValueError(f"missing camera dataset observations/images/{cam}")
        ds = images_grp[cam]
        if ds.ndim != 4 or int(ds.shape[0]) != num_frames or int(ds.shape[3]) != 3:
            raise ValueError(
                f"camera {cam} invalid shape {ds.shape} (expected ({num_frames}, H, W, 3))"
            )
        if ds.dtype != np.uint8:
            raise ValueError(f"camera {cam} dtype {ds.dtype} != uint8")
        camera_shapes[cam] = (int(ds.shape[1]), int(ds.shape[2]), int(ds.shape[3]))

    tactile_names = (
        [s for s in _decode_attr_str_list(root.attrs["tactile_names"]) if s]
        if "tactile_names" in root.attrs
        else []
    )
    if len(tactile_names) != len(set(tactile_names)):
        raise ValueError(f"duplicate entries in tactile_names: {tactile_names}")
    tactile_shapes: dict[str, tuple[int, int, int]] = {}
    if tactile_names:
        if "observations/tactile" not in root:
            raise ValueError("tactile_names is non-empty but observations/tactile is missing")
        tactile_grp = root["observations/tactile"]
        for tname in tactile_names:
            if tname not in tactile_grp:
                raise ValueError(f"missing tactile dataset observations/tactile/{tname}")
            ds = tactile_grp[tname]
            if ds.ndim != 4 or int(ds.shape[0]) != num_frames or int(ds.shape[3]) != 3:
                raise ValueError(
                    f"tactile {tname} invalid shape {ds.shape} "
                    f"(expected ({num_frames}, H, W, 3))"
                )
            if ds.dtype != np.uint8:
                raise ValueError(f"tactile {tname} dtype {ds.dtype} != uint8")
            tactile_shapes[tname] = (int(ds.shape[1]), int(ds.shape[2]), int(ds.shape[3]))

    all_stream_shapes = dict(camera_shapes)
    overlap = set(all_stream_shapes).intersection(tactile_shapes)
    if overlap:
        raise ValueError(f"camera/tactile name collision: {sorted(overlap)}")
    all_stream_shapes.update(tactile_shapes)

    return {
        "num_frames": num_frames,
        "fps": fps,
        "joint_names": joint_names,
        "camera_names": camera_names,
        "tactile_names": tactile_names,
        "stream_shapes": all_stream_shapes,
    }


def _check_numeric_attr_limit(
    root: h5py.File,
    attr_name: str,
    limit: float | int,
    require_int: bool = False,
) -> str | None:
    """Validate an optional numeric HDF5 attr against an upper limit."""
    if attr_name not in root.attrs:
        return None
    raw = root.attrs[attr_name]
    if isinstance(raw, (bool, np.bool_)) or not isinstance(
        raw, (int, float, np.integer, np.floating)
    ):
        return f"invalid {attr_name} attr: {raw!r}"
    val = float(raw)
    if not np.isfinite(val):
        return f"non-finite {attr_name} attr: {raw!r}"
    if require_int and not val.is_integer():
        return f"non-integer {attr_name} attr: {raw!r}"
    if val < 0:
        return f"negative {attr_name} attr: {val}"
    if val > float(limit):
        return f"{attr_name}={int(val) if require_int else f'{val:.2f}'} > {limit}"
    return None


def scan_hdf5_episodes(
    input_dir: Path,
    max_dropped_ticks: int | None = 0,
    max_sync_skew_ms: float | None = None,
    min_frames: int = 10,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Scan ``input_dir`` for valid ``episode_*.hdf5`` files with consistent schema.

    Returns:
        ``(valid_paths, skipped_with_reason)`` sorted by episode filename.
    """
    input_dir = Path(input_dir).expanduser()
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    candidates = sorted(input_dir.glob(_EPISODE_GLOB), key=lambda p: p.name)
    valid: list[Path] = []
    skipped: list[tuple[Path, str]] = []
    reference: dict[str, Any] | None = None

    for path in candidates:
        try:
            with h5py.File(path, "r") as root:
                if max_dropped_ticks is not None:
                    err = _check_numeric_attr_limit(
                        root, "dropped_ticks", max_dropped_ticks, require_int=True
                    )
                    if err is not None:
                        skipped.append((path, err))
                        continue

                if max_sync_skew_ms is not None:
                    err = _check_numeric_attr_limit(
                        root, "max_sync_skew_ms", max_sync_skew_ms, require_int=False
                    )
                    if err is not None:
                        skipped.append((path, err))
                        continue

                meta = _read_episode_metadata(root)

                if meta["num_frames"] < min_frames:
                    skipped.append(
                        (path, f"too few frames ({meta['num_frames']} < {min_frames})")
                    )
                    continue

                qpos = np.asarray(root["observations/qpos"])
                action = np.asarray(root["action"])
                if not np.isfinite(qpos).all():
                    skipped.append((path, "non-finite values in observations/qpos"))
                    continue
                if not np.isfinite(action).all():
                    skipped.append((path, "non-finite values in action"))
                    continue

                if reference is None:
                    reference = meta
                else:
                    if meta["joint_names"] != reference["joint_names"]:
                        skipped.append(
                            (
                                path,
                                f"joint_names mismatch ({meta['joint_names']} != "
                                f"{reference['joint_names']})",
                            )
                        )
                        continue
                    if meta["camera_names"] != reference["camera_names"]:
                        skipped.append(
                            (
                                path,
                                f"camera_names mismatch ({meta['camera_names']} != "
                                f"{reference['camera_names']})",
                            )
                        )
                        continue
                    if meta["tactile_names"] != reference["tactile_names"]:
                        skipped.append(
                            (
                                path,
                                f"tactile_names mismatch ({meta['tactile_names']} != "
                                f"{reference['tactile_names']})",
                            )
                        )
                        continue
                    if meta["stream_shapes"] != reference["stream_shapes"]:
                        skipped.append(
                            (
                                path,
                                f"image shape mismatch ({meta['stream_shapes']} != "
                                f"{reference['stream_shapes']})",
                            )
                        )
                        continue
                    if not np.isclose(
                        meta["fps"], reference["fps"], rtol=1e-3, atol=1e-3
                    ):
                        skipped.append(
                            (
                                path,
                                f"fps mismatch ({meta['fps']} != {reference['fps']})",
                            )
                        )
                        continue

                valid.append(path)
        except Exception as exc:
            skipped.append((path, f"unreadable or invalid HDF5: {exc}"))

    return valid, skipped


def _extract_task(root: h5py.File, override_task: str | None) -> str:
    """Resolve task string from CLI override or HDF5 attributes."""
    if override_task is not None:
        return override_task
    for key in ("language_instruction", "task"):
        if key in root.attrs:
            val = _decode_attr_str(root.attrs[key]).strip()
            if val:
                return val
    return ""


def _validate_output_dir(input_dir: Path, output_dir: Path) -> None:
    """Guard against dangerous ``output_dir`` targets before any write/delete."""
    home_dir = Path.home().resolve()
    if output_dir.name == "" or output_dir == Path("/"):
        raise ValueError(f"Refusing to use filesystem root as output_dir: {output_dir}")
    if output_dir == home_dir:
        raise ValueError(f"Refusing to use home directory as output_dir: {output_dir}")
    if output_dir == input_dir:
        raise ValueError(
            f"Refusing to use input_dir as output_dir: {output_dir}"
        )
    if input_dir.is_relative_to(output_dir):
        raise ValueError(
            f"Refusing to use ancestor of input_dir as output_dir: "
            f"output_dir={output_dir}, input_dir={input_dir}"
        )


def _check_disk_space(
    target_dir: Path,
    min_free_bytes: int,
    label: str,
    warn_free_bytes: int | None = None,
) -> int:
    """Check free disk space on ``target_dir``; fail if critically low."""
    free_bytes = shutil.disk_usage(target_dir).free
    if free_bytes < min_free_bytes:
        raise RuntimeError(
            f"Insufficient free disk space for {label} at {target_dir}: "
            f"{free_bytes / (1024 ** 3):.2f} GiB free, "
            f"need >= {min_free_bytes / (1024 ** 3):.2f} GiB"
        )
    if warn_free_bytes is not None and free_bytes < warn_free_bytes:
        print(
            f"[WARN] Low disk space at {target_dir}: "
            f"{free_bytes / (1024 ** 3):.2f} GiB free",
            flush=True,
        )
    return free_bytes


def _wait_for_encoder_space(dataset: Any) -> None:
    """Apply back-pressure to LeRobot 0.7.1's StreamingVideoEncoder.

    In LeRobot 0.7.1, ``StreamingVideoEncoder.feed_frame`` silently drops frames
    after a 0.1 s ``queue.Full`` timeout. Waiting while any encoder queue is
    nearly full keeps RAM bounded and prevents silent drops during offline
    conversion.
    """
    writer = getattr(dataset, "writer", None)
    enc = getattr(writer, "_streaming_encoder", None)
    if enc is None or not getattr(enc, "_episode_active", False):
        return
    frame_queues = getattr(enc, "_frame_queues", {})
    threads = getattr(enc, "_threads", {})
    while True:
        needs_wait = False
        for key, q in list(frame_queues.items()):
            thread = threads.get(key)
            if thread is not None and not thread.is_alive():
                return  # Let feed_frame surface the encoder thread error cleanly.
            if q.maxsize > 0 and q.qsize() >= max(1, q.maxsize - 1):
                needs_wait = True
                break
        if not needs_wait:
            return
        time.sleep(0.005)


def _check_encoder_dropped_frames(dataset: Any, ep_name: str) -> None:
    """Raise if StreamingVideoEncoder reported any dropped frames."""
    writer = getattr(dataset, "writer", None)
    enc = getattr(writer, "_streaming_encoder", None)
    if enc is None:
        return
    dropped = {k: v for k, v in getattr(enc, "_dropped_frames", {}).items() if v > 0}
    if dropped:
        raise RuntimeError(
            f"StreamingVideoEncoder dropped frames during {ep_name}: {dropped}"
        )


def _close_streaming_encoder_safely(dataset: Any) -> None:
    """Cancel/close any active StreamingVideoEncoder and writer resources on error."""
    writer = getattr(dataset, "writer", None)
    if writer is None:
        return
    cancel_fn = getattr(writer, "cancel_pending_videos", None)
    if callable(cancel_fn):
        try:
            cancel_fn()
        except Exception:
            pass
    enc = getattr(writer, "_streaming_encoder", None)
    if enc is not None:
        try:
            enc.close()
        except Exception:
            pass
    close_writer_fn = getattr(writer, "close_writer", None)
    if callable(close_writer_fn):
        try:
            close_writer_fn()
        except Exception:
            pass
    stop_img_fn = getattr(writer, "stop_image_writer", None)
    if callable(stop_img_fn):
        try:
            stop_img_fn()
        except Exception:
            pass


def _format_elapsed(seconds: float) -> str:
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _promote_staging_dir(staging_dir: Path, output_dir: Path, overwrite: bool) -> None:
    """Atomically move ``staging_dir`` into ``output_dir`` with backup rollback."""
    backup_dir: Path | None = None
    if output_dir.exists() or output_dir.is_symlink():
        if output_dir.is_dir() and not output_dir.is_symlink() and not any(output_dir.iterdir()):
            output_dir.rmdir()
        elif not overwrite:
            raise FileExistsError(
                f"Output path already exists: {output_dir} (pass --overwrite to replace)"
            )
        else:
            backup_dir = (
                output_dir.parent
                / f".{output_dir.name}.backup_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            )
            os.replace(output_dir, backup_dir)

    try:
        os.replace(staging_dir, output_dir)
    except BaseException:
        if backup_dir is not None and (backup_dir.exists() or backup_dir.is_symlink()):
            os.replace(backup_dir, output_dir)
        raise

    if backup_dir is not None and (backup_dir.exists() or backup_dir.is_symlink()):
        if backup_dir.is_dir() and not backup_dir.is_symlink():
            shutil.rmtree(backup_dir)
        else:
            backup_dir.unlink()


def _validate_archive_path(
    source_dir: Path,
    archive_path: Path,
    overwrite: bool = False,
) -> Path:
    """Validate target tar archive path before writing."""
    target_archive = Path(archive_path).expanduser().resolve()
    source_resolved = Path(source_dir).expanduser().resolve()
    if target_archive == source_resolved or target_archive.is_relative_to(source_resolved):
        raise ValueError(
            f"Refusing to write archive inside source directory: "
            f"archive={target_archive}, source={source_resolved}"
        )
    if target_archive.is_dir():
        raise ValueError(f"Archive path is an existing directory: {target_archive}")
    if (target_archive.exists() or target_archive.is_symlink()) and not overwrite:
        raise FileExistsError(
            f"Archive already exists: {target_archive} (pass --overwrite to replace)"
        )
    return target_archive


def _create_tar_archive(
    source_dir: Path,
    archive_path: Path,
    overwrite: bool = False,
) -> Path:
    """Atomically write an uncompressed tar archive containing ``source_dir``."""
    source_resolved = Path(source_dir).expanduser().resolve()
    target_archive = _validate_archive_path(
        source_resolved, archive_path, overwrite=overwrite
    )
    target_archive.parent.mkdir(parents=True, exist_ok=True)

    total_bytes = sum(
        p.stat().st_size for p in source_resolved.rglob("*") if p.is_file()
    )
    _check_disk_space(
        target_archive.parent,
        min_free_bytes=total_bytes + _ARCHIVE_MARGIN_BYTES,
        label=f"tar archive {target_archive.name}",
    )

    tmp_tar = (
        target_archive.parent
        / f".{target_archive.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    )
    try:
        with tarfile.open(tmp_tar, "w") as tf:
            tf.add(source_resolved, arcname=source_resolved.name)
        os.replace(tmp_tar, target_archive)
    except BaseException:
        if tmp_tar.exists() or tmp_tar.is_symlink():
            try:
                tmp_tar.unlink()
            except OSError:
                pass
        raise
    return target_archive


def convert_hdf5_to_lerobot(
    input_dir: Path,
    output_dir: Path,
    repo_id: str = "local/b601_pick_corner_bracket",
    task: str | None = None,
    robot_type: str = "b601_rs",
    use_videos: bool = True,
    vcodec: str = "h264",
    crf: int = 23,
    trim_hold: bool = True,
    keep_margin: int = 2,
    trim_still_leading: bool = False,
    still_arm_eps: float = 0.015,
    still_gripper_eps: float = 0.002,
    still_keep_margin: int = 2,
    max_dropped_ticks: int | None = 0,
    max_sync_skew_ms: float | None = None,
    min_frames: int = 10,
    resize: tuple[int, int] | None = None,
    limit: int | None = None,
    overwrite: bool = False,
    archive: bool = False,
    archive_path: Path | None = None,
    chunk_size: int = 32,
    encoder_queue_maxsize: int = 30,
) -> dict[str, Any]:
    """Convert valid B601-RS HDF5 episodes into a LeRobot 0.7.1 dataset."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if encoder_queue_maxsize <= 0:
        raise ValueError(
            f"encoder_queue_maxsize must be positive, got {encoder_queue_maxsize}"
        )
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if keep_margin < 0:
        raise ValueError(f"keep_margin must be >= 0, got {keep_margin}")
    _validate_positive_real("still_arm_eps", still_arm_eps)
    _validate_positive_real("still_gripper_eps", still_gripper_eps)
    _validate_nonneg_int("still_keep_margin", still_keep_margin)
    if max_dropped_ticks is not None and max_dropped_ticks < 0:
        max_dropped_ticks = None
    if max_sync_skew_ms is not None:
        if not np.isfinite(max_sync_skew_ms) or max_sync_skew_ms < 0:
            raise ValueError(
                f"max_sync_skew_ms must be finite and >= 0, got {max_sync_skew_ms!r}"
            )
    if resize is not None:
        rw, rh = resize
        if rw <= 0 or rh <= 0:
            raise ValueError(f"resize dimensions must be positive, got {resize}")
        if use_videos and (rw % 2 != 0 or rh % 2 != 0):
            raise ValueError(
                f"resize dimensions must be even for yuv420p video encoding, got {rw}x{rh}"
            )

    input_dir = Path(input_dir).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    _validate_output_dir(input_dir, output_dir)

    if output_dir.exists() or output_dir.is_symlink():
        if output_dir.is_file() or output_dir.is_symlink():
            if not overwrite:
                raise FileExistsError(
                    f"Output path exists and is a file: {output_dir} (pass --overwrite to replace)"
                )
        elif any(output_dir.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"Output directory is not empty: {output_dir} (pass --overwrite to replace)"
                )

    target_archive: Path | None = None
    if archive:
        raw_archive = (
            Path(archive_path)
            if archive_path is not None
            else output_dir.parent / f"{output_dir.name}.tar"
        )
        target_archive = _validate_archive_path(
            output_dir, raw_archive, overwrite=overwrite
        )

    # Validate inputs BEFORE touching any existing output_dir.
    valid_paths, skipped = scan_hdf5_episodes(
        input_dir,
        max_dropped_ticks=max_dropped_ticks,
        max_sync_skew_ms=max_sync_skew_ms,
        min_frames=min_frames,
    )
    for spath, reason in skipped:
        print(f"[SKIP] {spath.name}: {reason}", flush=True)

    if not valid_paths:
        raise RuntimeError(f"No valid HDF5 episodes found in {input_dir}")

    if limit is not None:
        valid_paths = valid_paths[:limit]

    with h5py.File(valid_paths[0], "r") as ref_root:
        ref_meta = _read_episode_metadata(ref_root)

    fps_float = float(ref_meta["fps"])
    fps_int = int(round(fps_float))
    if fps_int < 1:
        raise ValueError(f"Rounded fps must be >= 1, got {fps_int} (from {fps_float})")
    if abs(fps_float - fps_int) > 1e-2:
        print(
            f"[WARN] Non-integer fps {fps_float:.4f} rounded to {fps_int}",
            flush=True,
        )

    joint_names: list[str] = ref_meta["joint_names"]
    camera_names: list[str] = ref_meta["camera_names"]
    tactile_names: list[str] = ref_meta["tactile_names"]
    stream_shapes: dict[str, tuple[int, int, int]] = dict(ref_meta["stream_shapes"])

    if resize is not None:
        rw, rh = resize
        for key, (_h, _w, c) in list(stream_shapes.items()):
            stream_shapes[key] = (rh, rw, c)

    if use_videos:
        for key, (h, w, _c) in stream_shapes.items():
            if w % 2 != 0 or h % 2 != 0:
                raise ValueError(
                    f"Stream {key!r} has odd dimensions ({w}x{h}), "
                    "incompatible with yuv420p video encoding"
                )

    features = build_lerobot_features(joint_names, stream_shapes, use_videos=use_videos)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    _check_disk_space(
        output_dir.parent,
        min_free_bytes=_MIN_FREE_DISK_BYTES,
        warn_free_bytes=_WARN_FREE_DISK_BYTES,
        label=f"dataset conversion to {output_dir}",
    )

    # Lazy-import lerobot so pure helpers stay importable in ROS system Python.
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if resize is not None:
        import cv2
    else:
        cv2 = None

    rgb_encoder = (
        RGBEncoderConfig(vcodec=vcodec, pix_fmt="yuv420p", g=2, crf=crf)
        if use_videos
        else None
    )

    staging_dir = (
        output_dir.parent
        / f".{output_dir.name}.staging_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    )
    staging_lock = output_dir.parent / f".{staging_dir.name}.lock"

    dataset: Any = None
    start_time = time.monotonic()
    converted = 0
    total_frames_written = 0
    total_trimmed = 0
    runtime_skipped: list[tuple[Path, str]] = []
    total_candidates = len(valid_paths)
    empty_task_warned = False

    try:
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=staging_dir,
            fps=fps_int,
            features=features,
            robot_type=robot_type,
            use_videos=use_videos,
            streaming_encoding=use_videos,
            encoder_queue_maxsize=encoder_queue_maxsize,
            rgb_encoder=rgb_encoder,
        )

        for idx, ep_path in enumerate(valid_paths, start=1):
            with h5py.File(ep_path, "r") as root:
                qpos = np.asarray(root["observations/qpos"], dtype=np.float32)
                action = np.asarray(root["action"], dtype=np.float32)
                orig_frames = int(action.shape[0])

                if trim_hold and "action_is_hold" in root:
                    hold = np.asarray(root["action_is_hold"])
                    try:
                        ep_slice = trim_hold_slice(
                            hold,
                            trim_leading=True,
                            trim_trailing=True,
                            keep_margin=keep_margin,
                        )
                    except ValueError as exc:
                        reason = str(exc)
                        print(f"[SKIP] {ep_path.name}: {reason}", flush=True)
                        runtime_skipped.append((ep_path, reason))
                        continue
                else:
                    ep_slice = slice(0, orig_frames)

                if trim_still_leading:
                    try:
                        ep_slice = trim_still_leading_slice(
                            qpos,
                            action,
                            base_slice=ep_slice,
                            arm_eps=still_arm_eps,
                            gripper_eps=still_gripper_eps,
                            keep_margin=still_keep_margin,
                        )
                    except ValueError as exc:
                        reason = str(exc)
                        print(f"[SKIP] {ep_path.name}: {reason}", flush=True)
                        runtime_skipped.append((ep_path, reason))
                        continue

                kept_frames = int(ep_slice.stop - ep_slice.start)
                if kept_frames < min_frames:
                    reason = (
                        f"too few frames after trimming ({kept_frames} < {min_frames})"
                    )
                    print(f"[SKIP] {ep_path.name}: {reason}", flush=True)
                    runtime_skipped.append((ep_path, reason))
                    continue

                task_str = _extract_task(root, task)
                if task_str == "" and not empty_task_warned:
                    print(
                        f"[WARN] Resolved empty task string (e.g. {ep_path.name}); "
                        "language-conditioned policies like SmolVLA expect a non-empty task.",
                        flush=True,
                    )
                    empty_task_warned = True

                stream_datasets: list[tuple[str, h5py.Dataset]] = [
                    (f"observation.images.{name}", root["observations/images"][name])
                    for name in camera_names
                ]
                if tactile_names:
                    for name in tactile_names:
                        stream_datasets.append(
                            (f"observation.images.{name}", root["observations/tactile"][name])
                        )

                for c_start in range(ep_slice.start, ep_slice.stop, chunk_size):
                    c_end = min(c_start + chunk_size, ep_slice.stop)
                    chunks = {
                        feat_key: np.asarray(ds[c_start:c_end], dtype=np.uint8)
                        for feat_key, ds in stream_datasets
                    }
                    chunk_len = c_end - c_start
                    for offset in range(chunk_len):
                        frame_idx = c_start + offset
                        frame: dict[str, Any] = {
                            "observation.state": qpos[frame_idx],
                            "action": action[frame_idx],
                            "task": task_str,
                        }
                        for feat_key, chunk_arr in chunks.items():
                            img = chunk_arr[offset]
                            if resize is not None and (img.shape[1], img.shape[0]) != resize:
                                img = cv2.resize(
                                    img, resize, interpolation=cv2.INTER_AREA
                                )
                            frame[feat_key] = np.ascontiguousarray(img, dtype=np.uint8)

                        if use_videos:
                            _wait_for_encoder_space(dataset)
                        dataset.add_frame(frame)

                dataset.save_episode()
                if use_videos:
                    _check_encoder_dropped_frames(dataset, ep_path.name)

            trimmed = orig_frames - kept_frames
            converted += 1
            total_frames_written += kept_frames
            total_trimmed += trimmed
            elapsed = time.monotonic() - start_time
            print(
                f"[{idx}/{total_candidates}] {ep_path.name}: {orig_frames} -> {kept_frames} "
                f"frames (trimmed {trimmed} frames) | elapsed {_format_elapsed(elapsed)}",
                flush=True,
            )

        if converted == 0:
            raise RuntimeError("No episodes remained after trimming and filtering")

        dataset.finalize()
        dataset = None
        _promote_staging_dir(staging_dir, output_dir, overwrite=overwrite)
    except BaseException:
        if dataset is not None:
            _close_streaming_encoder_safely(dataset)
            dataset = None
        if staging_dir.exists() or staging_dir.is_symlink():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    finally:
        if staging_lock.exists():
            try:
                staging_lock.unlink()
            except OSError:
                pass

    out_archive: Path | None = None
    if archive and target_archive is not None:
        out_archive = _create_tar_archive(
            output_dir, target_archive, overwrite=overwrite
        )
        print(
            f"[ARCHIVE] Wrote {out_archive} "
            f"({out_archive.stat().st_size / (1024 * 1024):.1f} MiB)",
            flush=True,
        )

    elapsed_total = time.monotonic() - start_time
    return {
        "output_dir": str(output_dir),
        "repo_id": repo_id,
        "num_episodes": converted,
        "num_frames": total_frames_written,
        "trimmed_frames": total_trimmed,
        "skipped": skipped + runtime_skipped,
        "archive_path": str(out_archive) if out_archive is not None else None,
        "elapsed_s": elapsed_total,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert B601-RS HDF5 episodes to LeRobot 0.7.1 MP4 dataset format."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with episode_*.hdf5 files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Target LeRobot dataset directory")
    parser.add_argument(
        "--repo-id",
        type=str,
        default="local/b601_pick_corner_bracket",
        help="LeRobot dataset repo_id (default: %(default)s)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Override task instruction string (defaults to HDF5 language_instruction/task attr)",
    )
    parser.add_argument(
        "--robot-type",
        type=str,
        default="b601_rs",
        help="Robot type metadata field (default: %(default)s)",
    )
    parser.add_argument(
        "--vcodec",
        type=str,
        default="h264",
        help="Video codec for RGBEncoderConfig (default: %(default)s)",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=23,
        help="CRF quality value for RGBEncoderConfig (default: %(default)s)",
    )
    parser.add_argument(
        "--no-videos",
        action="store_true",
        help="Store frames as PNG images instead of encoded MP4 videos",
    )
    parser.add_argument(
        "--no-trim-hold",
        action="store_true",
        help="Do not trim leading/trailing both-hold frames",
    )
    parser.add_argument(
        "--keep-margin",
        type=int,
        default=2,
        help="Boundary hold frames to keep on each trimmed side (default: %(default)s)",
    )
    parser.add_argument(
        "--trim-still-leading",
        action="store_true",
        help="Trim leading stationary frames where qpos and action stay near the start pose",
    )
    parser.add_argument(
        "--still-arm-eps",
        type=float,
        default=0.015,
        help="Arm motion threshold (rad) for --trim-still-leading (default: %(default)s)",
    )
    parser.add_argument(
        "--still-gripper-eps",
        type=float,
        default=0.002,
        help="Gripper motion threshold for --trim-still-leading when D==7 (default: %(default)s)",
    )
    parser.add_argument(
        "--still-keep-margin",
        type=int,
        default=2,
        help="Leading still frames to keep before first motion (default: %(default)s)",
    )
    parser.add_argument(
        "--max-dropped-ticks",
        type=int,
        default=0,
        help="Skip episodes with dropped_ticks > N; negative disables check (default: %(default)s)",
    )
    parser.add_argument(
        "--max-sync-skew-ms",
        type=float,
        default=None,
        help="Skip episodes with max_sync_skew_ms > value (default: disabled)",
    )
    parser.add_argument(
        "--min-frames",
        type=int,
        default=10,
        help="Minimum frames required per episode (default: %(default)s)",
    )
    parser.add_argument(
        "--resize",
        type=str,
        default=None,
        help="Optional target image size WxH (e.g. 320x240); preserves RGB order",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Convert at most the first N valid episodes (for smoke testing)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing non-empty --output-dir before converting",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Create an uncompressed .tar archive of --output-dir after conversion",
    )
    parser.add_argument(
        "--archive-path",
        type=Path,
        default=None,
        help="Custom output path for --archive (default: <output_dir>.tar)",
    )
    parser.add_argument(
        "--encoder-queue-maxsize",
        type=int,
        default=30,
        help="Max buffered frames per camera in StreamingVideoEncoder (default: %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    resize = parse_resize(args.resize)
    max_dropped = None if args.max_dropped_ticks < 0 else args.max_dropped_ticks

    summary = convert_hdf5_to_lerobot(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        task=args.task,
        robot_type=args.robot_type,
        use_videos=not args.no_videos,
        vcodec=args.vcodec,
        crf=args.crf,
        trim_hold=not args.no_trim_hold,
        keep_margin=args.keep_margin,
        trim_still_leading=args.trim_still_leading,
        still_arm_eps=args.still_arm_eps,
        still_gripper_eps=args.still_gripper_eps,
        still_keep_margin=args.still_keep_margin,
        max_dropped_ticks=max_dropped,
        max_sync_skew_ms=args.max_sync_skew_ms,
        min_frames=args.min_frames,
        resize=resize,
        limit=args.limit,
        overwrite=args.overwrite,
        archive=args.archive,
        archive_path=args.archive_path,
        encoder_queue_maxsize=args.encoder_queue_maxsize,
    )
    print(
        f"[DONE] Converted {summary['num_episodes']} episodes, "
        f"{summary['num_frames']} frames (trimmed {summary['trimmed_frames']} frames, "
        f"skipped {len(summary['skipped'])}) -> {summary['output_dir']} "
        f"in {_format_elapsed(summary['elapsed_s'])}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
