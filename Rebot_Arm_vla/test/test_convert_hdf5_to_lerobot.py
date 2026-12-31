"""Unit and round-trip tests for convert_hdf5_to_lerobot.py."""

from pathlib import Path
import queue
import sys
import tarfile
import threading
import time
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import convert_hdf5_to_lerobot as conv_mod
from convert_hdf5_to_lerobot import (
    _build_arg_parser,
    _check_encoder_dropped_frames,
    _close_streaming_encoder_safely,
    _create_tar_archive,
    _decode_attr_str_list,
    _validate_positive_real,
    _wait_for_encoder_space,
    build_lerobot_features,
    convert_hdf5_to_lerobot,
    main,
    parse_resize,
    scan_hdf5_episodes,
    trim_hold_slice,
    trim_still_leading_slice,
)
from episode_io import JOINT_NAMES, save_episode_hdf5


def _make_sample(
    t: float,
    qpos_val: float,
    hold: tuple[bool, bool],
    cam_ext_rgb: tuple[int, int, int] = (255, 0, 0),
    cam_wrist_rgb: tuple[int, int, int] = (0, 0, 255),
    height: int = 32,
    width: int = 48,
    sync_skew_ms: float = 1.5,
    tactile_rgb: tuple[int, int, int] | None = None,
) -> dict:
    sample = {
        "time": t,
        "qpos": np.full(len(JOINT_NAMES), qpos_val, dtype=np.float32),
        "qvel": np.zeros(len(JOINT_NAMES), dtype=np.float32),
        "action": np.full(len(JOINT_NAMES), qpos_val + 0.01, dtype=np.float32),
        "action_is_hold": np.array(hold, dtype=bool),
        "sync_skew_ms": sync_skew_ms,
        "images": {
            "cam_ext": np.full((height, width, 3), cam_ext_rgb, dtype=np.uint8),
            "cam_wrist": np.full((height, width, 3), cam_wrist_rgb, dtype=np.uint8),
        },
    }
    if tactile_rgb is not None:
        sample["tactile"] = {
            "tac_left": np.full((height, width, 3), tactile_rgb, dtype=np.uint8),
        }
    return sample


def _write_synthetic_episode(
    path: Path,
    num_frames: int = 20,
    fps: float = 30.0,
    dropped_ticks: int = 0,
    sync_skew_ms: float = 2.0,
    height: int = 32,
    width: int = 48,
    leading_hold: int = 0,
    trailing_hold: int = 0,
    camera_names: tuple[str, ...] = ("cam_ext", "cam_wrist"),
    joint_names: tuple[str, ...] = JOINT_NAMES,
    tactile_rgb: tuple[int, int, int] | None = None,
    language_instruction: str = "pick up the corner bracket",
    task: str = "pick_corner_bracket",
) -> Path:
    samples = []
    for i in range(num_frames):
        is_hold = (i < leading_hold) or (i >= num_frames - trailing_hold)
        s = _make_sample(
            t=i / fps,
            qpos_val=0.1 + 0.01 * i,
            hold=(is_hold, is_hold),
            height=height,
            width=width,
            sync_skew_ms=sync_skew_ms,
            tactile_rgb=tactile_rgb,
        )
        # Keep only requested cameras
        s["images"] = {k: v for k, v in s["images"].items() if k in camera_names}
        if len(joint_names) != len(JOINT_NAMES):
            s["qpos"] = np.full(len(joint_names), 0.1 + 0.01 * i, dtype=np.float32)
            s["qvel"] = np.zeros(len(joint_names), dtype=np.float32)
            s["action"] = np.full(len(joint_names), 0.11 + 0.01 * i, dtype=np.float32)
        samples.append(s)

    metadata = {
        "task": task,
        "language_instruction": language_instruction,
        "fps": fps,
        "teleop_mode": "spacemouse",
        "joint_names": list(joint_names),
        "camera_names": list(camera_names),
        "tactile_names": ["tac_left"] if tactile_rgb is not None else [],
        "dropped_ticks": dropped_ticks,
    }
    return save_episode_hdf5(path, samples, metadata)


# ---------------------------------------------------------------------------
# trim_hold_slice
# ---------------------------------------------------------------------------

def test_trim_hold_slice_no_hold():
    hold = np.zeros((10, 2), dtype=bool)
    assert trim_hold_slice(hold, keep_margin=2) == slice(0, 10)


def test_trim_hold_slice_leading_only():
    hold = np.zeros((10, 2), dtype=bool)
    hold[:5] = True
    assert trim_hold_slice(hold, keep_margin=2) == slice(3, 10)
    assert trim_hold_slice(hold, trim_leading=False, keep_margin=2) == slice(0, 10)


def test_trim_hold_slice_trailing_only():
    hold = np.zeros((10, 2), dtype=bool)
    hold[6:] = True
    assert trim_hold_slice(hold, keep_margin=2) == slice(0, 8)
    assert trim_hold_slice(hold, trim_trailing=False, keep_margin=2) == slice(0, 10)


def test_trim_hold_slice_both_ends_and_mid_preserved():
    hold = np.zeros((20, 2), dtype=bool)
    hold[:5] = True
    hold[8:12] = True  # mid-episode pause — MUST be preserved
    hold[15:] = True
    assert trim_hold_slice(hold, keep_margin=2) == slice(3, 17)
    assert trim_hold_slice(hold, keep_margin=0) == slice(5, 15)


def test_trim_hold_slice_single_channel_hold_is_active():
    hold = np.zeros((10, 2), dtype=bool)
    hold[:4, 0] = True  # arm hold, gripper active -> NOT both hold
    hold[6:, 1] = True  # gripper hold, arm active -> NOT both hold
    assert trim_hold_slice(hold, keep_margin=0) == slice(0, 10)


def test_trim_hold_slice_margin_larger_than_hold_run():
    hold = np.zeros((10, 2), dtype=bool)
    hold[:2] = True
    hold[9:] = True
    assert trim_hold_slice(hold, keep_margin=5) == slice(0, 10)


def test_trim_hold_slice_all_hold_and_empty_raise():
    with pytest.raises(ValueError, match="100% hold"):
        trim_hold_slice(np.ones((8, 2), dtype=bool))
    with pytest.raises(ValueError, match="100% hold"):
        trim_hold_slice(np.zeros((0, 2), dtype=bool))
    with pytest.raises(ValueError, match="keep_margin"):
        trim_hold_slice(np.zeros((5, 2), dtype=bool), keep_margin=-1)
    with pytest.raises(ValueError, match="shape"):
        trim_hold_slice(np.zeros((5,), dtype=bool))


def test_trim_hold_slice_strict_dtype_validation():
    # {0, 1} integer array is allowed
    hold_int = np.array([[1, 1], [1, 1], [0, 0], [0, 1], [1, 1]], dtype=np.int32)
    assert trim_hold_slice(hold_int, keep_margin=0) == slice(2, 4)

    # Float and NaN arrays must be rejected
    with pytest.raises(ValueError, match="dtype"):
        trim_hold_slice(np.zeros((5, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="dtype"):
        trim_hold_slice(np.full((5, 2), np.nan, dtype=np.float64))
    with pytest.raises(ValueError, match="dtype"):
        trim_hold_slice(np.zeros((0, 2), dtype=np.float32))

    # Out-of-range integer values must be rejected
    bad_int = np.array([[0, 0], [2, 0], [0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match=r"\{0, 1\}"):
        trim_hold_slice(bad_int)
    neg_int = np.array([[0, 0], [-1, 0], [0, 0]], dtype=np.int8)
    with pytest.raises(ValueError, match=r"\{0, 1\}"):
        trim_hold_slice(neg_int)


# ---------------------------------------------------------------------------
# trim_still_leading_slice
# ---------------------------------------------------------------------------

def test_trim_still_leading_slice_motion_triggers_and_margin():
    # Triggered by arm qpos motion at frame 6
    qpos = np.zeros((15, 7), dtype=np.float32)
    action = np.zeros((15, 7), dtype=np.float32)
    qpos[6:, 2] = 0.02
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=2) == slice(4, 15)
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=0) == slice(6, 15)
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=10) == slice(0, 15)

    # Triggered by arm action motion at frame 5
    qpos = np.zeros((12, 7), dtype=np.float32)
    action = np.zeros((12, 7), dtype=np.float32)
    action[5:, 0] = -0.02
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=2) == slice(3, 12)

    # Triggered by gripper qpos motion at frame 7 (below arm_eps, above gripper_eps)
    qpos = np.zeros((12, 7), dtype=np.float32)
    action = np.zeros((12, 7), dtype=np.float32)
    qpos[7:, 6] = 0.005
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=1) == slice(6, 12)

    # Triggered by gripper action motion at frame 8
    qpos = np.zeros((12, 7), dtype=np.float32)
    action = np.zeros((12, 7), dtype=np.float32)
    action[8:, 6] = -0.003
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=2) == slice(6, 12)

    # first_rel == 0: action[start] already differs from qpos[start] by > arm_eps
    qpos = np.zeros((10, 7), dtype=np.float64)
    action = np.zeros((10, 7), dtype=np.float64)
    action[0, 1] = 0.02
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=2) == slice(0, 10)
    action[3, 1] = 0.02
    assert trim_still_leading_slice(qpos, action, base_slice=slice(3, 9), arm_eps=0.015, gripper_eps=0.002, keep_margin=2) == slice(3, 9)

    # first_rel == len - 1: motion only on final frame
    qpos = np.zeros((10, 7), dtype=np.float64)
    action = np.zeros((10, 7), dtype=np.float64)
    qpos[9, 0] = 0.05
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=2) == slice(7, 10)
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=0) == slice(9, 10)

    # Exact threshold equality (== arm_eps / == gripper_eps) must NOT trigger
    qpos = np.zeros((10, 7), dtype=np.float64)
    action = np.zeros((10, 7), dtype=np.float64)
    qpos[4:, :6] = 0.5
    action[4:, :6] = -0.5
    qpos[4:, 6] = 0.25
    action[4:, 6] = -0.25
    with pytest.raises(ValueError, match="no motion"):
        trim_still_leading_slice(qpos, action, arm_eps=0.5, gripper_eps=0.25, keep_margin=0)
    # Slightly above arm_eps or gripper_eps triggers at frame 4
    qpos_arm = qpos.copy()
    qpos_arm[4:, 0] = 0.5 + 1e-6
    assert trim_still_leading_slice(qpos_arm, action, arm_eps=0.5, gripper_eps=0.25, keep_margin=1) == slice(3, 10)
    action_grip = action.copy()
    action_grip[4:, 6] = -(0.25 + 1e-6)
    assert trim_still_leading_slice(qpos, action_grip, arm_eps=0.5, gripper_eps=0.25, keep_margin=1) == slice(3, 10)


def test_trim_still_leading_slice_respects_base_slice():
    qpos = np.zeros((20, 7), dtype=np.float32)
    action = np.zeros((20, 7), dtype=np.float32)
    # Reference pose at base_slice.start=4 is 1.0; frame 0..3 differ wildly but are outside base_slice.
    qpos[:4, 0] = 5.0
    qpos[4:17, 0] = 1.0
    action[4:17, 0] = 1.0
    # First motion relative to frame 4 happens at frame 9 (rel=5); keep_margin=2 -> start=7, stop preserved at 17.
    qpos[9:17, 1] = 0.05
    assert trim_still_leading_slice(
        qpos, action, base_slice=slice(4, 17), arm_eps=0.015, gripper_eps=0.002, keep_margin=2
    ) == slice(7, 17)
    # Never steps earlier than base_slice.start
    assert trim_still_leading_slice(
        qpos, action, base_slice=slice(4, 17), arm_eps=0.015, gripper_eps=0.002, keep_margin=10
    ) == slice(4, 17)

    # slice(None, None) covers full episode
    qpos_full = np.zeros((20, 7), dtype=np.float32)
    action_full = np.zeros((20, 7), dtype=np.float32)
    qpos_full[6:, 0] = 0.05
    assert trim_still_leading_slice(
        qpos_full, action_full, base_slice=slice(None, None), arm_eps=0.015, gripper_eps=0.002, keep_margin=2
    ) == slice(4, 20)

    # Negative bounds resolve via slice.indices(T)
    qpos_neg = np.zeros((20, 7), dtype=np.float32)
    action_neg = np.zeros((20, 7), dtype=np.float32)
    qpos_neg[14:18, 0] = 0.05
    assert trim_still_leading_slice(
        qpos_neg, action_neg, base_slice=slice(-10, -2), arm_eps=0.015, gripper_eps=0.002, keep_margin=1
    ) == slice(13, 18)

    # Reject step != 1 (including -1 and bool), empty/out-of-range, non-int bounds, and non-slice
    for bad_step in (2, -1, True, np.bool_(True)):
        with pytest.raises(ValueError, match="step"):
            trim_still_leading_slice(qpos, action, base_slice=slice(0, 10, bad_step))
    for empty_slice in (slice(10, 10), slice(15, 5), slice(20, None), slice(25, 30)):
        with pytest.raises(ValueError, match="empty"):
            trim_still_leading_slice(qpos, action, base_slice=empty_slice)
    for bad_bounds in (slice(1.5, 10), slice(0, "10"), slice(True, 10), slice(0, False), slice(0, 10, 1.0)):
        with pytest.raises(ValueError, match="base_slice"):
            trim_still_leading_slice(qpos, action, base_slice=bad_bounds)
    with pytest.raises(ValueError, match="base_slice"):
        trim_still_leading_slice(qpos, action, base_slice=(0, 10))  # type: ignore[arg-type]


def test_trim_still_leading_slice_non_7_dim():
    qpos = np.zeros((10, 3), dtype=np.float32)
    action = np.zeros((10, 3), dtype=np.float32)
    # Below arm_eps=0.015 -> still ignored even though > gripper_eps=0.002
    qpos[2:, 2] = 0.005
    # Above arm_eps at frame 6
    action[6:, 2] = 0.02
    assert trim_still_leading_slice(qpos, action, arm_eps=0.015, gripper_eps=0.002, keep_margin=1) == slice(5, 10)


def test_trim_still_leading_slice_validation_errors():
    still_q = np.zeros((10, 7), dtype=np.float32)
    still_a = np.zeros((10, 7), dtype=np.float32)

    # 100%-still episode
    with pytest.raises(ValueError, match="no motion"):
        trim_still_leading_slice(still_q, still_a)

    # Non-2D, mismatched, or empty shapes
    with pytest.raises(ValueError, match="2D"):
        trim_still_leading_slice(np.zeros((10,)), np.zeros((10,)))
    with pytest.raises(ValueError, match="shape"):
        trim_still_leading_slice(np.zeros((10, 7)), np.zeros((10, 6)))
    with pytest.raises(ValueError, match="T > 0"):
        trim_still_leading_slice(np.zeros((0, 7)), np.zeros((0, 7)))
    with pytest.raises(ValueError, match="D >= 1"):
        trim_still_leading_slice(np.zeros((5, 0)), np.zeros((5, 0)))

    # NaN / Inf in slice
    moving_q = np.zeros((10, 7), dtype=np.float32)
    moving_a = np.zeros((10, 7), dtype=np.float32)
    moving_q[8:, 0] = 0.5
    bad_q = moving_q.copy()
    bad_q[2, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        trim_still_leading_slice(bad_q, moving_a)
    bad_a = moving_a.copy()
    bad_a[3, 1] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        trim_still_leading_slice(moving_q, bad_a)
    # Non-finite outside base_slice should be ignored
    assert trim_still_leading_slice(bad_q, moving_a, base_slice=slice(4, 10), keep_margin=1) == slice(7, 10)

    # Invalid thresholds (including huge Python ints)
    for bad_eps in (0.0, -0.01, True, False, np.nan, np.inf, "0.015", 10**400, -10**400):
        with pytest.raises(ValueError, match="arm_eps"):
            trim_still_leading_slice(moving_q, moving_a, arm_eps=bad_eps)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="gripper_eps"):
            trim_still_leading_slice(moving_q, moving_a, gripper_eps=bad_eps)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="huge_eps"):
        _validate_positive_real("huge_eps", 10**400)

    # Invalid keep_margin
    for bad_margin in (-1, True, False, 1.5, "2"):
        with pytest.raises(ValueError, match="keep_margin"):
            trim_still_leading_slice(moving_q, moving_a, keep_margin=bad_margin)  # type: ignore[arg-type]

    # Real integer / half-float dtypes work without wraparound or overflow
    u8_q = np.full((10, 7), 200, dtype=np.uint8)
    u8_a = np.full((10, 7), 190, dtype=np.uint8)  # 190 - 200 would wrap to 246 if uint8
    u8_q[5:, 0] = 220
    assert trim_still_leading_slice(u8_q, u8_a, arm_eps=15, gripper_eps=15, keep_margin=1) == slice(4, 10)

    i8_q = np.full((10, 7), -100, dtype=np.int8)
    i8_a = np.full((10, 7), -100, dtype=np.int8)
    i8_q[6:, 0] = 100  # 100 - (-100) = 200 would overflow int8
    assert trim_still_leading_slice(i8_q, i8_a, arm_eps=150, gripper_eps=1, keep_margin=2) == slice(4, 10)

    f16_q = np.full((10, 7), -40000.0, dtype=np.float16)
    f16_a = np.full((10, 7), -40000.0, dtype=np.float16)
    f16_q[5:, 0] = 40000.0  # 40000 - (-40000) = 80000 overflows float16
    assert trim_still_leading_slice(f16_q, f16_a, arm_eps=50000.0, gripper_eps=1.0, keep_margin=1) == slice(4, 10)

    # Non-real numeric dtypes must raise ValueError
    for bad_arr in (
        np.zeros((10, 7), dtype=bool),
        np.zeros((10, 7), dtype=np.complex128),
        np.zeros((10, 7), dtype=object),
        np.full((10, 7), "0.0", dtype=str),
    ):
        with pytest.raises(ValueError, match="dtype"):
            trim_still_leading_slice(bad_arr, moving_a)
        with pytest.raises(ValueError, match="dtype"):
            trim_still_leading_slice(moving_q, bad_arr)


def test_decode_attr_str_list_scalars_and_empty():
    assert _decode_attr_str_list(None) == []
    assert _decode_attr_str_list("") == []
    assert _decode_attr_str_list(b"") == []
    assert _decode_attr_str_list(np.bytes_(b"")) == []
    assert _decode_attr_str_list("cam_ext") == ["cam_ext"]
    assert _decode_attr_str_list(b"cam_ext") == ["cam_ext"]
    assert _decode_attr_str_list(np.array(b"cam_ext")) == ["cam_ext"]
    assert _decode_attr_str_list(np.array("cam_wrist")) == ["cam_wrist"]
    assert _decode_attr_str_list(np.array(b"")) == []
    assert _decode_attr_str_list(np.array("")) == []
    assert _decode_attr_str_list(np.array([b"a", b"b"])) == ["a", "b"]


# ---------------------------------------------------------------------------
# build_lerobot_features
# ---------------------------------------------------------------------------

def test_build_lerobot_features_video_and_image_and_no_qvel():
    joints = list(JOINT_NAMES)
    cams = {"cam_ext": (240, 320, 3), "cam_wrist": (240, 320, 3), "tac_left": (120, 160, 3)}
    vid_feats = build_lerobot_features(joints, cams, use_videos=True)
    assert set(vid_feats.keys()) == {
        "observation.state",
        "action",
        "observation.images.cam_ext",
        "observation.images.cam_wrist",
        "observation.images.tac_left",
    }
    assert "observation.qvel" not in vid_feats
    assert vid_feats["observation.state"] == {
        "dtype": "float32",
        "shape": (7,),
        "names": joints,
    }
    assert vid_feats["action"] == {
        "dtype": "float32",
        "shape": (7,),
        "names": joints,
    }
    assert vid_feats["observation.images.cam_ext"] == {
        "dtype": "video",
        "shape": (240, 320, 3),
        "names": ["height", "width", "channels"],
    }
    assert vid_feats["observation.images.tac_left"]["shape"] == (120, 160, 3)

    img_feats = build_lerobot_features(joints, {"cam_ext": (240, 320, 3)}, use_videos=False)
    assert img_feats["observation.images.cam_ext"]["dtype"] == "image"

    with pytest.raises(ValueError):
        build_lerobot_features([], cams)
    with pytest.raises(ValueError):
        build_lerobot_features(joints, {})


def test_parse_resize():
    assert parse_resize(None) is None
    assert parse_resize("") is None
    assert parse_resize("320x240") == (320, 240)
    assert parse_resize("640X480") == (640, 480)
    with pytest.raises(ValueError):
        parse_resize("320-240")
    with pytest.raises(ValueError):
        parse_resize("0x240")


# ---------------------------------------------------------------------------
# scan_hdf5_episodes
# ---------------------------------------------------------------------------

def test_scan_hdf5_episodes_filters_and_consistency(tmp_path):
    # Valid baseline episodes (created out of order to verify sorting)
    ep2 = _write_synthetic_episode(tmp_path / "episode_0002.hdf5", num_frames=15, sync_skew_ms=20.0)
    ep0 = _write_synthetic_episode(tmp_path / "episode_0000.hdf5", num_frames=15, sync_skew_ms=5.0)
    # Dropped ticks
    _write_synthetic_episode(tmp_path / "episode_0003.hdf5", num_frames=15, dropped_ticks=1)
    # High skew (kept when max_sync_skew_ms=None, skipped when max_sync_skew_ms=50.0)
    ep4 = _write_synthetic_episode(tmp_path / "episode_0004.hdf5", num_frames=15, sync_skew_ms=80.0)
    # Too short
    _write_synthetic_episode(tmp_path / "episode_0005.hdf5", num_frames=5)
    # NaN in qpos
    nan_ep = _write_synthetic_episode(tmp_path / "episode_0006.hdf5", num_frames=15)
    with h5py.File(nan_ep, "r+") as f:
        f["observations/qpos"][3, 2] = np.nan
    # Image shape mismatch
    _write_synthetic_episode(tmp_path / "episode_0007.hdf5", num_frames=15, height=40, width=48)
    # Camera name mismatch
    _write_synthetic_episode(tmp_path / "episode_0008.hdf5", num_frames=15, camera_names=("cam_ext",))
    # FPS mismatch
    _write_synthetic_episode(tmp_path / "episode_0009.hdf5", num_frames=15, fps=20.0)
    # Joint names mismatch
    _write_synthetic_episode(
        tmp_path / "episode_0010.hdf5",
        num_frames=15,
        joint_names=tuple(f"j{i}" for i in range(7)),
    )
    # Unreadable HDF5
    (tmp_path / "episode_0011.hdf5").write_bytes(b"not an hdf5 file")
    # Frame count mismatch inside camera dataset
    mismatch_ep = _write_synthetic_episode(tmp_path / "episode_0012.hdf5", num_frames=15)
    with h5py.File(mismatch_ep, "r+") as f:
        del f["observations/images/cam_ext"]
        f["observations/images"].create_dataset(
            "cam_ext", data=np.zeros((10, 32, 48, 3), dtype=np.uint8)
        )
    # Non-episode file should be ignored
    (tmp_path / "notes.txt").write_text("ignore me")
    # Duplicate camera_names
    dup_cam = _write_synthetic_episode(tmp_path / "episode_0013.hdf5", num_frames=15)
    with h5py.File(dup_cam, "r+") as f:
        f.attrs["camera_names"] = np.array([b"cam_ext", b"cam_ext"])
    # Duplicate tactile_names
    dup_tac = _write_synthetic_episode(
        tmp_path / "episode_0014.hdf5", num_frames=15, tactile_rgb=(0, 255, 0)
    )
    with h5py.File(dup_tac, "r+") as f:
        f.attrs["tactile_names"] = np.array([b"tac_left", b"tac_left"])

    valid, skipped = scan_hdf5_episodes(
        tmp_path, max_dropped_ticks=0, max_sync_skew_ms=None, min_frames=10
    )
    assert valid == [ep0, ep2, ep4]
    skipped_map = {p.name: reason for p, reason in skipped}
    assert "dropped_ticks" in skipped_map["episode_0003.hdf5"]
    assert "too few frames" in skipped_map["episode_0005.hdf5"]
    assert "non-finite" in skipped_map["episode_0006.hdf5"]
    assert "image shape mismatch" in skipped_map["episode_0007.hdf5"]
    assert "camera_names mismatch" in skipped_map["episode_0008.hdf5"]
    assert "fps mismatch" in skipped_map["episode_0009.hdf5"]
    assert "joint_names mismatch" in skipped_map["episode_0010.hdf5"]
    assert "unreadable" in skipped_map["episode_0011.hdf5"]
    assert "invalid shape" in skipped_map["episode_0012.hdf5"]
    assert "duplicate entries in camera_names" in skipped_map["episode_0013.hdf5"]
    assert "duplicate entries in tactile_names" in skipped_map["episode_0014.hdf5"]

    valid_strict, skipped_strict = scan_hdf5_episodes(
        tmp_path, max_dropped_ticks=0, max_sync_skew_ms=50.0, min_frames=10
    )
    assert valid_strict == [ep0, ep2]
    assert "max_sync_skew_ms" in dict((p.name, r) for p, r in skipped_strict)["episode_0004.hdf5"]


# ---------------------------------------------------------------------------
# End-to-end LeRobot 0.7.1 round-trip test
# ---------------------------------------------------------------------------

def test_convert_hdf5_to_lerobot_roundtrip(tmp_path):
    pytest.importorskip("lerobot.utils.feature_utils")
    video_cfg_mod = pytest.importorskip("lerobot.configs.video")
    if not hasattr(video_cfg_mod, "RGBEncoderConfig"):
        pytest.skip("LeRobot 0.7.1+ RGBEncoderConfig not available")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.feature_utils import dataset_to_policy_features
    from lerobot.configs.types import FeatureType

    in_dir = tmp_path / "hdf5_in"
    out_dir = tmp_path / "lerobot_out"
    repo_id = "local/test_b601_roundtrip"

    # ep0: 20 frames, 5 leading hold + 4 trailing hold -> active [5..16) -> keep_margin=2 -> [3..18) = 15 frames
    _write_synthetic_episode(
        in_dir / "episode_0000.hdf5",
        num_frames=20,
        leading_hold=5,
        trailing_hold=4,
        height=64,
        width=64,
    )
    # ep1: 18 frames, 3 leading hold + 0 trailing hold -> active [3..18) -> keep_margin=2 -> [1..18) = 17 frames
    _write_synthetic_episode(
        in_dir / "episode_0001.hdf5",
        num_frames=18,
        leading_hold=3,
        trailing_hold=0,
        height=64,
        width=64,
    )
    # ep2: 100% hold -> should be skipped cleanly with warning
    _write_synthetic_episode(
        in_dir / "episode_0002.hdf5",
        num_frames=12,
        leading_hold=12,
        trailing_hold=0,
        height=64,
        width=64,
    )

    summary = convert_hdf5_to_lerobot(
        input_dir=in_dir,
        output_dir=out_dir,
        repo_id=repo_id,
        keep_margin=2,
        min_frames=10,
        archive=True,
    )
    assert summary["num_episodes"] == 2
    assert summary["num_frames"] == 32  # 15 + 17
    assert summary["trimmed_frames"] == 6  # (20 - 15) + (18 - 17)
    assert len(summary["skipped"]) == 1
    assert summary["skipped"][0][0].name == "episode_0002.hdf5"

    # Refuse overwrite on non-empty directory
    with pytest.raises(FileExistsError):
        convert_hdf5_to_lerobot(input_dir=in_dir, output_dir=out_dir, repo_id=repo_id)

    # Check tar archive
    tar_path = Path(summary["archive_path"])
    assert tar_path.exists()
    with tarfile.open(tar_path, "r") as tf:
        names = tf.getnames()
        assert any(n.startswith(out_dir.name) for n in names)

    # Reload via LeRobotDataset and verify schema + colors (no BGR swap!)
    ds = LeRobotDataset(repo_id=repo_id, root=out_dir)
    assert ds.num_episodes == 2
    assert ds.num_frames == 32

    sample = ds[0]
    assert tuple(sample["observation.state"].shape) == (7,)
    assert tuple(sample["action"].shape) == (7,)
    assert tuple(sample["observation.images.cam_ext"].shape) == (3, 64, 64)
    assert tuple(sample["observation.images.cam_wrist"].shape) == (3, 64, 64)

    ext_img = sample["observation.images.cam_ext"]
    wrist_img = sample["observation.images.cam_wrist"]
    assert float(ext_img[0].mean()) > float(ext_img[2].mean()), "cam_ext should be Red (R > B)"
    assert float(wrist_img[2].mean()) > float(wrist_img[0].mean()), "cam_wrist should be Blue (B > R)"

    policy_feats = dataset_to_policy_features(ds.meta.features)
    state_keys = [k for k, v in policy_feats.items() if v.type == FeatureType.STATE]
    action_keys = [k for k, v in policy_feats.items() if v.type == FeatureType.ACTION]
    visual_keys = [k for k, v in policy_feats.items() if v.type == FeatureType.VISUAL]
    assert state_keys == ["observation.state"]
    assert action_keys == ["action"]
    assert set(visual_keys) == {"observation.images.cam_ext", "observation.images.cam_wrist"}
    assert policy_feats["observation.state"].shape == (7,)
    assert policy_feats["action"].shape == (7,)
    assert policy_feats["observation.images.cam_ext"].shape == (3, 64, 64)
    assert policy_feats["observation.images.cam_wrist"].shape == (3, 64, 64)

    # Test --resize and --overwrite on a separate output dir so LeRobot's
    # in-process video decoder cache doesn't shadow overwritten MP4 paths.
    out_dir_resized = tmp_path / "lerobot_out_resized"
    out_dir_resized.mkdir()
    (out_dir_resized / "stale.txt").write_text("old")
    summary_resized = convert_hdf5_to_lerobot(
        input_dir=in_dir,
        output_dir=out_dir_resized,
        repo_id="local/test_b601_roundtrip_resized",
        resize=(32, 24),
        overwrite=True,
        limit=1,
    )
    assert summary_resized["num_episodes"] == 1
    assert not (out_dir_resized / "stale.txt").exists()
    ds_resized = LeRobotDataset(repo_id="local/test_b601_roundtrip_resized", root=out_dir_resized)
    assert tuple(ds_resized[0]["observation.images.cam_ext"].shape) == (3, 24, 32)
    ext_r = ds_resized[0]["observation.images.cam_ext"]
    wrist_r = ds_resized[0]["observation.images.cam_wrist"]
    assert float(ext_r[0].mean()) > float(ext_r[2].mean())
    assert float(wrist_r[2].mean()) > float(wrist_r[0].mean())

    # Test --no-videos (PNG/image-backed) round-trip
    out_dir_img = tmp_path / "lerobot_out_images"
    summary_img = convert_hdf5_to_lerobot(
        input_dir=in_dir,
        output_dir=out_dir_img,
        repo_id="local/test_b601_roundtrip_images",
        use_videos=False,
        limit=1,
    )
    assert summary_img["num_episodes"] == 1
    assert summary_img["num_frames"] == 15
    ds_img = LeRobotDataset(repo_id="local/test_b601_roundtrip_images", root=out_dir_img)
    sample_img = ds_img[0]
    assert tuple(sample_img["observation.images.cam_ext"].shape) == (3, 64, 64)
    assert tuple(sample_img["observation.images.cam_wrist"].shape) == (3, 64, 64)
    assert float(sample_img["observation.images.cam_ext"][0].mean()) > float(
        sample_img["observation.images.cam_ext"][2].mean()
    )
    assert float(sample_img["observation.images.cam_wrist"][2].mean()) > float(
        sample_img["observation.images.cam_wrist"][0].mean()
    )
    assert ds_img.meta.features["observation.images.cam_ext"]["dtype"] == "image"


def _write_custom_motion_episode(
    path: Path,
    qpos: np.ndarray,
    action: np.ndarray,
    leading_hold: int = 0,
    trailing_hold: int = 0,
    fps: float = 30.0,
    height: int = 64,
    width: int = 64,
) -> Path:
    num_frames = int(qpos.shape[0])
    samples = []
    for i in range(num_frames):
        is_hold = (i < leading_hold) or (i >= num_frames - trailing_hold)
        samples.append(
            {
                "time": i / fps,
                "qpos": np.asarray(qpos[i], dtype=np.float32),
                "qvel": np.zeros(len(JOINT_NAMES), dtype=np.float32),
                "action": np.asarray(action[i], dtype=np.float32),
                "action_is_hold": np.array((is_hold, is_hold), dtype=bool),
                "sync_skew_ms": 1.5,
                "images": {
                    "cam_ext": np.full((height, width, 3), (255, 0, 0), dtype=np.uint8),
                    "cam_wrist": np.full((height, width, 3), (0, 0, 255), dtype=np.uint8),
                },
            }
        )
    metadata = {
        "task": "pick_corner_bracket",
        "language_instruction": "pick up the corner bracket",
        "fps": fps,
        "teleop_mode": "spacemouse",
        "joint_names": list(JOINT_NAMES),
        "camera_names": ["cam_ext", "cam_wrist"],
        "tactile_names": [],
        "dropped_ticks": 0,
    }
    return save_episode_hdf5(path, samples, metadata)


def test_convert_hdf5_to_lerobot_trim_still_leading_roundtrip(tmp_path):
    pytest.importorskip("lerobot.utils.feature_utils")
    video_cfg_mod = pytest.importorskip("lerobot.configs.video")
    if not hasattr(video_cfg_mod, "RGBEncoderConfig"):
        pytest.skip("LeRobot 0.7.1+ RGBEncoderConfig not available")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    in_dir = tmp_path / "hdf5_still_in"
    out_dir = tmp_path / "lerobot_still_out"
    repo_id = "local/test_b601_trim_still_leading"

    # ep0: 25 frames, leading_hold=4, trailing_hold=2 -> hold slice [2..25).
    # Frames 0..9 still at 0.1; frames 10..24 move by +0.05/step on joint 0.
    # With still_keep_margin=2 -> [8..25) = 17 frames (trimmed 8).
    q0 = np.full((25, 7), 0.1, dtype=np.float32)
    a0 = np.full((25, 7), 0.1, dtype=np.float32)
    for i in range(10, 25):
        q0[i, 0] = 0.1 + 0.05 * (i - 9)
        a0[i, 0] = 0.1 + 0.05 * (i - 9)
    _write_custom_motion_episode(
        in_dir / "episode_0000.hdf5", q0, a0, leading_hold=4, trailing_hold=2
    )

    # ep1: 18 frames, 100% still -> skipped cleanly.
    q1 = np.full((18, 7), 0.2, dtype=np.float32)
    a1 = np.full((18, 7), 0.2, dtype=np.float32)
    _write_custom_motion_episode(
        in_dir / "episode_0001.hdf5", q1, a1, leading_hold=2, trailing_hold=0
    )

    # ep2: 18 frames, still on 0..11, moving on 12..17 -> [10..18) = 8 frames < min_frames=10 -> skipped cleanly.
    q2 = np.full((18, 7), 0.3, dtype=np.float32)
    a2 = np.full((18, 7), 0.3, dtype=np.float32)
    for i in range(12, 18):
        q2[i, 0] = 0.3 + 0.05 * (i - 11)
        a2[i, 0] = 0.3 + 0.05 * (i - 11)
    _write_custom_motion_episode(in_dir / "episode_0002.hdf5", q2, a2)

    summary = convert_hdf5_to_lerobot(
        input_dir=in_dir,
        output_dir=out_dir,
        repo_id=repo_id,
        keep_margin=2,
        trim_still_leading=True,
        still_arm_eps=0.015,
        still_gripper_eps=0.002,
        still_keep_margin=2,
        min_frames=10,
    )
    assert summary["num_episodes"] == 1
    assert summary["num_frames"] == 17
    assert summary["trimmed_frames"] == 8
    skipped_map = {p.name: reason for p, reason in summary["skipped"]}
    assert set(skipped_map.keys()) == {"episode_0001.hdf5", "episode_0002.hdf5"}
    assert "no motion" in skipped_map["episode_0001.hdf5"]
    assert "too few frames after trimming (8 < 10)" in skipped_map["episode_0002.hdf5"]

    ds = LeRobotDataset(repo_id=repo_id, root=out_dir)
    assert ds.num_episodes == 1
    assert ds.num_frames == 17
    assert np.allclose(ds[0]["observation.state"].numpy(), np.full(7, 0.1, dtype=np.float32))
    assert np.isclose(ds[2]["observation.state"].numpy()[0], 0.15)


# ---------------------------------------------------------------------------
# Streaming encoder helpers (using .writer, NOT ._writer)
# ---------------------------------------------------------------------------

def test_encoder_helpers_use_public_writer_attr():
    # Dead encoder thread: _wait_for_encoder_space must return immediately.
    q_full: queue.Queue = queue.Queue(maxsize=2)
    q_full.put(1)
    q_full.put(2)
    dead_thread = threading.Thread(target=lambda: None)
    dead_thread.start()
    dead_thread.join()

    enc_dead = SimpleNamespace(
        _episode_active=True,
        _frame_queues={"cam_ext": q_full},
        _threads={"cam_ext": dead_thread},
        _dropped_frames={},
        close=lambda: None,
    )
    fake_ds_dead = SimpleNamespace(writer=SimpleNamespace(_streaming_encoder=enc_dead))
    assert not hasattr(fake_ds_dead, "_writer")
    _wait_for_encoder_space(fake_ds_dead)

    # Alive encoder thread: waits until consumer frees queue space.
    q_live: queue.Queue = queue.Queue(maxsize=2)
    q_live.put(1)
    q_live.put(2)
    stop_evt = threading.Event()

    def _consumer():
        time.sleep(0.02)
        q_live.get()
        stop_evt.wait(timeout=1.0)

    alive_thread = threading.Thread(target=_consumer, daemon=True)
    alive_thread.start()
    try:
        enc_live = SimpleNamespace(
            _episode_active=True,
            _frame_queues={"cam_ext": q_live},
            _threads={"cam_ext": alive_thread},
        )
        fake_ds_live = SimpleNamespace(writer=SimpleNamespace(_streaming_encoder=enc_live))
        _wait_for_encoder_space(fake_ds_live)
        assert q_live.qsize() < 2
    finally:
        stop_evt.set()
        alive_thread.join(timeout=1.0)

    # _check_encoder_dropped_frames raises when non-empty
    enc_dropped = SimpleNamespace(_dropped_frames={"cam_ext": 2, "cam_wrist": 0})
    fake_ds_drop = SimpleNamespace(writer=SimpleNamespace(_streaming_encoder=enc_dropped))
    with pytest.raises(RuntimeError, match="cam_ext"):
        _check_encoder_dropped_frames(fake_ds_drop, "episode_0000.hdf5")

    enc_ok = SimpleNamespace(_dropped_frames={"cam_ext": 0})
    _check_encoder_dropped_frames(
        SimpleNamespace(writer=SimpleNamespace(_streaming_encoder=enc_ok)),
        "episode_0000.hdf5",
    )

    # _close_streaming_encoder_safely calls cancel_pending_videos, enc.close, close_writer
    calls: list[str] = []
    enc_close = SimpleNamespace(close=lambda: calls.append("enc.close"))
    writer_close = SimpleNamespace(
        _streaming_encoder=enc_close,
        cancel_pending_videos=lambda: calls.append("cancel_pending_videos"),
        close_writer=lambda: calls.append("close_writer"),
        stop_image_writer=lambda: calls.append("stop_image_writer"),
    )
    fake_ds_close = SimpleNamespace(writer=writer_close)
    assert not hasattr(fake_ds_close, "_writer")
    _close_streaming_encoder_safely(fake_ds_close)
    assert calls == [
        "cancel_pending_videos",
        "enc.close",
        "close_writer",
        "stop_image_writer",
    ]


# ---------------------------------------------------------------------------
# Overwrite safety, archive safety, and CLI tests
# ---------------------------------------------------------------------------

def test_overwrite_safety_guards_and_non_deletion(tmp_path):
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    _write_synthetic_episode(in_dir / "episode_0000.hdf5", num_frames=15, dropped_ticks=5)

    # output_dir == input_dir
    with pytest.raises(ValueError, match="input_dir"):
        convert_hdf5_to_lerobot(input_dir=in_dir, output_dir=in_dir, overwrite=True)

    # input_dir is relative to output_dir (ancestor)
    with pytest.raises(ValueError, match="ancestor"):
        convert_hdf5_to_lerobot(input_dir=in_dir, output_dir=tmp_path, overwrite=True)

    # output_dir == Path.home()
    with pytest.raises(ValueError, match="home directory"):
        convert_hdf5_to_lerobot(
            input_dir=in_dir, output_dir=Path.home(), overwrite=True
        )

    # Existing output_dir MUST NOT be deleted when 0 valid episodes are found
    out_dir = tmp_path / "existing_out"
    out_dir.mkdir()
    sentinel = out_dir / "keep_me.txt"
    sentinel.write_text("do not delete")
    with pytest.raises(RuntimeError, match="No valid HDF5 episodes"):
        convert_hdf5_to_lerobot(
            input_dir=in_dir, output_dir=out_dir, overwrite=True
        )
    assert sentinel.exists()
    assert sentinel.read_text() == "do not delete"

    # Negative / non-finite max_sync_skew_ms rejected
    with pytest.raises(ValueError, match="max_sync_skew_ms"):
        convert_hdf5_to_lerobot(
            input_dir=in_dir, output_dir=out_dir, max_sync_skew_ms=-1.0
        )
    with pytest.raises(ValueError, match="max_sync_skew_ms"):
        convert_hdf5_to_lerobot(
            input_dir=in_dir, output_dir=out_dir, max_sync_skew_ms=float("nan")
        )

    # Invalid still-trim parameters rejected upfront before touching output_dir
    for bad_eps in (0.0, -0.01, float("nan"), float("inf"), True, 10**400):
        with pytest.raises(ValueError, match="still_arm_eps"):
            convert_hdf5_to_lerobot(
                input_dir=in_dir,
                output_dir=out_dir,
                overwrite=True,
                trim_still_leading=True,
                still_arm_eps=bad_eps,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="still_gripper_eps"):
            convert_hdf5_to_lerobot(
                input_dir=in_dir,
                output_dir=out_dir,
                overwrite=True,
                trim_still_leading=True,
                still_gripper_eps=bad_eps,  # type: ignore[arg-type]
            )
    for bad_margin in (-1, True, 1.5):
        with pytest.raises(ValueError, match="still_keep_margin"):
            convert_hdf5_to_lerobot(
                input_dir=in_dir,
                output_dir=out_dir,
                overwrite=True,
                trim_still_leading=True,
                still_keep_margin=bad_margin,  # type: ignore[arg-type]
            )
    assert sentinel.exists()
    assert sentinel.read_text() == "do not delete"


def test_create_tar_archive_safety(tmp_path):
    src = tmp_path / "dataset"
    src.mkdir()
    (src / "info.json").write_text("{}")

    # Refuse self-inclusion
    with pytest.raises(ValueError, match="inside source directory"):
        _create_tar_archive(src, src / "self.tar")

    tar_path = tmp_path / "dataset.tar"
    _create_tar_archive(src, tar_path)
    assert tar_path.exists()

    # Refuse overwriting existing archive when overwrite=False
    with pytest.raises(FileExistsError):
        _create_tar_archive(src, tar_path, overwrite=False)

    # Allow overwrite when overwrite=True
    (src / "extra.txt").write_text("hello")
    _create_tar_archive(src, tar_path, overwrite=True)
    with tarfile.open(tar_path, "r") as tf:
        assert "dataset/extra.txt" in tf.getnames()


def test_cli_main_negative_max_dropped_ticks(tmp_path, monkeypatch):
    captured: dict = {}

    def _fake_convert(**kwargs):
        captured.update(kwargs)
        return {
            "output_dir": str(kwargs["output_dir"]),
            "repo_id": kwargs["repo_id"],
            "num_episodes": 1,
            "num_frames": 10,
            "trimmed_frames": 0,
            "skipped": [],
            "archive_path": None,
            "elapsed_s": 0.1,
        }

    monkeypatch.setattr(conv_mod, "convert_hdf5_to_lerobot", _fake_convert)
    rc = main(
        [
            "--input-dir",
            str(tmp_path / "in"),
            "--output-dir",
            str(tmp_path / "out"),
            "--max-dropped-ticks",
            "-1",
            "--encoder-queue-maxsize",
            "16",
        ]
    )
    assert rc == 0
    assert captured["max_dropped_ticks"] is None
    assert captured["encoder_queue_maxsize"] == 16
    assert captured["trim_still_leading"] is False
    assert captured["still_arm_eps"] == pytest.approx(0.015)
    assert captured["still_gripper_eps"] == pytest.approx(0.002)
    assert captured["still_keep_margin"] == 2


def test_cli_arg_parser_trim_still_leading_defaults_and_overrides(tmp_path):
    parser = _build_arg_parser()
    defaults = parser.parse_args(
        ["--input-dir", str(tmp_path / "in"), "--output-dir", str(tmp_path / "out")]
    )
    assert defaults.trim_still_leading is False
    assert defaults.still_arm_eps == pytest.approx(0.015)
    assert defaults.still_gripper_eps == pytest.approx(0.002)
    assert defaults.still_keep_margin == 2

    parsed = parser.parse_args(
        [
            "--input-dir",
            str(tmp_path / "in"),
            "--output-dir",
            str(tmp_path / "out"),
            "--trim-still-leading",
            "--still-arm-eps",
            "0.03",
            "--still-gripper-eps",
            "0.005",
            "--still-keep-margin",
            "4",
        ]
    )
    assert parsed.trim_still_leading is True
    assert parsed.still_arm_eps == pytest.approx(0.03)
    assert parsed.still_gripper_eps == pytest.approx(0.005)
    assert parsed.still_keep_margin == 4
