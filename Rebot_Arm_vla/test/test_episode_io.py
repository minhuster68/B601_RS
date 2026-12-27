"""Unit tests for B601-RS HDF5 episode IO and validation (no ROS/camera required)."""

from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from episode_io import (
    JOINT_NAMES,
    image_msg_to_rgb,
    inspect_hdf5,
    next_episode_index,
    parse_named_topics,
    save_episode_hdf5,
)


def make_msg(array: np.ndarray, encoding: str, pad_bytes: int = 0) -> SimpleNamespace:
    height, width, channels = array.shape
    row_bytes = width * channels
    step = row_bytes + pad_bytes
    padded = np.zeros((height, step), dtype=np.uint8)
    padded[:, :row_bytes] = array.reshape((height, row_bytes))
    return SimpleNamespace(
        height=height, width=width, step=step, encoding=encoding, data=padded.tobytes()
    )


def test_image_msg_to_rgb_handles_encodings_and_stride():
    rgb = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    np.testing.assert_array_equal(image_msg_to_rgb(make_msg(rgb, 'rgb8', pad_bytes=5)), rgb)
    bgr = rgb[:, :, ::-1].copy()
    np.testing.assert_array_equal(image_msg_to_rgb(make_msg(bgr, 'bgr8', pad_bytes=3)), rgb)
    alpha = np.full((1, 2, 1), 255, dtype=np.uint8)
    bgra = np.concatenate([bgr, alpha], axis=2)
    np.testing.assert_array_equal(image_msg_to_rgb(make_msg(bgra, 'bgra8')), rgb)
    with pytest.raises(ValueError, match='Unsupported'):
        image_msg_to_rgb(make_msg(rgb, 'mono8'))


def test_parse_named_topics_and_next_index(tmp_path):
    assert parse_named_topics('') == []
    assert parse_named_topics('cam_ext:/cam_ext/color/image_raw, cam_wrist:/cam_wrist/color/image_raw') == [
        ('cam_ext', '/cam_ext/color/image_raw'),
        ('cam_wrist', '/cam_wrist/color/image_raw'),
    ]
    with pytest.raises(ValueError):
        parse_named_topics('dup:/a,dup:/b')
    assert next_episode_index(tmp_path) == 0
    (tmp_path / 'episode_0000.hdf5').touch()
    (tmp_path / 'episode_0003.hdf5').touch()
    assert next_episode_index(tmp_path) == 4


def _sample(t: float, val: int, q_val: float, with_tactile: bool = False):
    rng = np.full((8, 12, 3), val, dtype=np.uint8)
    item = {
        'time': t,
        'qpos': np.full(7, q_val, dtype=np.float32),
        'qvel': np.zeros(7, dtype=np.float32),
        'action': np.full(7, q_val + 0.01, dtype=np.float32),
        'action_is_hold': [False, False],
        'images': {'cam_ext': rng, 'cam_wrist': rng},
        'tactile': {},
        'sync_skew_ms': 4.5,
    }
    if with_tactile:
        tac = np.full((6, 6, 3), val + 5, dtype=np.uint8)
        item['tactile'] = {'tactile_left': tac, 'tactile_right': tac}
    return item


def test_save_and_inspect_two_cameras_plus_tactile_and_backgrounds(tmp_path):
    out = tmp_path / 'episode_0000.hdf5'
    samples = [_sample(10.0 + i * 0.05, 50 + i * 10, i * 0.02, with_tactile=True) for i in range(4)]
    bgs = {
        'tactile_left': np.full((6, 6, 3), 12, dtype=np.uint8),
        'tactile_right': np.full((6, 6, 3), 15, dtype=np.uint8),
    }
    meta = {
        'task': 'gear_insert',
        'language_instruction': 'insert two gears onto pegs',
        'fps': 20.0,
        'teleop_mode': 'leader',
        'joint_names': list(JOINT_NAMES),
        'camera_names': ['cam_ext', 'cam_wrist'],
        'tactile_names': ['tactile_left', 'tactile_right'],
        'dropped_ticks': 0,
    }
    save_episode_hdf5(out, samples, meta, backgrounds=bgs, compression='lzf')
    with pytest.raises(FileExistsError):
        save_episode_hdf5(out, samples, meta)

    report = inspect_hdf5(out)
    assert report['num_frames'] == 4
    assert report['issues'] == []
    assert report['num_backgrounds'] == 2
    assert report['camera_stats']['cam_ext']['shape'] == (4, 8, 12, 3)
    assert report['tactile_stats']['tactile_left']['shape'] == (4, 6, 6, 3)
    assert report['attrs']['camera_names'] == ['cam_ext', 'cam_wrist']
    assert report['attrs']['tactile_names'] == ['tactile_left', 'tactile_right']
    with h5py.File(out, 'r') as root:
        np.testing.assert_allclose(root['timestamps'], [0.0, 0.05, 0.10, 0.15])
        assert 'bg_tactile_left' in root['observations/tactile']


def test_inspect_flags_frozen_frames_and_nans(tmp_path):
    out = tmp_path / 'episode_bad.hdf5'
    samples = [_sample(1.0 + i * 0.05, 80, 0.1) for i in range(4)]
    samples[2]['qpos'][0] = float('nan')
    meta = {
        'task': 'test',
        'fps': 20.0,
        'camera_names': ['cam_ext', 'cam_wrist'],
        'tactile_names': [],
    }
    save_episode_hdf5(out, samples, meta, compression='none')
    report = inspect_hdf5(out)
    assert report['has_non_finite'] is True
    assert any('NaN/Inf' in issue for issue in report['issues'])
    assert any('đơ hình' in issue for issue in report['issues'])
