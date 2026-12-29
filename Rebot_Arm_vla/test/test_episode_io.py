"""Unit tests for B601-RS HDF5 episode IO and validation (no ROS/camera required)."""

from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPTS) not in sys.path:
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


def test_inspect_flags_dropped_ticks_and_high_sync_skew(tmp_path):
    def _write_case(name: str, dropped_ticks: int, max_skew_ms: float) -> dict:
        out = tmp_path / name
        samples = [_sample(1.0 + i * 0.05, 50 + i * 10, i * 0.02) for i in range(4)]
        for s in samples:
            s['sync_skew_ms'] = max_skew_ms
        meta = {
            'task': 'test',
            'fps': 20.0,
            'camera_names': ['cam_ext', 'cam_wrist'],
            'tactile_names': [],
            'dropped_ticks': dropped_ticks,
        }
        save_episode_hdf5(out, samples, meta, compression='none')
        return inspect_hdf5(out)

    # dropped_ticks > 0 only
    rep_drop = _write_case('drop_only.hdf5', dropped_ticks=5, max_skew_ms=25.0)
    assert any('5 tick bị drop' in issue for issue in rep_drop['issues'])
    assert not any('lệch đồng bộ' in issue for issue in rep_drop['issues'])

    # max_sync_skew_ms > 100.0 only
    rep_skew = _write_case('skew_only.hdf5', dropped_ticks=0, max_skew_ms=150.5)
    assert not any('tick bị drop' in issue for issue in rep_skew['issues'])
    assert any('150.5 ms > 100.0 ms' in issue for issue in rep_skew['issues'])

    # boundary (0, 100.0) passes cleanly
    rep_ok = _write_case('boundary_ok.hdf5', dropped_ticks=0, max_skew_ms=100.0)
    assert rep_ok['issues'] == []

    # (327, 312.3) flags both issues
    rep_both = _write_case('both_bad.hdf5', dropped_ticks=327, max_skew_ms=312.3)
    assert any('327 tick bị drop' in issue for issue in rep_both['issues'])
    assert any('312.3 ms > 100.0 ms' in issue for issue in rep_both['issues'])

    # custom max_sync_skew_ms threshold
    custom_path = tmp_path / 'custom_thresh.hdf5'
    samples = [_sample(1.0 + i * 0.05, 50 + i * 10, i * 0.02) for i in range(4)]
    for s in samples:
        s['sync_skew_ms'] = 45.0
    save_episode_hdf5(
        custom_path,
        samples,
        {'task': 'test', 'fps': 20.0, 'camera_names': ['cam_ext', 'cam_wrist'], 'tactile_names': []},
        compression='none',
    )
    assert inspect_hdf5(custom_path, max_sync_skew_ms=50.0)['issues'] == []
    assert any('45.0 ms > 30.0 ms' in i for i in inspect_hdf5(custom_path, max_sync_skew_ms=30.0)['issues'])


def test_inspect_handles_invalid_and_missing_attrs(tmp_path):
    base = tmp_path / 'base.hdf5'
    samples = [_sample(1.0 + i * 0.05, 50 + i * 10, i * 0.02) for i in range(4)]
    meta = {'task': 'test', 'fps': 20.0, 'camera_names': ['cam_ext', 'cam_wrist'], 'tactile_names': []}
    save_episode_hdf5(base, samples, meta, compression='none')

    # Legacy HDF5 without dropped_ticks / max_sync_skew_ms attrs passes cleanly
    with h5py.File(base, 'r+') as root:
        del root.attrs['dropped_ticks']
        del root.attrs['max_sync_skew_ms']
    assert inspect_hdf5(base)['issues'] == []

    # Invalid max_sync_skew_ms values
    for bad_skew, expected_substr in [
        (float('nan'), 'không hữu hạn'),
        (float('inf'), 'không hữu hạn'),
        (float('-inf'), 'không hữu hạn'),
        (-1.5, 'âm không hợp lệ'),
        ('oops', 'không hợp lệ'),
        (True, 'không hợp lệ'),
    ]:
        with h5py.File(base, 'r+') as root:
            root.attrs['max_sync_skew_ms'] = bad_skew
            if 'dropped_ticks' in root.attrs:
                del root.attrs['dropped_ticks']
        issues = inspect_hdf5(base)['issues']
        assert any('max_sync_skew_ms' in i or 'đồng bộ' in i for i in issues), (bad_skew, issues)
        assert any(expected_substr in i for i in issues), (bad_skew, issues)

    # Invalid dropped_ticks values
    for bad_drop, expected_substr in [
        (-2, 'âm không hợp lệ'),
        (float('nan'), 'không hữu hạn'),
        (1.5, 'không phải số nguyên'),
        ('oops', 'không hợp lệ'),
        (True, 'không hợp lệ'),
    ]:
        with h5py.File(base, 'r+') as root:
            root.attrs['dropped_ticks'] = bad_drop
            root.attrs['max_sync_skew_ms'] = 10.0
        issues = inspect_hdf5(base)['issues']
        assert any('dropped_ticks' in i for i in issues), (bad_drop, issues)
        assert any(expected_substr in i for i in issues), (bad_drop, issues)


def test_save_episode_preserves_nan_max_sync_skew(tmp_path):
    out = tmp_path / 'nan_skew.hdf5'
    samples = [_sample(1.0 + i * 0.05, 50 + i * 10, i * 0.02) for i in range(4)]
    samples[0]['sync_skew_ms'] = 5.0
    samples[1]['sync_skew_ms'] = float('nan')
    meta = {'task': 'test', 'fps': 20.0, 'camera_names': ['cam_ext', 'cam_wrist'], 'tactile_names': []}
    save_episode_hdf5(out, samples, meta, compression='none')
    with h5py.File(out, 'r') as root:
        assert np.isnan(root.attrs['max_sync_skew_ms'])
    issues = inspect_hdf5(out)['issues']
    assert any('không hữu hạn' in i for i in issues)
