"""Tests for B601-RS VLA closed-loop inference stack (common, safety, launch, worker e2e)."""

from __future__ import annotations

import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import sys
import threading
import time
import types

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PKG_ROOT / 'scripts'
LAUNCH_PATH = PKG_ROOT / 'launch' / 'run_policy.launch.py'
WORKER_PATH = SCRIPTS_DIR / 'policy_worker.py'

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import policy_common  # noqa: E402
from policy_common import (  # noqa: E402
    JOINT_NAMES,
    MAX_HEADER_BYTES,
    MAX_PAYLOAD_BYTES,
    AsyncActionChunkQueue,
    SafetyController,
    image_msg_to_rgb,
    read_frame,
    validate_checkpoint_dir,
    write_frame,
)
import policy_runner  # noqa: E402
from policy_runner import (  # noqa: E402
    PolicyWorkerClient,
    _create_runner_node_class,
    _validate_args,
    build_parser,
    parse_named_topics,
    parse_rename_map,
    reorder_joint_state,
)
import policy_worker  # noqa: E402


def _make_launch_stubs() -> dict[str, types.ModuleType]:
    class _Dummy:
        def __init__(self, *args, **kwargs):
            pass

    ament_pkg = types.ModuleType('ament_index_python')
    ament_packages = types.ModuleType('ament_index_python.packages')
    ament_packages.get_package_prefix = lambda _name: '/tmp'
    ament_packages.get_package_share_directory = lambda _name: '/tmp'

    launch_pkg = types.ModuleType('launch')
    launch_pkg.LaunchDescription = _Dummy

    launch_actions = types.ModuleType('launch.actions')
    for attr in (
        'DeclareLaunchArgument',
        'ExecuteProcess',
        'IncludeLaunchDescription',
        'LogInfo',
        'OpaqueFunction',
        'RegisterEventHandler',
        'TimerAction',
    ):
        setattr(launch_actions, attr, _Dummy)

    launch_event_handlers = types.ModuleType('launch.event_handlers')
    launch_event_handlers.OnShutdown = _Dummy

    launch_sources = types.ModuleType('launch.launch_description_sources')
    launch_sources.PythonLaunchDescriptionSource = _Dummy

    launch_substitutions = types.ModuleType('launch.substitutions')
    launch_substitutions.LaunchConfiguration = _Dummy

    launch_ros = types.ModuleType('launch_ros')
    launch_ros_actions = types.ModuleType('launch_ros.actions')
    launch_ros_actions.Node = _Dummy

    yaml_mod = types.ModuleType('yaml')
    yaml_mod.safe_load = lambda *_a, **_kw: {}
    yaml_mod.safe_dump = lambda *_a, **_kw: ''

    return {
        'ament_index_python': ament_pkg,
        'ament_index_python.packages': ament_packages,
        'launch': launch_pkg,
        'launch.actions': launch_actions,
        'launch.event_handlers': launch_event_handlers,
        'launch.launch_description_sources': launch_sources,
        'launch.substitutions': launch_substitutions,
        'launch_ros': launch_ros,
        'launch_ros.actions': launch_ros_actions,
        'yaml': yaml_mod,
    }


def _load_launch_module():
    stubs = _make_launch_stubs()
    inserted: list[str] = []
    try:
        for name, mod in stubs.items():
            if name in sys.modules:
                continue
            try:
                importlib.import_module(name)
            except ImportError:
                sys.modules[name] = mod
                inserted.append(name)
        spec = importlib.util.spec_from_file_location('run_policy_launch_test', LAUNCH_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name in inserted:
            sys.modules.pop(name, None)


class _FakeImage:
    def __init__(self, height: int, width: int, step: int, encoding: str, data: bytes) -> None:
        self.height = height
        self.width = width
        self.step = step
        self.encoding = encoding
        self.data = data


# ---------------------------------------------------------------------------
# Binary IPC framing tests
# ---------------------------------------------------------------------------


def test_ipc_roundtrip_multiple_blobs():
    buf = io.BytesIO()
    b1 = b'\x01\x02\x03\x04'
    b2 = bytes(range(16))
    header = {
        'op': 'predict',
        'blobs': [
            {'key': 'cam_ext', 'nbytes': len(b1)},
            {'key': 'cam_wrist', 'nbytes': len(b2)},
        ],
    }
    write_frame(buf, header, [b1, b2])
    write_frame(buf, {'op': 'ping'})
    buf.seek(0)

    out1 = read_frame(buf)
    assert out1 == (header, [b1, b2])
    out2 = read_frame(buf)
    assert out2 == ({'op': 'ping'}, [])
    assert read_frame(buf) is None


def test_ipc_truncated_and_malformed_errors():
    # Truncated length prefix
    with pytest.raises(EOFError):
        read_frame(io.BytesIO(b'\x00\x01'))

    # Truncated JSON header
    with pytest.raises(EOFError):
        read_frame(io.BytesIO(struct.pack('>I', 20) + b'{"op":'))

    # Truncated payload
    hdr = json.dumps({'op': 'x', 'blobs': [{'nbytes': 10}]}).encode('utf-8')
    with pytest.raises(EOFError):
        read_frame(io.BytesIO(struct.pack('>I', len(hdr)) + hdr + b'1234'))

    # Oversized header
    with pytest.raises(ValueError):
        read_frame(io.BytesIO(struct.pack('>I', MAX_HEADER_BYTES + 1)))

    # Zero-length header
    with pytest.raises(ValueError):
        read_frame(io.BytesIO(struct.pack('>I', 0)))

    # Oversized payload declaration
    oversized = json.dumps({'op': 'x', 'blobs': [{'nbytes': MAX_PAYLOAD_BYTES + 1}]}).encode()
    with pytest.raises(ValueError):
        read_frame(io.BytesIO(struct.pack('>I', len(oversized)) + oversized))

    # Malformed JSON
    with pytest.raises(ValueError):
        read_frame(io.BytesIO(struct.pack('>I', 5) + b'{bad}'))

    # Non-object JSON
    with pytest.raises(ValueError):
        read_frame(io.BytesIO(struct.pack('>I', 4) + b'[12]'))

    # Mismatched blob count / length on write
    with pytest.raises(ValueError):
        write_frame(io.BytesIO(), {'op': 'x', 'blobs': [{'nbytes': 4}]}, [b'ab'])
    with pytest.raises(ValueError):
        write_frame(io.BytesIO(), {'op': 'x'}, [b'ab'])
    with pytest.raises(ValueError):
        write_frame(io.BytesIO(), {'op': 'x', 'blobs': [{'nbytes': True}]}, [b'a'])


# ---------------------------------------------------------------------------
# SafetyController tests
# ---------------------------------------------------------------------------


def _default_limits():
    lower = np.array([-2.0, -1.5, -1.5, -2.0, -2.0, -2.0, 0.0], dtype=np.float64)
    upper = np.array([2.0, 1.5, 1.5, 2.0, 2.0, 2.0, 0.05], dtype=np.float64)
    return lower, upper


def test_safety_controller_disarmed_default_and_arm_disarm():
    lower, upper = _default_limits()
    sc = SafetyController(lower, upper, max_arm_step_rad=0.1, max_gripper_step_m=0.01)
    assert sc.armed is False
    assert sc.smooth_q is None
    assert sc.last_disarm_reason == 'startup'

    q = np.array([0.1, -0.2, 0.3, 0.0, 0.5, -0.4, 0.02])
    cmd, hold_a, hold_g, info = sc.step(q + 0.5, q)
    assert hold_a is True and hold_g is True
    assert info['armed'] is False
    assert np.allclose(cmd, q)

    anchor = sc.arm(q)
    assert sc.armed is True
    assert sc.last_disarm_reason is None
    assert np.allclose(anchor, q)

    # Disarm returns hold
    sc.disarm('manual')
    cmd2, hold_a2, hold_g2, info2 = sc.step(q + 0.2, q)
    assert hold_a2 is True and hold_g2 is True
    assert info2['reason'] == 'manual'
    assert np.allclose(cmd2, q)


def test_safety_controller_slew_rate_and_clamp():
    lower, upper = _default_limits()
    sc = SafetyController(lower, upper, max_arm_step_rad=0.15, max_gripper_step_m=0.015)
    q = np.zeros(7)
    sc.arm(q)

    target = np.array([1.0, -1.0, 5.0, 0.05, 0.0, -0.5, 0.1])
    cmd, hold_a, hold_g, info = sc.step(target, q)
    assert hold_a is False and hold_g is False
    assert info['clamped'] is True
    assert info['rate_limited'] is True
    expected = np.array([0.15, -0.15, 0.15, 0.05, 0.0, -0.15, 0.015])
    assert np.allclose(cmd, expected)

    # Drive to saturation; must stay strictly within [lower, upper].
    for _ in range(50):
        cmd, hold_a, hold_g, _ = sc.step(target, cmd)
        assert not hold_a and not hold_g
    assert np.all(cmd >= lower) and np.all(cmd <= upper)
    assert np.isclose(cmd[2], upper[2])
    assert np.isclose(cmd[6], upper[6])


def test_safety_controller_non_finite_auto_disarm():
    lower, upper = _default_limits()
    sc = SafetyController(lower, upper)
    q = np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.01])

    # Non-finite qpos before arming falls back to midpoint
    cmd, hold_a, hold_g, info = sc.step(q, np.array([np.nan, 0, 0, 0, 0, 0, 0]))
    assert hold_a and hold_g
    assert info['reason'] == 'non_finite_qpos'
    assert np.allclose(cmd, 0.5 * (lower + upper))

    # Non-finite action while armed auto-disarms and returns clamped current qpos
    sc.arm(q)
    cmd2, hold_a2, hold_g2, info2 = sc.step(np.array([0.0, np.inf, 0, 0, 0, 0, 0]), q)
    assert sc.armed is False
    assert hold_a2 and hold_g2
    assert info2['reason'] == 'non_finite_action'
    assert np.allclose(cmd2, q)

    # Non-finite qpos while armed falls back to smooth_q
    sc.arm(q)
    cmd3, hold_a3, hold_g3, info3 = sc.step(q, np.array([0.0, -np.inf, 0, 0, 0, 0, 0]))
    assert sc.armed is False
    assert hold_a3 and hold_g3
    assert info3['reason'] == 'non_finite_qpos'
    assert np.allclose(cmd3, q)


def test_safety_controller_abort_on_large_jump():
    lower, upper = _default_limits()
    q = np.zeros(7)
    big_action = np.array([1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # abort_on_large_jump=False -> slew-limited without disarming
    sc_soft = SafetyController(
        lower, upper, max_arm_step_rad=0.1, max_action_jump_rad=1.0, abort_on_large_jump=False
    )
    sc_soft.arm(q)
    cmd, hold_a, hold_g, info = sc_soft.step(big_action, q)
    assert sc_soft.armed is True
    assert not hold_a and not hold_g
    assert np.isclose(cmd[0], 0.1)
    assert np.isclose(info['raw_jump_rad'], 1.5)

    # abort_on_large_jump=True -> disarms and holds
    sc_hard = SafetyController(
        lower, upper, max_arm_step_rad=0.1, max_action_jump_rad=1.0, abort_on_large_jump=True
    )
    sc_hard.arm(q)
    cmd2, hold_a2, hold_g2, info2 = sc_hard.step(big_action, q)
    assert sc_hard.armed is False
    assert hold_a2 and hold_g2
    assert info2['reason'].startswith('large_jump:')
    assert np.allclose(cmd2, q)


def test_safety_controller_invalid_init():
    lower, upper = _default_limits()
    with pytest.raises(ValueError):
        SafetyController(upper, lower)
    with pytest.raises(ValueError):
        SafetyController(lower, upper, max_arm_step_rad=0.0)
    with pytest.raises(ValueError):
        SafetyController(lower, upper, max_gripper_step_m=float('nan'))
    with pytest.raises(ValueError):
        SafetyController(lower, upper, max_arm_lead_rad=0.0)
    with pytest.raises(ValueError):
        SafetyController(lower, upper, max_gripper_lead_m=-0.01)


def test_safety_controller_defaults_and_anti_windup():
    lower, upper = _default_limits()
    sc = SafetyController(lower, upper)
    assert sc.max_arm_step_rad == pytest.approx(0.04)
    assert sc.max_gripper_step_m == pytest.approx(0.005)
    assert sc.max_arm_lead_rad == pytest.approx(0.15)
    assert sc.max_gripper_lead_m == pytest.approx(0.015)

    # Robot stuck at q=0 while policy commands far away: smooth_q must not wind up beyond lead.
    q_stuck = np.zeros(7)
    target = np.array([1.0, -1.0, 0.5, 0.0, 0.0, 0.0, 0.04])
    sc.arm(q_stuck)
    for _ in range(25):
        cmd, hold_a, hold_g, info = sc.step(target, q_stuck)
        assert not hold_a and not hold_g
    assert info['lead_limited'] is True
    assert np.allclose(cmd[:6], np.array([0.15, -0.15, 0.15, 0.0, 0.0, 0.0]))
    assert np.isclose(cmd[6], 0.015)
    # One-step check uses 0.04 rad arm / 0.005 m gripper defaults.
    sc2 = SafetyController(lower, upper)
    sc2.arm(q_stuck)
    cmd_step, _, _, _ = sc2.step(target, q_stuck)
    assert np.allclose(cmd_step[:6], np.array([0.04, -0.04, 0.04, 0.0, 0.0, 0.0]))
    assert np.isclose(cmd_step[6], 0.005)


# ---------------------------------------------------------------------------
# image_msg_to_rgb tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('encoding', ['rgb8', 'bgr8', 'rgba8', 'bgra8', 'mono8'])
def test_image_msg_to_rgb_encodings_and_padding(encoding: str):
    h, w = 2, 3
    if encoding == 'mono8':
        src = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
        expected = np.repeat(src[:, :, None], 3, axis=2)
        channels = 1
    else:
        expected = np.array(
            [
                [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
                [[11, 22, 33], [44, 55, 66], [77, 88, 99]],
            ],
            dtype=np.uint8,
        )
        if encoding == 'rgb8':
            src = expected
            channels = 3
        elif encoding == 'bgr8':
            src = expected[:, :, ::-1]
            channels = 3
        elif encoding == 'rgba8':
            alpha = np.full((h, w, 1), 255, dtype=np.uint8)
            src = np.concatenate([expected, alpha], axis=2)
            channels = 4
        else:  # bgra8
            alpha = np.full((h, w, 1), 255, dtype=np.uint8)
            src = np.concatenate([expected[:, :, ::-1], alpha], axis=2)
            channels = 4

    pad = 5
    row_bytes = src.reshape(h, w * channels)
    padded = np.concatenate([row_bytes, np.full((h, pad), 123, dtype=np.uint8)], axis=1)
    msg = _FakeImage(h, w, w * channels + pad, encoding, padded.tobytes())
    out = image_msg_to_rgb(msg)
    assert out.shape == (h, w, 3)
    assert out.dtype == np.uint8
    assert out.flags['C_CONTIGUOUS']
    assert np.array_equal(out, expected)


def test_image_msg_to_rgb_invalid():
    with pytest.raises(ValueError):
        image_msg_to_rgb(_FakeImage(2, 2, 6, 'yuv422', b'\x00' * 12))
    with pytest.raises(ValueError):
        image_msg_to_rgb(_FakeImage(2, 2, 4, 'rgb8', b'\x00' * 8))
    with pytest.raises(ValueError):
        image_msg_to_rgb(_FakeImage(2, 2, 6, 'rgb8', b'\x00' * 5))


# ---------------------------------------------------------------------------
# Checkpoint validation tests
# ---------------------------------------------------------------------------


def test_validate_checkpoint_dir(tmp_path: Path):
    ckpt = tmp_path / 'valid_ckpt'
    ckpt.mkdir()
    for name in policy_common.REQUIRED_CHECKPOINT_FILES:
        (ckpt / name).write_text('{}', encoding='utf-8')
    assert validate_checkpoint_dir(ckpt) == ckpt.resolve()

    # Missing file
    missing_dir = tmp_path / 'incomplete'
    missing_dir.mkdir()
    (missing_dir / 'config.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='model.safetensors'):
        validate_checkpoint_dir(missing_dir)

    # .tar archive
    tar_file = tmp_path / 'ckpt.tar'
    tar_file.write_bytes(b'fake')
    with pytest.raises(ValueError, match='tar'):
        validate_checkpoint_dir(tar_file)

    tar_gz_file = tmp_path / 'ckpt.tar.gz'
    tar_gz_file.write_bytes(b'fake')
    with pytest.raises(ValueError, match='tar'):
        validate_checkpoint_dir(tar_gz_file)

    # Missing path
    with pytest.raises(ValueError):
        validate_checkpoint_dir(tmp_path / 'does_not_exist')


# ---------------------------------------------------------------------------
# run_policy.launch.py helper tests
# ---------------------------------------------------------------------------


def test_launch_helpers():
    launch_mod = _load_launch_module()

    # speed_override
    assert math.isinf(launch_mod.speed_override('hardware'))
    assert launch_mod.speed_override('0.8') == pytest.approx(0.8)
    with pytest.raises(ValueError):
        launch_mod.speed_override('0')
    with pytest.raises(ValueError):
        launch_mod.speed_override('-1.0')
    with pytest.raises(ValueError):
        launch_mod.speed_override('nan')

    # resolve_rviz
    assert launch_mod.resolve_rviz('true', display='') is True
    assert launch_mod.resolve_rviz('false', display=':0') is False
    assert launch_mod.resolve_rviz('auto', display=':0') is True
    assert launch_mod.resolve_rviz('auto', display='') is False
    with pytest.raises(ValueError):
        launch_mod.resolve_rviz('maybe')

    # _build_runner_shell_cmd forwards ROS env vars and expands ~ / file://~
    env = {
        'ROS_DOMAIN_ID': '42',
        'ROS_LOCALHOST_ONLY': '1',
        'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp',
        'CYCLONEDDS_URI': 'file://~/cyclonedds.xml',
        'FASTRTPS_DEFAULT_PROFILES_FILE': '~/fastdds.xml',
    }
    cmd = launch_mod._build_runner_shell_cmd(
        Path('/ws/install/setup.bash'),
        ['ros2', 'run', 'rebot_arm_vla', 'policy_runner.py', '--checkpoint', '/ckpt'],
        env=env,
        pause_on_error=True,
    )
    home = str(Path.home())
    assert 'unset PYTHONNOUSERSITE' in cmd
    assert 'export ROS_DOMAIN_ID=42' in cmd
    assert 'export ROS_LOCALHOST_ONLY=1' in cmd
    assert 'export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp' in cmd
    assert f'export CYCLONEDDS_URI=file://{home}/cyclonedds.xml' in cmd
    assert f'export FASTRTPS_DEFAULT_PROFILES_FILE={home}/fastdds.xml' in cmd
    assert 'source /opt/ros/humble/setup.bash' in cmd
    assert 'source /ws/install/setup.bash' in cmd
    assert 'Nhấn Enter để đóng cửa sổ' in cmd


# ---------------------------------------------------------------------------
# End-to-end real ACTPolicy + policy_worker.py subprocess test (lerobot env)
# ---------------------------------------------------------------------------


def test_real_act_policy_worker_roundtrip(tmp_path: Path):
    try:
        import torch
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    except ImportError as exc:
        pytest.skip(f'LeRobot/PyTorch policy environment unavailable: {exc}')

    ckpt_dir = tmp_path / 'ckpt'
    ckpt_dir.mkdir()
    cfg = ACTConfig(
        input_features={
            'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(7,)),
            'observation.images.cam_ext': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            'observation.images.cam_wrist': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        },
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        dim_model=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        chunk_size=4,
        n_action_steps=4,
        pretrained_backbone_weights=None,
        device='cpu',
    )
    policy = get_policy_class(cfg.type)(cfg)
    stats = {
        'observation.state': {'mean': torch.zeros(7), 'std': torch.ones(7)},
        'observation.images.cam_ext': {'mean': torch.zeros(3, 1, 1), 'std': torch.ones(3, 1, 1)},
        'observation.images.cam_wrist': {'mean': torch.zeros(3, 1, 1), 'std': torch.ones(3, 1, 1)},
        'action': {'mean': torch.zeros(7), 'std': torch.ones(7)},
    }
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    policy.save_pretrained(str(ckpt_dir))
    pre.save_pretrained(str(ckpt_dir))
    post.save_pretrained(str(ckpt_dir))

    rng = np.random.default_rng(0)
    images = {
        'observation.images.cam_ext': rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8),
        'observation.images.cam_wrist': rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8),
    }
    qpos = np.linspace(-0.2, 0.2, len(JOINT_NAMES), dtype=np.float32)

    for te_coeff in (None, 0.01):
        with PolicyWorkerClient(sys.executable, WORKER_PATH) as client:
            info = client.init(
                ckpt_dir,
                device='cpu',
                use_amp=False,
                temporal_ensemble_coeff=te_coeff,
            )
            assert info['ok'] is True
            assert info['policy_type'] == 'act'
            assert info['device'] == 'cpu'
            assert info['chunk_size'] == 4
            assert info['n_action_steps'] == (1 if te_coeff is not None else 4)
            assert info['temporal_ensemble_coeff'] == te_coeff
            assert set(info['expected_image_keys']) == {
                'observation.images.cam_ext',
                'observation.images.cam_wrist',
            }

            for _ in range(5):
                action, infer_ms = client.predict(qpos, images)
                assert action.shape == (7,)
                assert np.isfinite(action).all()
                assert infer_ms >= 0.0

            client.reset()
            action_after, _ = client.predict(qpos, images)
            assert action_after.shape == (7,)
            assert np.isfinite(action_after).all()

            # Negative IPC validation: invalid n_action_steps > chunk_size rejected cleanly.
            exit_code = client.close()
            assert exit_code == 0

    # Test rename_map through baked-in rename_observations_processor (no double-rename)
    # AND mismatched image keys failing fast with clear ValueError.
    rename_map = {
        'observation.images.front': 'observation.images.cam_ext',
        'observation.images.wrist': 'observation.images.cam_wrist',
    }
    renamed_images = {
        'observation.images.front': images['observation.images.cam_ext'],
        'observation.images.wrist': images['observation.images.cam_wrist'],
    }
    with PolicyWorkerClient(sys.executable, WORKER_PATH) as client:
        info = client.init(
            ckpt_dir,
            device='cpu',
            use_amp=False,
            rename_map=rename_map,
        )
        assert info['ok'] is True
        action_r, _ = client.predict(qpos, renamed_images)
        assert action_r.shape == (7,) and np.isfinite(action_r).all()
        with pytest.raises(RuntimeError, match='Image keys mismatch'):
            client.predict(qpos, {'observation.images.wrong': images['observation.images.cam_ext']})
        with pytest.raises(RuntimeError, match='Per-request rename_map override'):
            client.predict(qpos, renamed_images, rename_map={'a': 'b'})
        assert client.close() == 0

    # Test n_action_steps > chunk_size rejected by worker init.
    with PolicyWorkerClient(sys.executable, WORKER_PATH) as client:
        with pytest.raises(RuntimeError, match='n_action_steps'):
            client.init(ckpt_dir, device='cpu', use_amp=False, n_action_steps=99)
        client.close()


# ---------------------------------------------------------------------------
# Runner node safety/race/timeout tests (lightweight ROS stubs)
# ---------------------------------------------------------------------------


class _FakeStamp:
    def __init__(self, sec: int = 0, nanosec: int = 0) -> None:
        self.sec = sec
        self.nanosec = nanosec


class _FakeHeader:
    def __init__(self, sec: int = 0, nanosec: int = 0) -> None:
        self.stamp = _FakeStamp(sec, nanosec)


class _FakeMsg:
    def __init__(self) -> None:
        self.header = _FakeHeader()
        self.name: list[str] = []
        self.position: list[float] = []
        self.joint_names: list[str] = []
        self.positions: list[float] = []
        self.hold_arm = True
        self.hold_gripper = True


class _FakeTime:
    def __init__(self, ns: int) -> None:
        self.nanoseconds = ns

    @classmethod
    def from_msg(cls, stamp: _FakeStamp) -> '_FakeTime':
        return cls(stamp.sec * 1_000_000_000 + stamp.nanosec)

    def to_msg(self) -> _FakeStamp:
        sec, nsec = divmod(self.nanoseconds, 1_000_000_000)
        return _FakeStamp(sec, nsec)

    def __sub__(self, other: '_FakeTime') -> '_FakeTime':
        return _FakeTime(self.nanoseconds - other.nanoseconds)


class _FakeClock:
    def __init__(self, now_s: float = 100.0) -> None:
        self.now_ns = int(now_s * 1e9)

    def now(self) -> _FakeTime:
        return _FakeTime(self.now_ns)


class _FakeLogger:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, msg: str, **_kw) -> None:
        self.warnings.append(msg)


class _FakePub:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    def publish(self, msg: Any) -> None:
        self.messages.append(msg)


class _FakeNodeBase:
    def __init__(self, _name: str) -> None:
        self._clock = _FakeClock()
        self._logger = _FakeLogger()

    def get_clock(self) -> _FakeClock:
        return self._clock

    def get_logger(self) -> _FakeLogger:
        return self._logger

    def create_subscription(self, *_a, **_kw) -> None:
        pass

    def create_publisher(self, *_a, **_kw) -> _FakePub:
        return _FakePub()

    def create_service(self, *_a, **_kw) -> None:
        pass

    def create_timer(self, *_a, **_kw) -> None:
        pass


class _FakeWorker:
    def __init__(self) -> None:
        self.alive = True
        self.reset_fn = lambda: None
        self.predict_fn = lambda _q, _imgs: (np.zeros(7, dtype=np.float64), 5.0)

    def is_alive(self) -> bool:
        return self.alive

    def reset(self) -> None:
        self.reset_fn()

    def predict(self, qpos: np.ndarray, images: dict[str, np.ndarray]):
        return self.predict_fn(qpos, images)


def _make_runner_node(
    *,
    dry_run: bool = False,
    auto_preview: bool = False,
    abort_on_large_jump: bool = False,
    infer_timeout_s: float = 0.2,
    max_stream_age_ms: float = 250.0,
):
    enum_cls = types.SimpleNamespace(RELIABLE='reliable', BEST_EFFORT='best_effort', VOLATILE='volatile')
    node_cls = _create_runner_node_class(
        _FakeNodeBase,
        lambda **kw: kw,
        enum_cls,
        enum_cls,
        _FakeTime,
        _FakeMsg,
        _FakeMsg,
        _FakeMsg,
        _FakeMsg,
    )
    args = types.SimpleNamespace(
        image_qos='reliable',
        tactile_qos='best_effort',
        joint_topic='/joint_states',
        command_topic='/vla_joint_controller/commands',
        target_topic='/vla/target_joint_states',
        publish_hz=50.0,
        fps=20.0,
        max_stream_age_ms=max_stream_age_ms,
        infer_timeout_s=infer_timeout_s,
        dry_run=dry_run,
        auto_preview=auto_preview,
    )
    lower, upper = _default_limits()
    safety = SafetyController(lower, upper, abort_on_large_jump=abort_on_large_jump)
    worker = _FakeWorker()
    node = node_cls(args, worker, safety, [('cam_ext', '/cam_ext')], [], {})
    # Populate fresh streams.
    now = time.monotonic()
    node.latest_images['cam_ext'] = (np.zeros((8, 8, 3), dtype=np.uint8), now)
    node.latest_qpos = (np.zeros(7, dtype=np.float64), now)
    return node, worker


def test_set_armed_race_with_hold_and_shutdown():
    node, worker = _make_runner_node()
    reset_started = threading.Event()
    allow_reset_finish = threading.Event()

    def slow_reset():
        reset_started.set()
        allow_reset_finish.wait(timeout=2.0)

    worker.reset_fn = slow_reset
    result: dict[str, Any] = {}

    def arm_thread():
        result['out'] = node.set_armed(True, reason='user_arm')

    t = threading.Thread(target=arm_thread)
    t.start()
    assert reset_started.wait(timeout=1.0)
    # Concurrent set_armed(True) rejected cleanly while arming is in progress.
    ok_conc, _ = node.set_armed(True, reason='double_arm')
    assert ok_conc is False
    # HOLD arrives while worker.reset() is running!
    node.set_armed(False, reason='user_hold')
    allow_reset_finish.set()
    t.join(timeout=2.0)
    ok, msg = result['out']
    assert ok is False
    assert 'hủy' in msg
    assert node.safety.armed is False

    # Fail fast when infer_inflight is True (must not call reset).
    reset_called = False

    def flag_reset():
        nonlocal reset_called
        reset_called = True

    worker.reset_fn = flag_reset
    node.infer_inflight = True
    ok_busy, msg_busy = node.set_armed(True, reason='user_arm')
    assert ok_busy is False
    assert not reset_called
    assert 'bận' in msg_busy

    # Shutdown race during reset must not re-arm.
    node.infer_inflight = False
    reset_started.clear()
    allow_reset_finish.clear()
    worker.reset_fn = slow_reset
    t2 = threading.Thread(target=arm_thread)
    t2.start()
    assert reset_started.wait(timeout=1.0)
    node.publish_final_hold()
    allow_reset_finish.set()
    t2.join(timeout=2.0)
    assert result['out'][0] is False
    assert node.safety.armed is False


def test_hung_worker_close_does_not_deadlock(tmp_path: Path):
    hung_script = tmp_path / 'hung_worker.py'
    hung_script.write_text(
        'import sys, time\n'
        'while True:\n'
        '    data = sys.stdin.buffer.read(1)\n'
        '    if not data:\n'
        '        break\n'
        '    time.sleep(60)\n',
        encoding='utf-8',
    )
    client = PolicyWorkerClient(sys.executable, hung_script)
    req_err: list[Exception] = []

    def send_blocking():
        try:
            client.request({'op': 'predict'})
        except Exception as exc:  # noqa: BLE001
            req_err.append(exc)

    t = threading.Thread(target=send_blocking, daemon=True)
    t.start()
    time.sleep(0.15)  # Ensure send_blocking holds self._lock inside read_frame()
    t0 = time.monotonic()
    rc = client.close(timeout_s=1.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0, f'close() deadlocked or took too long: {elapsed:.2f}s'
    assert rc is not None
    assert client.is_alive() is False
    t.join(timeout=2.0)
    assert len(req_err) == 1
    with pytest.raises(RuntimeError, match='đóng'):
        client.request({'op': 'reset'})


def test_runner_timeout_error_exited_and_target_suppression():
    node, worker = _make_runner_node(abort_on_large_jump=True, infer_timeout_s=0.1)
    ok, msg = node.set_armed(True)
    assert ok is True and 'neo q=' in msg
    assert node.safety.armed is True

    # 1. infer_timeout_s triggers auto-HOLD.
    node.infer_inflight = True
    node.infer_started_at = time.monotonic() - 0.5
    node._on_publish_timer()
    assert node.safety.armed is False
    assert (node.safety.last_disarm_reason or '').startswith('infer_timeout:')

    # 2. worker_error triggers auto-HOLD and does not publish target.
    node.infer_inflight = False
    ok, _ = node.set_armed(True)
    assert ok is True
    worker.predict_fn = lambda _q, _imgs: (_ for _ in ()).throw(RuntimeError('boom'))
    node._run_infer_once(np.zeros(7), {}, node._arm_epoch)
    assert node.safety.armed is False
    assert 'worker_error:boom' in (node.safety.last_disarm_reason or '')
    assert len(node.target_pub.messages) == 0

    # 3. abort_on_large_jump rejected action must NOT publish target.
    ok, _ = node.set_armed(True)
    assert ok is True
    worker.predict_fn = lambda _q, _imgs: (np.array([1.8, 0, 0, 0, 0, 0, 0.0]), 2.0)
    node._run_infer_once(np.zeros(7), {}, node._arm_epoch)
    assert node.safety.armed is False
    assert len(node.target_pub.messages) == 0

    # 4. Stale epoch prediction (disarmed while in flight) must NOT publish target.
    ok, _ = node.set_armed(True)
    assert ok is True
    stale_epoch = node._arm_epoch
    node.set_armed(False, reason='hold_during_infer')
    worker.predict_fn = lambda _q, _imgs: (np.array([0.02, 0, 0, 0, 0, 0, 0.01]), 2.0)
    node._run_infer_once(np.zeros(7), {}, stale_epoch)
    assert len(node.target_pub.messages) == 0

    # 5. Valid armed prediction publishes target INCLUDING symmetric gripper_joint2!
    ok, _ = node.set_armed(True)
    assert ok is True
    worker.predict_fn = lambda _q, _imgs: (np.array([0.02, 0, 0, 0, 0, 0, 0.004]), 2.0)
    node._run_infer_once(np.zeros(7), {}, node._arm_epoch)
    assert len(node.target_pub.messages) == 1
    tgt = node.target_pub.messages[0]
    assert tgt.name == list(JOINT_NAMES) + ['gripper_joint2']
    assert tgt.position[-1] == pytest.approx(tgt.position[6])

    # 6. Dead worker auto-disarms with worker_exited.
    worker.alive = False
    node._on_publish_timer()
    assert node.safety.armed is False
    assert node.safety.last_disarm_reason == 'worker_exited'

    # 7. _on_joints rejects stale and future header.stamp messages.
    prev_qpos = node.latest_qpos[0].copy()
    stale_msg = _FakeMsg()
    stale_msg.header = _FakeHeader(sec=99, nanosec=0)  # 1.0s old vs clock=100.0s
    stale_msg.name = list(JOINT_NAMES)
    stale_msg.position = [0.5] * 7
    node._on_joints(stale_msg)
    assert np.allclose(node.latest_qpos[0], prev_qpos)

    future_msg = _FakeMsg()
    future_msg.header = _FakeHeader(sec=101, nanosec=0)  # 1.0s in future
    future_msg.name = list(JOINT_NAMES)
    future_msg.position = [0.5] * 7
    node._on_joints(future_msg)
    assert np.allclose(node.latest_qpos[0], prev_qpos)

    fresh_msg = _FakeMsg()
    fresh_msg.header = _FakeHeader(sec=100, nanosec=0)
    fresh_msg.name = list(JOINT_NAMES)
    fresh_msg.position = [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01]
    node._on_joints(fresh_msg)
    assert np.allclose(node.latest_qpos[0], fresh_msg.position)


# ---------------------------------------------------------------------------
# policy_worker pure-helper validation tests
# ---------------------------------------------------------------------------


def test_policy_worker_validation_helpers(tmp_path: Path):
    # temporal_ensemble_coeff rejected on non-ACT config
    smol_cfg = types.SimpleNamespace(type='smolvla', chunk_size=10, n_action_steps=5)
    with pytest.raises(ValueError, match='ACTPolicy'):
        policy_worker._validate_and_apply_init_options(smol_cfg, 0.01, None)

    # n_action_steps bounds and type checks
    act_cfg = types.SimpleNamespace(type='act', chunk_size=8, n_action_steps=8)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_init_options(act_cfg, None, 9)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_init_options(act_cfg, None, 0)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_init_options(act_cfg, None, True)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_init_options(act_cfg, -0.1, None)
    policy_worker._validate_and_apply_init_options(act_cfg, None, 4)
    assert act_cfg.n_action_steps == 4

    # horizon bound checks on diffusion and multi_task_dit (respecting n_obs_steps)
    diff_cfg = types.SimpleNamespace(type='diffusion', horizon=64, n_obs_steps=2, n_action_steps=32)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_init_options(diff_cfg, None, 64)
    policy_worker._validate_and_apply_init_options(diff_cfg, None, 63)
    assert diff_cfg.n_action_steps == 63

    dit_cfg = types.SimpleNamespace(type='multi_task_dit', horizon=32, n_obs_steps=2, n_action_steps=24)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_init_options(dit_cfg, None, 32)
    policy_worker._validate_and_apply_init_options(dit_cfg, None, 31)
    assert dit_cfg.n_action_steps == 31

    invalid_dit_cfg = types.SimpleNamespace(type='multi_task_dit', horizon=2, n_obs_steps=3, n_action_steps=1)
    with pytest.raises(ValueError, match='horizon='):
        policy_worker._validate_and_apply_init_options(invalid_dit_cfg, None, 1)

    # AMP resolution defaults False for smolvla/xvla, True for others on CUDA
    assert policy_worker._resolve_use_amp('smolvla', None, 'cuda') is False
    assert policy_worker._resolve_use_amp('xvla', None, 'cuda') is False
    assert policy_worker._resolve_use_amp('diffusion', None, 'cuda') is True
    assert policy_worker._resolve_use_amp('multi_task_dit', None, 'cuda') is True
    assert policy_worker._resolve_use_amp('act', None, 'cuda') is True
    assert policy_worker._resolve_use_amp('act', False, 'cuda') is False
    assert policy_worker._resolve_use_amp('act', True, 'cpu') is False

    # Strict positive H/W/C validation
    with pytest.raises(ValueError):
        policy_worker._decode_image_blob(
            {'key': 'cam', 'height': -1, 'width': -1, 'channels': 1}, b'\x00'
        )
    with pytest.raises(ValueError):
        policy_worker._decode_image_blob(
            {'key': 'cam', 'height': 0, 'width': 4, 'channels': 3}, b''
        )
    with pytest.raises(ValueError):
        policy_worker._decode_image_blob(
            {'key': 'cam', 'height': 2, 'width': 2, 'channels': 3}, b'\x00' * 11
        )
    with pytest.raises(ValueError):
        policy_worker._decode_image_blob(
            {'key': 'cam', 'height': True, 'width': 1, 'channels': 1}, b'\x00'
        )
    key, arr = policy_worker._decode_image_blob(
        {'key': 'cam', 'height': 2, 'width': 3, 'channels': 3}, b'\x01' * 18
    )
    assert key == 'cam' and arr.shape == (2, 3, 3)

    # _inspect_preprocessor_rename & _validate_image_keys
    ckpt_with = tmp_path / 'with_rename'
    ckpt_with.mkdir()
    (ckpt_with / 'policy_preprocessor.json').write_text(
        json.dumps(
            {
                'steps': [
                    {
                        'registry_name': 'rename_observations_processor',
                        'config': {'rename_map': {'a': 'b'}},
                    }
                ]
            }
        ),
        encoding='utf-8',
    )
    assert policy_worker._inspect_preprocessor_rename(ckpt_with) == (True, {'a': 'b'})

    ckpt_without = tmp_path / 'without_rename'
    ckpt_without.mkdir()
    (ckpt_without / 'policy_preprocessor.json').write_text(
        json.dumps({'steps': [{'registry_name': 'to_batch_processor', 'config': {}}]}),
        encoding='utf-8',
    )
    assert policy_worker._inspect_preprocessor_rename(ckpt_without) == (False, {})

    policy_worker._validate_image_keys({'img_a', 'img_b'}, ['img_a', 'img_b'])
    with pytest.raises(ValueError, match='Image keys mismatch'):
        policy_worker._validate_image_keys({'img_a'}, ['img_a', 'img_b'])
    policy_worker._validate_image_keys(
        {'img_a', 'img_b'}, ['img_a', 'img_b', 'img_c'], allow_subset=True
    )
    with pytest.raises(ValueError, match='Image keys mismatch'):
        policy_worker._validate_image_keys(set(), ['img_a', 'img_b', 'img_c'], allow_subset=True)
    with pytest.raises(ValueError, match='Image keys mismatch'):
        policy_worker._validate_image_keys(
            {'img_a', 'unknown'}, ['img_a', 'img_b', 'img_c'], allow_subset=True
        )

    # _build_warmup_observation uses len(JOINT_NAMES) (7) for observation.state even when
    # pretrained VLA config.json inherits shape (6,) (SmolVLA) or (8,) (X-VLA).
    ft_enum = types.SimpleNamespace(VISUAL='visual', STATE='state')
    for inherited_dim in (6, 8):
        vla_cfg = types.SimpleNamespace(
            input_features={
                'observation.state': types.SimpleNamespace(type=ft_enum.STATE, shape=(inherited_dim,)),
                'observation.aux_state': types.SimpleNamespace(type=ft_enum.STATE, shape=(3,)),
                'observation.images.camera1': types.SimpleNamespace(type=ft_enum.VISUAL, shape=(3, 256, 256)),
            }
        )
        warm = policy_worker._build_warmup_observation(vla_cfg, ft_enum)
        assert warm['observation.state'].shape == (len(JOINT_NAMES),)
        assert warm['observation.state'].dtype == np.float32
        assert warm['observation.aux_state'].shape == (3,)
        assert warm['observation.images.camera1'].shape == (256, 256, 3)
        assert warm['observation.images.camera1'].dtype == np.uint8


# ---------------------------------------------------------------------------
# CLI parsing & helper tests
# ---------------------------------------------------------------------------


def test_runner_cli_helpers_and_validation(tmp_path: Path):
    assert parse_named_topics('') == []
    assert parse_named_topics('cam_ext:/cam_ext/color/image_raw,cam_wrist:/w') == [
        ('cam_ext', '/cam_ext/color/image_raw'),
        ('cam_wrist', '/w'),
    ]
    with pytest.raises(ValueError):
        parse_named_topics('bad_entry')
    with pytest.raises(ValueError):
        parse_named_topics('cam:relative_topic')
    with pytest.raises(ValueError):
        parse_named_topics('dup:/a,dup:/b')

    assert parse_rename_map('') == {}
    assert parse_rename_map('a:b,c:d') == {'a': 'b', 'c': 'd'}
    assert parse_rename_map('{"observation.images.a": "observation.images.b"}') == {
        'observation.images.a': 'observation.images.b'
    }
    with pytest.raises(ValueError):
        parse_rename_map('[1, 2]')
    with pytest.raises(ValueError):
        parse_rename_map('missing_colon')

    msg = _FakeMsg()
    msg.name = list(reversed(JOINT_NAMES))
    msg.position = [float(i) for i in range(7)]
    q = reorder_joint_state(msg)
    assert q is not None and np.allclose(q, [6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    msg.position[0] = float('nan')
    assert reorder_joint_state(msg) is None
    msg.position[0] = 0.0
    msg.name.append('joint1')
    assert reorder_joint_state(msg) is None

    ckpt = tmp_path / 'ckpt'
    ckpt.mkdir()
    for name in policy_common.REQUIRED_CHECKPOINT_FILES:
        (ckpt / name).write_text('{}', encoding='utf-8')

    parser = build_parser()
    defaults = parser.parse_args(['--checkpoint', str(ckpt)])
    assert defaults.max_arm_step_rad == pytest.approx(0.04)
    assert defaults.max_gripper_step_m == pytest.approx(0.005)
    assert defaults.dry_run is False
    assert defaults.auto_preview is False
    _validate_args(defaults)

    bad_preview = parser.parse_args(['--checkpoint', str(ckpt), '--auto-preview'])
    with pytest.raises(ValueError, match='dry-run'):
        _validate_args(bad_preview)

    bad_steps = parser.parse_args(['--checkpoint', str(ckpt), '--n-action-steps', '0'])
    with pytest.raises(ValueError):
        _validate_args(bad_steps)


def test_launch_defaults_and_temp_cleanup():
    launch_text = LAUNCH_PATH.read_text(encoding='utf-8')
    assert "DeclareLaunchArgument('mode', default_value='monitor'" in launch_text
    assert "DeclareLaunchArgument('max_arm_step_rad', default_value='0.04')" in launch_text
    assert "DeclareLaunchArgument('max_gripper_step_m', default_value='0.005')" in launch_text
    assert "DeclareLaunchArgument('max_action_jump_rad', default_value='1.0')" in launch_text
    assert "DeclareLaunchArgument('infer_timeout_s', default_value='0.5')" in launch_text
    assert "DeclareLaunchArgument('no_amp', default_value='false'" in launch_text
    assert 'repr(v) for v in lower' in launch_text
    assert 'repr(v) for v in upper' in launch_text
    assert 'auto_preview:=true is only allowed when mode:=monitor.' in launch_text
    assert 'settings_path.unlink(missing_ok=True)' in launch_text
    assert "DeclareLaunchArgument('rtc', default_value='false'" in launch_text
    assert 'rtc:=true cannot be combined with temporal_ensemble_coeff.' in launch_text


# ---------------------------------------------------------------------------
# RTC queue, runner, CLI, and worker helper tests
# ---------------------------------------------------------------------------


def test_async_action_chunk_queue_delay_skip_and_blend():
    q = AsyncActionChunkQueue()
    assert q.remaining() == 0
    assert q.pop() is None
    assert q.cursor == 0

    chunk1 = np.tile(np.arange(10, dtype=np.float64)[:, None], (1, 7))
    info1 = q.merge(1, chunk1, real_delay=0, blend_steps=4)
    assert info1 == {
        'skipped_steps': 0,
        'delay_clamped': False,
        'blended_steps': 0,
        'remaining': 10,
    }
    assert q.chunk_id == 1
    assert q.index == 0

    # Pop 3 steps (indices 0, 1, 2). Remaining old tail starts at value 3.
    for expected in (0.0, 1.0, 2.0):
        act = q.pop()
        assert act is not None and np.allclose(act, expected)
    assert q.cursor == 3
    assert q.index == 3
    assert q.remaining() == 7

    # New chunk arrives with real_delay=2 -> skip first 2 rows (100, 101), candidate starts at 102.
    # Cross-fade blend_steps=3 over old_tail=[3,4,5] and new=[102,103,104].
    chunk2 = np.tile((np.arange(8, dtype=np.float64) + 100.0)[:, None], (1, 7))
    info2 = q.merge(2, chunk2, real_delay=2, blend_steps=3)
    assert info2 == {
        'skipped_steps': 2,
        'delay_clamped': False,
        'blended_steps': 3,
        'remaining': 6,
    }
    assert q.chunk_id == 2
    assert q.index == 0

    expected_blend = [
        0.75 * 3.0 + 0.25 * 102.0,
        0.50 * 4.0 + 0.50 * 103.0,
        0.25 * 5.0 + 0.75 * 104.0,
        105.0,
        106.0,
        107.0,
    ]
    for exp in expected_blend:
        act = q.pop()
        assert act is not None and np.allclose(act, exp)
    assert q.remaining() == 0

    # Clamping when real_delay >= T keeps final action rather than emptying the queue.
    chunk3 = np.tile(np.array([[1.0], [2.0], [3.0]], dtype=np.float64), (1, 7))
    info3 = q.merge(3, chunk3, real_delay=5, blend_steps=0)
    assert info3['skipped_steps'] == 2
    assert info3['delay_clamped'] is True
    assert info3['remaining'] == 1
    assert np.allclose(q.pop(), 3.0)

    # Validation guards
    with pytest.raises(ValueError):
        q.merge(4, np.zeros((2, 6)), real_delay=0)
    with pytest.raises(ValueError):
        q.merge(4, np.full((2, 7), np.nan), real_delay=0)
    with pytest.raises(ValueError):
        q.merge(4, np.zeros((2, 7)), real_delay=-1)
    with pytest.raises(ValueError):
        q.merge(4, np.zeros((2, 7)), real_delay=0, blend_steps=-1)

    q.clear()
    assert q.remaining() == 0
    assert q.cursor == 0
    assert q.chunk_id is None
    assert q.index == 0


def test_runner_rtc_async_prefetch_delay_skip_history_and_hold_discard(capsys):
    enum_cls = types.SimpleNamespace(RELIABLE='reliable', BEST_EFFORT='best_effort', VOLATILE='volatile')
    node_cls = _create_runner_node_class(
        _FakeNodeBase,
        lambda **kw: kw,
        enum_cls,
        enum_cls,
        _FakeTime,
        _FakeMsg,
        _FakeMsg,
        _FakeMsg,
        _FakeMsg,
    )
    args = types.SimpleNamespace(
        image_qos='reliable',
        tactile_qos='best_effort',
        joint_topic='/joint_states',
        command_topic='/vla_joint_controller/commands',
        target_topic='/vla/target_joint_states',
        publish_hz=50.0,
        fps=20.0,
        max_stream_age_ms=250.0,
        infer_timeout_s=1.0,
        dry_run=False,
        auto_preview=False,
        rtc=True,
        rtc_execution_horizon=10,
        rtc_prefetch_steps=3,
        rtc_blend_steps=2,
    )
    lower, upper = _default_limits()
    safety = SafetyController(lower, upper)
    worker = _FakeWorker()
    captured_calls: list[dict[str, Any]] = []
    infer_started = threading.Event()
    allow_infer_finish = threading.Event()
    call_idx = {'n': 0}

    def fake_predict_chunk(
        frames,
        *,
        prev_chunk_id=None,
        prev_chunk_index=0,
        inference_delay=0,
        execution_horizon=None,
    ):
        call_idx['n'] += 1
        n = call_idx['n']
        captured_calls.append(
            {
                'n': n,
                'frame_qpos': [q.copy() for q, _ in frames],
                'prev_chunk_id': prev_chunk_id,
                'prev_chunk_index': prev_chunk_index,
                'inference_delay': inference_delay,
                'execution_horizon': execution_horizon,
            }
        )
        if n == 2:
            infer_started.set()
            allow_infer_finish.wait(timeout=2.0)
        base = 0.01 * n
        chunk = np.zeros((6, 7), dtype=np.float64)
        for i in range(6):
            chunk[i, 0] = base + 0.002 * i
        return n, chunk, 120.0, False

    worker.predict_chunk = fake_predict_chunk
    node = node_cls(
        args,
        worker,
        safety,
        [('cam_ext', '/cam_ext')],
        [],
        {},
        init_info={'n_obs_steps': 2, 'rtc_guided': False},
    )
    now = time.monotonic()
    node.latest_images['cam_ext'] = (np.zeros((8, 8, 3), dtype=np.uint8), now)
    node.latest_qpos = (np.zeros(7, dtype=np.float64), now)

    ok, _ = node.set_armed(True)
    assert ok is True

    # Tick 1: empty queue -> launches chunk 1 with 1 frame.
    node._on_infer_timer()
    deadline = time.monotonic() + 2.0
    while node.rtc_chunk_count < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert node.rtc_chunk_count == 1
    assert len(captured_calls[0]['frame_qpos']) == 1
    # Immediate pop on empty merge leaves 5 actions in queue.
    assert node.chunk_queue.remaining() == 5

    # Tick 2: update qpos -> obs_history now has 2 chronological frames [0.0, 0.05].
    now = time.monotonic()
    node.latest_images['cam_ext'] = (np.zeros((8, 8, 3), dtype=np.uint8), now)
    q2 = np.zeros(7, dtype=np.float64)
    q2[0] = 0.05
    node.latest_qpos = (q2, now)
    node._on_infer_timer()  # pops -> 4 left (> prefetch_steps=3)
    assert node.chunk_queue.remaining() == 4
    assert node.infer_inflight is False

    # Tick 3: update qpos to 0.10 -> obs_history holds [0.05, 0.10]; pops -> 3 left (<= prefetch_steps=3).
    now = time.monotonic()
    node.latest_images['cam_ext'] = (np.zeros((8, 8, 3), dtype=np.uint8), now)
    q3 = np.zeros(7, dtype=np.float64)
    q3[0] = 0.10
    node.latest_qpos = (q3, now)
    node._on_infer_timer()
    assert infer_started.wait(timeout=1.0)
    assert len(captured_calls[1]['frame_qpos']) == 2
    assert captured_calls[1]['frame_qpos'][0][0] == pytest.approx(0.05)
    assert captured_calls[1]['frame_qpos'][1][0] == pytest.approx(0.10)
    assert captured_calls[1]['prev_chunk_id'] == 1

    # While chunk 2 is inflight, tick 4 keeps popping smoothly without blocking!
    prev_cursor = node.chunk_queue.cursor
    node._on_infer_timer()
    assert node.chunk_queue.cursor == prev_cursor + 1
    assert node.chunk_queue.remaining() == 2

    # Finish chunk 2 -> real_delay should be 1, skipped=1, blended=2.
    allow_infer_finish.set()
    deadline = time.monotonic() + 2.0
    while node.rtc_chunk_count < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert node.rtc_chunk_count == 2
    assert node.rtc_last_delay_steps == 1
    assert node.rtc_last_skipped_steps == 1
    assert node.rtc_last_blended_steps == 2

    # HOLD clears queue/history and discards any stale inflight chunk.
    stale_epoch = node._arm_epoch
    node.set_armed(False, reason='test_hold')
    assert node.chunk_queue.remaining() == 0
    assert len(node.obs_history) == 0
    node._run_chunk_infer_once(
        [(np.zeros(7), {'observation.images.cam_ext': np.zeros((8, 8, 3), dtype=np.uint8)})],
        stale_epoch,
        0,
        None,
        0,
        0,
    )
    assert node.chunk_queue.remaining() == 0

    node.print_status()
    out = capsys.readouterr().out
    assert '[RTC]' in out
    assert 'chunks=3' in out or 'delay=1' in out


def test_rtc_cli_and_worker_option_validation(tmp_path: Path):
    ckpt = tmp_path / 'ckpt_rtc'
    ckpt.mkdir()
    for name in policy_common.REQUIRED_CHECKPOINT_FILES:
        (ckpt / name).write_text('{}', encoding='utf-8')

    parser = build_parser()
    defaults = parser.parse_args(['--checkpoint', str(ckpt)])
    assert defaults.rtc is False
    assert defaults.rtc_execution_horizon == 10
    assert defaults.rtc_max_guidance_weight == pytest.approx(10.0)
    assert defaults.rtc_prefetch_steps == 0
    assert defaults.rtc_blend_steps == 4
    _validate_args(defaults)

    rtc_args = parser.parse_args(['--checkpoint', str(ckpt), '--rtc', '--rtc-blend-steps', '6'])
    assert rtc_args.rtc is True
    assert rtc_args.rtc_blend_steps == 6
    _validate_args(rtc_args)

    conflict = parser.parse_args(
        ['--checkpoint', str(ckpt), '--rtc', '--temporal-ensemble-coeff', '0.01']
    )
    with pytest.raises(ValueError, match='temporal-ensemble-coeff'):
        _validate_args(conflict)

    bad_horizon = parser.parse_args(['--checkpoint', str(ckpt), '--rtc', '--rtc-execution-horizon', '0'])
    with pytest.raises(ValueError):
        _validate_args(bad_horizon)

    bad_weight = parser.parse_args(['--checkpoint', str(ckpt), '--rtc', '--rtc-max-guidance-weight', '0'])
    with pytest.raises(ValueError):
        _validate_args(bad_weight)

    smol_cfg = types.SimpleNamespace(type='smolvla')
    diff_cfg = types.SimpleNamespace(type='diffusion')
    dit_cfg = types.SimpleNamespace(type='multi_task_dit')
    assert policy_worker._validate_and_apply_rtc_options(smol_cfg, False, 10, 10.0, 0.01) == (False, False)
    assert policy_worker._validate_and_apply_rtc_options(smol_cfg, True, 10, 10.0, None) == (True, True)
    assert policy_worker._validate_and_apply_rtc_options(diff_cfg, True, 10, 10.0, None) == (True, False)
    assert policy_worker._validate_and_apply_rtc_options(dit_cfg, True, 10, 10.0, None) == (True, False)
    with pytest.raises(ValueError, match='temporal_ensemble_coeff'):
        policy_worker._validate_and_apply_rtc_options(smol_cfg, True, 10, 10.0, 0.01)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_rtc_options(smol_cfg, True, 0, 10.0, None)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_rtc_options(smol_cfg, True, True, 10.0, None)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_rtc_options(smol_cfg, True, 10, 0.0, None)
    with pytest.raises(ValueError):
        policy_worker._validate_and_apply_rtc_options(smol_cfg, True, 10, True, None)
