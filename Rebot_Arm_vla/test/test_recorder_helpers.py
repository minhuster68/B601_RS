"""Unit tests for B601-RS recorder launch shell builder and follow-state helpers."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import types

import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PKG_ROOT / 'scripts'
LAUNCH_PATH = PKG_ROOT / 'launch' / 'collect_data.launch.py'
RECORDER_PATH = SCRIPTS_DIR / 'episode_recorder.py'


def _load_module_with_stubs(module_name: str, file_path: Path, stubs: dict[str, types.ModuleType]):
    inserted_modules: list[str] = []
    inserted_path = False
    scripts_str = str(SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
        inserted_path = True

    try:
        for name, mod in stubs.items():
            if name in sys.modules:
                continue
            try:
                importlib.import_module(name)
            except ImportError:
                sys.modules[name] = mod
                inserted_modules.append(name)

        spec = importlib.util.spec_from_file_location(module_name, file_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name in inserted_modules:
            sys.modules.pop(name, None)
        if inserted_path and scripts_str in sys.path:
            sys.path.remove(scripts_str)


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
        'GroupAction',
        'IncludeLaunchDescription',
        'LogInfo',
        'OpaqueFunction',
        'SetEnvironmentVariable',
        'TimerAction',
    ):
        setattr(launch_actions, attr, _Dummy)

    launch_sources = types.ModuleType('launch.launch_description_sources')
    launch_sources.PythonLaunchDescriptionSource = _Dummy

    launch_subst = types.ModuleType('launch.substitutions')
    launch_subst.LaunchConfiguration = _Dummy

    return {
        'ament_index_python': ament_pkg,
        'ament_index_python.packages': ament_packages,
        'launch': launch_pkg,
        'launch.actions': launch_actions,
        'launch.launch_description_sources': launch_sources,
        'launch.substitutions': launch_subst,
    }


def _make_recorder_stubs() -> dict[str, types.ModuleType]:
    class _Node:
        def __init__(self, name):
            self.node_name = name
            self.subscriptions = []
            self.timers = []

        def create_subscription(self, msg_type, topic, cb, qos):
            self.subscriptions.append((msg_type, topic, cb, qos))
            return object()

        def create_timer(self, period, cb):
            self.timers.append((period, cb))
            return object()

        def create_client(self, srv_type, srv_name):
            return object()

    class _QoSProfile:
        def __init__(self, *args, **kwargs):
            self.depth = kwargs.get('depth')
            self.reliability = kwargs.get('reliability')
            self.durability = kwargs.get('durability')

    class _Policy:
        BEST_EFFORT = 0
        RELIABLE = 1
        VOLATILE = 0

    rclpy_pkg = types.ModuleType('rclpy')
    rclpy_exec = types.ModuleType('rclpy.executors')
    rclpy_exec.SingleThreadedExecutor = object
    rclpy_node = types.ModuleType('rclpy.node')
    rclpy_node.Node = _Node
    rclpy_qos = types.ModuleType('rclpy.qos')
    rclpy_qos.DurabilityPolicy = _Policy
    rclpy_qos.QoSProfile = _QoSProfile
    rclpy_qos.ReliabilityPolicy = _Policy

    quest_pkg = types.ModuleType('rebot_arm_teleop_quest')
    quest_msg = types.ModuleType('rebot_arm_teleop_quest.msg')
    quest_msg.TeleopCommand = object

    sensor_pkg = types.ModuleType('sensor_msgs')
    sensor_msg = types.ModuleType('sensor_msgs.msg')
    sensor_msg.Image = object
    sensor_msg.JointState = object

    std_srvs_pkg = types.ModuleType('std_srvs')
    std_srvs_srv = types.ModuleType('std_srvs.srv')
    std_srvs_srv.SetBool = object
    std_srvs_srv.Trigger = object

    return {
        'rclpy': rclpy_pkg,
        'rclpy.executors': rclpy_exec,
        'rclpy.node': rclpy_node,
        'rclpy.qos': rclpy_qos,
        'rebot_arm_teleop_quest': quest_pkg,
        'rebot_arm_teleop_quest.msg': quest_msg,
        'sensor_msgs': sensor_pkg,
        'sensor_msgs.msg': sensor_msg,
        'std_srvs': std_srvs_pkg,
        'std_srvs.srv': std_srvs_srv,
    }


def _load_module_with_forced_stubs(module_name: str, file_path: Path, stubs: dict[str, types.ModuleType]):
    saved_modules: dict[str, types.ModuleType | None] = {}
    inserted_path = False
    scripts_str = str(SCRIPTS_DIR)
    if scripts_str not in sys.path:
        sys.path.insert(0, scripts_str)
        inserted_path = True
    try:
        for name, mod in stubs.items():
            saved_modules[name] = sys.modules.get(name)
            sys.modules[name] = mod
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
        if inserted_path and scripts_str in sys.path:
            sys.path.remove(scripts_str)


@pytest.fixture(scope='module')
def stubbed_recorder_mod():
    return _load_module_with_forced_stubs(
        'test_episode_recorder_stubbed', RECORDER_PATH, _make_recorder_stubs()
    )


@pytest.fixture(scope='module')
def launch_mod():
    return _load_module_with_stubs('test_collect_data_launch', LAUNCH_PATH, _make_launch_stubs())


@pytest.fixture(scope='module')
def recorder_mod():
    return _load_module_with_stubs('test_episode_recorder', RECORDER_PATH, _make_recorder_stubs())


def test_expand_env_value(launch_mod):
    home = os.path.expanduser('~')
    assert launch_mod._expand_env_value('~/cyclone.xml') == f'{home}/cyclone.xml'
    assert launch_mod._expand_env_value('file://~/cyclone.xml') == f'file://{home}/cyclone.xml'
    assert launch_mod._expand_env_value('file:///abs/cyclone.xml') == 'file:///abs/cyclone.xml'
    inline_xml = '<CycloneDDS><Domain id="any"/></CycloneDDS>'
    assert launch_mod._expand_env_value(inline_xml) == inline_xml
    assert launch_mod._expand_env_value('0') == '0'
    assert launch_mod._expand_env_value('rmw_cyclonedds_cpp') == 'rmw_cyclonedds_cpp'


def test_build_recorder_shell_cmd_env_forwarding(launch_mod, tmp_path):
    home = os.path.expanduser('~')
    inline_xml = '<CycloneDDS><Domain id="0"><General><AllowMulticast>false</AllowMulticast></General></Domain></CycloneDDS>'
    env = {
        'ROS_DOMAIN_ID': '0',
        'ROS_LOCALHOST_ONLY': '1',
        'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp',
        'CYCLONEDDS_URI': 'file://~/my cyclone.xml',
        'FASTRTPS_DEFAULT_PROFILES_FILE': '~/fast rtps.xml',
        'UNRELATED_SECRET': 'should_not_appear',
    }
    cmd = launch_mod._build_recorder_shell_cmd(
        tmp_path / 'setup.bash',
        ['ros2', 'run', 'rebot_arm_vla', 'episode_recorder.py', '--task', 'pick & place'],
        env=env,
        pause_on_error=False,
    )
    assert cmd.startswith('unset PYTHONNOUSERSITE; ')
    assert f'export ROS_DOMAIN_ID={shlex.quote("0")}' in cmd
    assert f'export ROS_LOCALHOST_ONLY={shlex.quote("1")}' in cmd
    assert f'export RMW_IMPLEMENTATION={shlex.quote("rmw_cyclonedds_cpp")}' in cmd
    assert f'export CYCLONEDDS_URI={shlex.quote(f"file://{home}/my cyclone.xml")}' in cmd
    assert f'export FASTRTPS_DEFAULT_PROFILES_FILE={shlex.quote(f"{home}/fast rtps.xml")}' in cmd
    assert 'UNRELATED_SECRET' not in cmd
    assert shlex.quote('pick & place') in cmd

    # Inline XML special characters must be safely quoted and empty/whitespace vars omitted.
    env_filtered = {
        'ROS_DOMAIN_ID': '',
        'ROS_LOCALHOST_ONLY': '   ',
        'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp',
        'CYCLONEDDS_URI': inline_xml,
    }
    cmd_filtered = launch_mod._build_recorder_shell_cmd(
        tmp_path / 'setup.bash',
        ['true'],
        env=env_filtered,
        pause_on_error=False,
    )
    assert 'export ROS_DOMAIN_ID=' not in cmd_filtered
    assert 'export ROS_LOCALHOST_ONLY=' not in cmd_filtered
    assert 'export FASTRTPS_DEFAULT_PROFILES_FILE=' not in cmd_filtered
    assert f'export CYCLONEDDS_URI={shlex.quote(inline_xml)}' in cmd_filtered
    assert 'export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp' in cmd_filtered


def test_build_recorder_shell_cmd_syntax_and_pause_toggle(launch_mod, tmp_path):
    ws_setup = tmp_path / 'setup.bash'
    cmd_pause = launch_mod._build_recorder_shell_cmd(
        ws_setup, ['true'], env={}, pause_on_error=True
    )
    cmd_no_pause = launch_mod._build_recorder_shell_cmd(
        ws_setup, ['true'], env={}, pause_on_error=False
    )

    assert subprocess.run(['bash', '-n', '-c', cmd_pause], check=False).returncode == 0
    assert subprocess.run(['bash', '-n', '-c', cmd_no_pause], check=False).returncode == 0
    assert 'read -r -p' in cmd_pause
    assert 'exit "$status"' in cmd_pause
    assert 'read -r -p' not in cmd_no_pause
    assert 'exit "$status"' not in cmd_no_pause


def test_build_recorder_shell_cmd_runtime_env_values(launch_mod, tmp_path):
    home = os.path.expanduser('~')
    ros_setup = tmp_path / 'ros_setup.bash'
    ws_setup = tmp_path / 'ws_setup.bash'
    ros_setup.write_text('', encoding='utf-8')
    ws_setup.write_text('', encoding='utf-8')

    inline_xml = '<CycloneDDS><Domain id="0"><General><AllowMulticast>false</AllowMulticast></General></Domain></CycloneDDS>'
    env = {
        'ROS_DOMAIN_ID': '  42  ',
        'ROS_LOCALHOST_ONLY': ' 1 ',
        'RMW_IMPLEMENTATION': '  rmw_cyclonedds_cpp\t',
        'CYCLONEDDS_URI': f'  {inline_xml}  ',
        'FASTRTPS_DEFAULT_PROFILES_FILE': '  ~/my fast rtps.xml  ',
    }
    dump_script = (
        'import json, os; '
        'keys = ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION", '
        '"CYCLONEDDS_URI", "FASTRTPS_DEFAULT_PROFILES_FILE"); '
        'print(json.dumps({k: os.environ.get(k) for k in keys}))'
    )
    cmd = launch_mod._build_recorder_shell_cmd(
        ws_setup,
        ['python3', '-c', dump_script],
        env=env,
        pause_on_error=False,
        ros_setup=ros_setup,
    )
    res = subprocess.run(['bash', '-c', cmd], text=True, capture_output=True, check=False)
    assert res.returncode == 0, res.stderr
    exported = json.loads(res.stdout)
    assert exported == {
        'ROS_DOMAIN_ID': '42',
        'ROS_LOCALHOST_ONLY': '1',
        'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp',
        'CYCLONEDDS_URI': inline_xml,
        'FASTRTPS_DEFAULT_PROFILES_FILE': f'{home}/my fast rtps.xml',
    }

    # Also verify file://~ expansion with surrounding whitespace at runtime.
    cmd_uri = launch_mod._build_recorder_shell_cmd(
        ws_setup,
        ['python3', '-c', 'import os; print(os.environ["CYCLONEDDS_URI"])'],
        env={'CYCLONEDDS_URI': '  file://~/my cyclone.xml  '},
        pause_on_error=False,
        ros_setup=ros_setup,
    )
    res_uri = subprocess.run(['bash', '-c', cmd_uri], text=True, capture_output=True, check=False)
    assert res_uri.returncode == 0, res_uri.stderr
    assert res_uri.stdout.strip() == f'file://{home}/my cyclone.xml'


def test_load_module_with_stubs_restores_on_error(tmp_path):
    broken = tmp_path / 'broken_mod.py'
    broken.write_text('raise RuntimeError("boom")\n', encoding='utf-8')
    fake_name = '_b601_nonexistent_test_stub_pkg'
    assert fake_name not in sys.modules
    scripts_str = str(SCRIPTS_DIR)
    had_scripts = scripts_str in sys.path
    if had_scripts:
        sys.path.remove(scripts_str)
    try:
        with pytest.raises(RuntimeError, match='boom'):
            _load_module_with_stubs(
                'test_broken_mod',
                broken,
                {fake_name: types.ModuleType(fake_name)},
            )
        assert fake_name not in sys.modules
        assert scripts_str not in sys.path
    finally:
        if had_scripts and scripts_str not in sys.path:
            sys.path.insert(0, scripts_str)


def test_build_recorder_shell_cmd_runtime_pause_on_error(launch_mod, tmp_path):
    ros_setup = tmp_path / 'ros_setup.bash'
    ws_setup = tmp_path / 'ws_setup.bash'
    ros_setup.write_text('', encoding='utf-8')
    ws_setup.write_text('', encoding='utf-8')

    ok_cmd = launch_mod._build_recorder_shell_cmd(
        ws_setup, ['true'], env={}, pause_on_error=True, ros_setup=ros_setup
    )
    ok_res = subprocess.run(
        ['bash', '-c', ok_cmd],
        input='',
        text=True,
        capture_output=True,
        check=False,
    )
    assert ok_res.returncode == 0
    assert '[B601 Recorder]' not in ok_res.stdout

    fail_cmd = launch_mod._build_recorder_shell_cmd(
        ws_setup, ['bash', '-c', 'exit 7'], env={}, pause_on_error=True, ros_setup=ros_setup
    )
    fail_res = subprocess.run(
        ['bash', '-c', fail_cmd],
        input='\n',
        text=True,
        capture_output=True,
        check=False,
    )
    assert fail_res.returncode == 7
    assert '[B601 Recorder] Đã thoát với mã lỗi 7.' in fail_res.stdout


def test_is_following_active_and_resolve_follow_target(recorder_mod):
    is_active = recorder_mod.is_following_active
    resolve = recorder_mod.resolve_follow_target

    now = 10.0
    timeout = 0.35

    # None -> inactive
    assert is_active(None, now, timeout) is False
    assert resolve(None, None, now, timeout) is True
    assert resolve(True, None, now, timeout) is True
    assert resolve(False, None, now, timeout) is False

    # Fresh non-hold -> active
    fresh_active = (None, False, False, 9.8)
    assert is_active(fresh_active, now, timeout) is True
    assert resolve(None, fresh_active, now, timeout) is False
    assert resolve(True, fresh_active, now, timeout) is True
    assert resolve(False, fresh_active, now, timeout) is False

    # Fresh full hold -> inactive
    fresh_hold = (None, True, True, 9.8)
    assert is_active(fresh_hold, now, timeout) is False
    assert resolve(None, fresh_hold, now, timeout) is True
    assert resolve(False, fresh_hold, now, timeout) is False

    # Stale non-hold -> inactive
    stale_active = (None, False, False, 9.5)
    assert is_active(stale_active, now, timeout) is False
    assert resolve(None, stale_active, now, timeout) is True

    # Partial hold -> active
    partial_arm = (None, True, False, 9.8)
    partial_grip = (None, False, True, 9.8)
    assert is_active(partial_arm, now, timeout) is True
    assert is_active(partial_grip, now, timeout) is True
    assert resolve(None, partial_arm, now, timeout) is False
    assert resolve(None, partial_grip, now, timeout) is False


def test_describe_follow_state(recorder_mod):
    describe = recorder_mod.describe_follow_state
    now = 10.0
    timeout = 0.35

    assert describe(None, now, timeout) == 'CHƯA RÕ (chưa nhận TeleopCommand)'
    assert describe((None, False, False, 9.5), now, timeout) == 'ĐANG TẮT / MẤT TÍN HIỆU (command quá hạn)'
    assert describe((None, True, True, 9.8), now, timeout) == 'ĐANG TẮT (hold)'
    assert describe((None, False, False, 9.8), now, timeout) == 'ĐANG BÁM (active)'
    assert describe((None, True, False, 9.8), now, timeout) == 'ĐANG BÁM (active)'
    assert describe((None, False, True, 9.8), now, timeout) == 'ĐANG BÁM (active)'


@pytest.mark.parametrize(
    ('line', 'expected'),
    [
        ('f', (True, None)),
        ('F', (True, None)),
        (' follow ', (True, None)),
        ('f on', (True, True)),
        ('  f   on  ', (True, True)),
        ('f off', (True, False)),
        ('\tf\toff\n', (True, False)),
        ('follow on', (True, True)),
        ('follow off', (True, False)),
        ('on', (False, None)),
        ('off', (False, None)),
        ('f 1', (True, True)),
        ('f 0', (True, False)),
        ('', (False, None)),
        ('r', (False, None)),
        ('c', (False, None)),
        ('bg', (False, None)),
        ('q', (False, None)),
        ('f invalid', (False, None)),
        ('follow on extra', (False, None)),
    ],
)
def test_parse_follow_command(recorder_mod, line, expected):
    assert recorder_mod.parse_follow_command(line) == expected


def test_compute_rolling_fps(recorder_mod):
    compute_fps = recorder_mod.compute_rolling_fps
    assert compute_fps([], now=10.0) == 0.0
    assert compute_fps([10.0], now=10.0) == 0.0
    assert compute_fps([10.0, 10.0], now=10.0) == 0.0
    assert compute_fps([9.0, 9.5, 10.0], now=10.0, window_sec=0.0) == 0.0
    assert compute_fps([9.0, 9.5, 10.0], now=10.0, window_sec=-1.0) == 0.0
    # 30 Hz stream: 31 samples over 1.0s
    ts_30 = [9.0 + i / 30.0 for i in range(31)]
    assert compute_fps(ts_30, now=10.0, window_sec=2.0) == pytest.approx(30.0)
    # Only recent entries within window are counted; trailing gap extends span to now
    ts_gap = [5.0, 8.5, 8.6, 8.7]  # with now=10.0, window=2.0 -> recent=[8.5, 8.6, 8.7], span=1.5
    assert compute_fps(ts_gap, now=10.0, window_sec=2.0) == pytest.approx(2.0 / 1.5)
    # All timestamps outside window
    assert compute_fps([1.0, 2.0, 3.0], now=10.0, window_sec=2.0) == 0.0
    # Future timestamps (t > now) are ignored
    assert compute_fps([9.0, 9.5, 10.0, 10.5], now=10.0, window_sec=2.0) == pytest.approx(2.0)
    # Exact cutoff boundary (t == now - window_sec) is included
    assert compute_fps([8.0, 9.0, 10.0], now=10.0, window_sec=2.0) == pytest.approx(1.0)
    # 2-frame startup ramp
    assert compute_fps([9.9, 9.95], now=10.0, window_sec=2.0) == pytest.approx(10.0)
    # Unsorted timestamps are handled safely
    assert compute_fps([9.6, 9.2, 10.0, 9.4, 9.8], now=10.0, window_sec=2.0) == pytest.approx(5.0)


def test_classify_stream_health(recorder_mod):
    classify = recorder_mod.classify_stream_health
    assert classify(None, 10.0, 0.0, 0.35, 15.0) == 'MISSING'
    assert classify(9.6, 10.0, 30.0, 0.35, 15.0) == 'STALE'
    assert classify(9.65, 10.0, 30.0, 0.35, 15.0) == 'OK'
    assert classify(9.9, 10.0, 14.9, 0.35, 15.0) == 'LOW_FPS'
    assert classify(9.9, 10.0, 15.0, 0.35, 15.0) == 'OK'
    # min_fps == 0 disables LOW_FPS
    assert classify(9.9, 10.0, 1.0, 0.35, 0.0) == 'OK'


def test_evaluate_health_transition(recorder_mod):
    eval_tr = recorder_mod.evaluate_health_transition
    # Suppress startup warm-up LOW_FPS from None or MISSING when sample_count < 3 or span_sec < 0.5
    assert eval_tr(None, 'LOW_FPS', sample_count=1, span_sec=1.0) == (None, None)
    assert eval_tr(None, 'LOW_FPS', sample_count=2, span_sec=1.0) == (None, None)
    assert eval_tr('MISSING', 'LOW_FPS', sample_count=2, span_sec=1.0) == ('MISSING', None)
    assert eval_tr(None, 'LOW_FPS', sample_count=3, span_sec=0.49) == (None, None)
    assert eval_tr('MISSING', 'LOW_FPS', sample_count=5, span_sec=0.2) == ('MISSING', None)
    assert eval_tr(None, 'LOW_FPS', sample_count=3, span_sec=0.5) == ('LOW_FPS', 'WARN')
    assert eval_tr('MISSING', 'LOW_FPS', sample_count=3, span_sec=0.6) == ('LOW_FPS', 'WARN')
    # From OK, LOW_FPS still warns immediately without warm-up suppression
    assert eval_tr('OK', 'LOW_FPS', sample_count=1, span_sec=0.1) == ('LOW_FPS', 'WARN')
    # Same state -> no alert
    assert eval_tr('OK', 'OK') == ('OK', None)
    assert eval_tr('STALE', 'STALE') == ('STALE', None)
    assert eval_tr('LOW_FPS', 'LOW_FPS') == ('LOW_FPS', None)
    assert eval_tr('MISSING', 'MISSING') == ('MISSING', None)
    # MISSING never emits WARN
    assert eval_tr(None, 'MISSING') == ('MISSING', None)
    assert eval_tr('STALE', 'MISSING') == ('MISSING', None)
    # Transitions to STALE / LOW_FPS warn
    assert eval_tr('OK', 'STALE') == ('STALE', 'WARN')
    assert eval_tr('OK', 'LOW_FPS') == ('LOW_FPS', 'WARN')
    assert eval_tr('LOW_FPS', 'STALE') == ('STALE', 'WARN')
    assert eval_tr('STALE', 'LOW_FPS') == ('LOW_FPS', 'WARN')
    # Recovery only from STALE / LOW_FPS
    assert eval_tr(None, 'OK') == ('OK', None)
    assert eval_tr('MISSING', 'OK') == ('OK', None)
    assert eval_tr('STALE', 'OK') == ('OK', 'RECOVER')
    assert eval_tr('LOW_FPS', 'OK') == ('OK', 'RECOVER')


def test_format_stream_alert_and_fps_summary(recorder_mod):
    fmt_alert = recorder_mod.format_stream_alert
    assert fmt_alert('cam_ext', 'RECOVER', 'OK', fps=29.8, age_ms=20.0, min_fps=15.0) == (
        '[OK CAM] cam_ext đã hồi phục (29.8 Hz)'
    )
    assert fmt_alert('cam_ext', 'WARN', 'STALE', fps=0.0, age_ms=512.4, min_fps=15.0) == (
        '[CẢNH BÁO CAM] cam_ext: mất khung hình / STALE (trễ 512 ms, 0.0 Hz)'
    )
    assert fmt_alert('cam_ext', 'WARN', 'STALE', fps=0.0, age_ms=None, min_fps=15.0) == (
        '[CẢNH BÁO CAM] cam_ext: mất khung hình / STALE (trễ 0 ms, 0.0 Hz)'
    )
    assert fmt_alert('cam_wrist', 'WARN', 'LOW_FPS', fps=8.2, age_ms=10.0, min_fps=15.0) == (
        '[CẢNH BÁO CAM] cam_wrist: FPS thấp / LOW_FPS (8.2 Hz < 15.0 Hz)'
    )
    # Rounding artifact avoided when fps rounds to min_fps at 1 decimal
    assert fmt_alert('cam_wrist', 'WARN', 'LOW_FPS', fps=14.96, age_ms=10.0, min_fps=15.0) == (
        '[CẢNH BÁO CAM] cam_wrist: FPS thấp / LOW_FPS (14.96 Hz < 15.0 Hz)'
    )
    with pytest.raises(ValueError, match='Unexpected'):
        fmt_alert('cam_ext', 'UNKNOWN', 'OK', fps=10.0, age_ms=0.0, min_fps=15.0)

    fmt_summary = recorder_mod.format_stream_fps_summary
    assert fmt_summary([('cam_ext', 29.9), ('cam_wrist', 8.4)], min_fps=15.0) == (
        'cam_ext=29.9Hz cam_wrist=8.4Hz(!)'
    )
    assert fmt_summary([('cam_ext', 14.96), ('cam_wrist', 15.0)], min_fps=15.0) == (
        'cam_ext=14.96Hz(!) cam_wrist=15.0Hz'
    )
    assert fmt_summary([('cam_ext', 5.0), ('cam_wrist', 8.4)], min_fps=0.0) == (
        'cam_ext=5.0Hz cam_wrist=8.4Hz'
    )


def test_build_parser_options(recorder_mod):
    parser = recorder_mod.build_parser()
    defaults = parser.parse_args([])
    assert defaults.min_cam_fps == 15.0
    assert defaults.image_qos == 'reliable'
    assert defaults.tactile_qos == 'best_effort'

    parsed = parser.parse_args([
        '--min-cam-fps', '24.5',
        '--image-qos', 'best_effort',
        '--tactile-qos', 'reliable',
    ])
    assert parsed.min_cam_fps == 24.5
    assert parsed.image_qos == 'best_effort'
    assert parsed.tactile_qos == 'reliable'
    assert parser.parse_args(['--min-cam-fps', '0']).min_cam_fps == 0.0

    with pytest.raises(SystemExit):
        parser.parse_args(['--image-qos', 'invalid'])
    with pytest.raises(SystemExit):
        parser.parse_args(['--tactile-qos', 'invalid'])


@pytest.mark.parametrize(
    'extra_args',
    [
        ['--rate', 'nan'],
        ['--rate', 'inf'],
        ['--rate', '-1'],
        ['--min-cam-fps', 'nan'],
        ['--min-cam-fps', 'inf'],
        ['--min-cam-fps', '-0.1'],
        ['--stale-timeout', 'nan'],
        ['--stale-timeout', 'inf'],
        ['--stale-timeout', '0'],
        ['--stale-timeout', '-0.5'],
    ],
)
def test_recorder_rejects_non_finite_and_invalid_args(stubbed_recorder_mod, extra_args):
    args = stubbed_recorder_mod.build_parser().parse_args(extra_args)
    with pytest.raises(ValueError):
        stubbed_recorder_mod.EpisodeRecorder(args)


def test_recorder_qos_wiring_and_health_check_transitions(stubbed_recorder_mod, monkeypatch, capsys):
    import numpy as np

    args = stubbed_recorder_mod.build_parser().parse_args([
        '--cameras', 'cam_ext:/cam_ext/image',
        '--tactile', 'tac_l:/tac_l/image',
        '--min-cam-fps', '15.0',
        '--stale-timeout', '0.35',
    ])
    rec = stubbed_recorder_mod.EpisodeRecorder(args)
    qos_by_topic = {topic: qos.reliability for _, topic, _, qos in rec.subscriptions}
    assert qos_by_topic['/cam_ext/image'] == stubbed_recorder_mod.ReliabilityPolicy.RELIABLE
    assert qos_by_topic['/tac_l/image'] == stubbed_recorder_mod.ReliabilityPolicy.BEST_EFFORT
    assert qos_by_topic[rec.joint_topic] == stubbed_recorder_mod.ReliabilityPolicy.BEST_EFFORT
    assert qos_by_topic[rec.command_topic] == stubbed_recorder_mod.ReliabilityPolicy.BEST_EFFORT

    fake_now = [100.0]
    monkeypatch.setattr(stubbed_recorder_mod.time, 'monotonic', lambda: fake_now[0])
    dummy_frame = np.zeros((4, 4, 3), dtype=np.uint8)

    # Seed healthy streams (30 Hz over 1.0s)
    stamps_ok = [99.0 + i / 30.0 for i in range(31)]
    rec.latest_images['cam_ext'] = (dummy_frame, 100.0)
    rec.image_stamps['cam_ext'].extend(stamps_ok)
    rec.latest_tactile['tac_l'] = (dummy_frame, 100.0)
    rec.tactile_stamps['tac_l'].extend(stamps_ok)

    rec._on_health_check()
    assert rec._stream_health[('camera', 'cam_ext')] == 'OK'
    assert rec._stream_health[('tactile', 'tac_l')] == 'OK'
    assert capsys.readouterr().out == ''

    # Skips checks while recording=True
    fake_now[0] = 101.0
    rec.recording = True
    rec._on_health_check()
    assert rec._stream_health[('camera', 'cam_ext')] == 'OK'
    assert capsys.readouterr().out == ''

    # Idle again -> STALE warning emitted
    rec.recording = False
    rec._on_health_check()
    out = capsys.readouterr().out
    assert rec._stream_health[('camera', 'cam_ext')] == 'STALE'
    assert '[CẢNH BÁO CAM] cam_ext: mất khung hình / STALE' in out

    # Recover -> RECOVER message emitted
    fake_now[0] = 102.0
    stamps_recover = [101.0 + i / 30.0 for i in range(31)]
    rec.image_stamps['cam_ext'].clear()
    rec.image_stamps['cam_ext'].extend(stamps_recover)
    rec.latest_images['cam_ext'] = (dummy_frame, 102.0)
    rec.tactile_stamps['tac_l'].clear()
    rec.tactile_stamps['tac_l'].extend(stamps_recover)
    rec.latest_tactile['tac_l'] = (dummy_frame, 102.0)
    rec._on_health_check()
    out = capsys.readouterr().out
    assert rec._stream_health[('camera', 'cam_ext')] == 'OK'
    assert '[OK CAM] cam_ext đã hồi phục' in out

    # Non-blocking LOW_FPS warning on start_recording()
    fake_now[0] = 103.0
    stamps_low = [102.0, 102.25, 102.5, 102.75, 103.0]  # 4 Hz
    rec.image_stamps['cam_ext'].clear()
    rec.image_stamps['cam_ext'].extend(stamps_low)
    rec.latest_images['cam_ext'] = (dummy_frame, 103.0)
    rec.latest_tactile['tac_l'] = (dummy_frame, 103.0)
    rec.tactile_stamps['tac_l'].clear()
    rec.tactile_stamps['tac_l'].extend([102.0 + i / 30.0 for i in range(31)])
    rec.latest_joints = (np.zeros(7, dtype=np.float32), np.zeros(7, dtype=np.float32), 103.0)
    assert rec.start_recording() is True
    start_out = capsys.readouterr().out
    assert '>>> BẮT ĐẦU GHI' in start_out
    assert '[CẢNH BÁO] Camera đang FPS thấp: cam_ext=4.0Hz(!)' in start_out


@pytest.mark.parametrize(
    ('line', 'expected'),
    [
        ('h', True),
        ('H', True),
        ('  home  ', True),
        ('\tHOME\n', True),
        ('h now', False),
        ('home 1', False),
        ('f', False),
        ('', False),
        ('help', False),
    ],
)
def test_parse_home_command(recorder_mod, line, expected):
    assert recorder_mod.parse_home_command(line) is expected


def test_recorder_go_home_leader_and_quest(stubbed_recorder_mod, monkeypatch, capsys):
    class _FakeTriggerReq:
        pass

    class _FakeTrigger:
        Request = _FakeTriggerReq

    class _FakeFuture:
        def __init__(self, done=True, response=None, exc=None):
            self._done = done
            self._response = response
            self._exc = exc

        def done(self):
            return self._done

        def result(self):
            if self._exc is not None:
                raise self._exc
            return self._response

    class _FakeClient:
        def __init__(self, ready=True, future=None):
            self.ready = ready
            self.future = future
            self.removed = []

        def wait_for_service(self, timeout_sec):
            return self.ready

        def call_async(self, req):
            return self.future

        def remove_pending_request(self, fut):
            self.removed.append(fut)

    monkeypatch.setattr(stubbed_recorder_mod, 'Trigger', _FakeTrigger)
    monkeypatch.setattr(stubbed_recorder_mod.rclpy, 'ok', lambda: True, raising=False)

    # Quest mode prints hint instead of calling a service.
    q_args = stubbed_recorder_mod.build_parser().parse_args([
        '--teleop', 'quest', '--cameras', 'cam_ext:/cam_ext/image',
    ])
    q_rec = stubbed_recorder_mod.EpisodeRecorder(q_args)
    assert q_rec.home_client is None
    q_rec.go_home()
    assert 'nút A' in capsys.readouterr().out

    # Leader mode: success
    l_args = stubbed_recorder_mod.build_parser().parse_args([
        '--teleop', 'leader', '--cameras', 'cam_ext:/cam_ext/image',
    ])
    l_rec = stubbed_recorder_mod.EpisodeRecorder(l_args)
    l_rec.home_client = _FakeClient(
        ready=True,
        future=_FakeFuture(response=types.SimpleNamespace(success=True, message='started')),
    )
    l_rec.go_home()
    assert '[Leader-Follower] HOME: started' in capsys.readouterr().out

    # Leader mode: rejected / failure
    l_rec.home_client = _FakeClient(
        ready=True,
        future=_FakeFuture(response=types.SimpleNamespace(success=False, message='busy')),
    )
    l_rec.go_home()
    assert 'Chưa về home được: busy' in capsys.readouterr().out

    # Leader mode: service unavailable
    l_rec.home_client = _FakeClient(ready=False)
    l_rec.go_home()
    assert 'Chưa thấy service /leader_follower/go_home' in capsys.readouterr().out

    # Leader mode: timeout removes pending request
    fake_now = [10.0]

    def _advancing_monotonic():
        val = fake_now[0]
        fake_now[0] += 1.1
        return val

    monkeypatch.setattr(stubbed_recorder_mod.time, 'monotonic', _advancing_monotonic)
    monkeypatch.setattr(stubbed_recorder_mod.time, 'sleep', lambda _s: None)
    pending = _FakeFuture(done=False)
    client = _FakeClient(ready=True, future=pending)
    l_rec.home_client = client
    l_rec.go_home()
    assert client.removed == [pending]
    assert 'Quá thời gian chờ phản hồi từ /leader_follower/go_home.' in capsys.readouterr().out


def test_recorder_main_blocks_home_while_recording(stubbed_recorder_mod, monkeypatch, capsys):
    calls = []

    class _FakeExecutor:
        def add_node(self, _node):
            pass

        def spin(self):
            pass

        def shutdown(self):
            pass

    class _FakeNode:
        def __init__(self, args):
            self.output_dir = Path('/tmp/b601_test_unused')
            self.recording = True

        def print_status(self):
            pass

        def go_home(self):
            calls.append('go_home')

        def stop_recording(self):
            self.recording = False

        def destroy_node(self):
            pass

    monkeypatch.setattr(stubbed_recorder_mod.rclpy, 'init', lambda: None, raising=False)
    monkeypatch.setattr(stubbed_recorder_mod.rclpy, 'ok', lambda: True, raising=False)
    monkeypatch.setattr(stubbed_recorder_mod.rclpy, 'try_shutdown', lambda: None, raising=False)
    monkeypatch.setattr(stubbed_recorder_mod, 'SingleThreadedExecutor', _FakeExecutor)
    monkeypatch.setattr(stubbed_recorder_mod, 'EpisodeRecorder', _FakeNode)
    monkeypatch.setattr(stubbed_recorder_mod, 'next_episode_index', lambda _d: 0)
    monkeypatch.setattr(stubbed_recorder_mod.time, 'sleep', lambda _s: None)
    monkeypatch.setattr(sys, 'argv', ['episode_recorder.py', '--teleop', 'leader'])

    inputs = iter(['home', 'h', 'q'])
    monkeypatch.setattr('builtins.input', lambda _prompt='': next(inputs))

    assert stubbed_recorder_mod.main() == 0
    out = capsys.readouterr().out
    assert calls == []
    assert out.count('dừng ghi trước khi dùng lệnh "home"') == 2
