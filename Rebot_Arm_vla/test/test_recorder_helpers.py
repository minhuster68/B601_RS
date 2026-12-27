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
        pass

    class _QoSProfile:
        def __init__(self, *args, **kwargs):
            pass

    class _Policy:
        BEST_EFFORT = 0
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
