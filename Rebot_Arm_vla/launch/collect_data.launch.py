"""Launch B601-RS cameras, teleop (leader or quest), and HDF5 recorder together."""

from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import shlex
import shutil

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    GroupAction,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
import yaml


ROS_ENV_VARS = (
    'ROS_DOMAIN_ID',
    'ROS_LOCALHOST_ONLY',
    'RMW_IMPLEMENTATION',
    'CYCLONEDDS_URI',
    'FASTRTPS_DEFAULT_PROFILES_FILE',
)


def _expand_env_value(value: str) -> str:
    if value.startswith('file://~'):
        return 'file://' + os.path.expanduser(value[len('file://'):])
    if value.startswith('~'):
        return os.path.expanduser(value)
    return value


def _build_recorder_shell_cmd(
    ws_setup: Path,
    recorder_args: Sequence[str],
    env: Mapping[str, str] | None = None,
    pause_on_error: bool = True,
    ros_setup: Path = Path('/opt/ros/humble/setup.bash'),
) -> str:
    source_env = os.environ if env is None else env
    prefix_parts = ['unset PYTHONNOUSERSITE']
    for var in ROS_ENV_VARS:
        raw = source_env.get(var)
        if raw is not None:
            value = raw.strip()
            if value:
                prefix_parts.append(f'export {var}={shlex.quote(_expand_env_value(value))}')
    run_cmd = (
        f'source {shlex.quote(str(ros_setup))} && '
        f'source {shlex.quote(str(ws_setup))} && '
        + ' '.join(shlex.quote(part) for part in recorder_args)
    )
    cmd = '; '.join(prefix_parts) + '; ' + run_cmd
    if pause_on_error:
        cmd += (
            '; status=$?; '
            'if [ "$status" -ne 0 ]; then '
            'echo ""; '
            'echo "[B601 Recorder] Đã thoát với mã lỗi $status."; '
            'read -r -p "Nhấn Enter để đóng cửa sổ..." _ || true; '
            'fi; '
            'exit "$status"'
        )
    return cmd


def _resolve_bool(arg_value, default_value):
    if arg_value == 'config':
        return bool(default_value)
    return arg_value == 'true'


def _enabled_camera_spec(vla_share: Path, enable_wrist: str, enable_ext: str) -> str:
    cfg = yaml.safe_load((vla_share / 'config' / 'cameras.yaml').read_text(encoding='utf-8'))
    cameras = cfg.get('cameras', {})
    entries = []
    for key, node_name, toggle in (
        ('ext', 'cam_ext', enable_ext),
        ('wrist', 'cam_wrist', enable_wrist),
    ):
        if _resolve_bool(toggle, cameras.get(key, {}).get('enabled', False)):
            entries.append(f'{node_name}:/{node_name}/color/image_raw')
    if not entries:
        raise RuntimeError('Không có camera nào được bật. Kiểm tra config/cameras.yaml.')
    return ','.join(entries)


def _setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    vla_share = Path(get_package_share_directory('rebot_arm_vla'))
    ws_setup = Path(get_package_prefix('rebot_arm_vla')).parent / 'setup.bash'
    teleop = value('teleop')
    mode = value('mode')
    mock = value('mock')
    rviz = value('rviz')
    view = value('view')
    use_recorder = value('recorder') == 'true'
    enable_wrist = value('enable_wrist')
    enable_ext = value('enable_ext')

    actions = [
        LogInfo(msg=f'B601-RS data collection: teleop={teleop}, mode={mode}, mock={mock}, recorder={use_recorder}'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(vla_share / 'launch' / 'cameras.launch.py')),
            launch_arguments={
                'enable_wrist': enable_wrist,
                'enable_ext': enable_ext,
                'view': view,
            }.items(),
        ),
    ]

    if teleop == 'leader':
        leader_share = Path(get_package_share_directory('rebot_arm_teleop_leader_follower'))
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(leader_share / 'launch' / 'leader_hardware.launch.py')),
                launch_arguments={
                    'mode': mode,
                    'mock': mock,
                    'rviz': rviz,
                    'port': value('port'),
                    'arm_speed': value('arm_speed'),
                    'gripper_speed': value('gripper_speed'),
                    'terminal_enter': 'false' if use_recorder else 'true',
                }.items(),
            )
        )
    else:
        quest_share = Path(get_package_share_directory('rebot_arm_teleop_quest'))
        quest_mode = 'preview' if mode == 'monitor' else 'control'
        # Scope PYTHONNOUSERSITE=1 to Quest so Pinocchio uses system NumPy 1.x
        # while the recorder keeps access to user-installed h5py.
        actions.append(
            GroupAction(
                scoped=True,
                actions=[
                    SetEnvironmentVariable('PYTHONNOUSERSITE', '1'),
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(str(quest_share / 'launch' / 'quest_hardware.launch.py')),
                        launch_arguments={
                            'mode': quest_mode,
                            'mock': mock,
                            'rviz': rviz,
                            'rotation': value('rotation'),
                            'ik_backend': value('ik_backend'),
                        }.items(),
                    ),
                ],
            )
        )

    if use_recorder:
        cam_spec = _enabled_camera_spec(vla_share, enable_wrist, enable_ext)
        recorder_args = [
            'ros2', 'run', 'rebot_arm_vla', 'episode_recorder.py',
            '--teleop', teleop,
            '--cameras', cam_spec,
            '--output-dir', value('output_dir'),
            '--task', value('task'),
            '--instruction', value('instruction'),
            '--rate', value('rate'),
            '--compression', value('compression'),
        ]
        tactile = value('tactile').strip()
        if tactile:
            recorder_args.extend(['--tactile', tactile])
        if value('require_command') == 'true':
            recorder_args.append('--require-command')

        terminal = shutil.which('gnome-terminal')
        if terminal and os.environ.get('DISPLAY'):
            shell_cmd = _build_recorder_shell_cmd(ws_setup, recorder_args, pause_on_error=True)
            actions.append(
                TimerAction(
                    period=3.0,
                    actions=[
                        ExecuteProcess(
                            cmd=[
                                terminal,
                                '--wait',
                                '--title=B601 HDF5 Recorder',
                                '--',
                                'bash',
                                '-c',
                                shell_cmd,
                            ],
                            output='screen',
                        )
                    ],
                )
            )
        else:
            shell_cmd = _build_recorder_shell_cmd(ws_setup, recorder_args, pause_on_error=False)
            actions.append(
                LogInfo(
                    msg='Không tìm thấy gnome-terminal/DISPLAY; hãy tự chạy recorder ở terminal khác:\n  '
                    + shell_cmd
                )
            )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('teleop', default_value='leader', choices=['leader', 'quest']),
        DeclareLaunchArgument('mode', default_value='control', choices=['control', 'monitor']),
        DeclareLaunchArgument('mock', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('view', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('recorder', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('enable_wrist', default_value='config', choices=['config', 'true', 'false']),
        DeclareLaunchArgument('enable_ext', default_value='config', choices=['config', 'true', 'false']),
        DeclareLaunchArgument('port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('arm_speed', default_value='hardware'),
        DeclareLaunchArgument('gripper_speed', default_value='hardware'),
        DeclareLaunchArgument('rotation', default_value='rpy', choices=['fixed', 'rpy']),
        DeclareLaunchArgument('ik_backend', default_value='frax', choices=['frax', 'pinocchio']),
        DeclareLaunchArgument('output_dir', default_value='~/b601_datasets/pick_and_place_tray'),
        DeclareLaunchArgument('task', default_value='pick_and_place_tray'),
        DeclareLaunchArgument('instruction', default_value='pick up the object and place it into the tray'),
        DeclareLaunchArgument('rate', default_value='20.0'),
        DeclareLaunchArgument('tactile', default_value=''),
        DeclareLaunchArgument('compression', default_value='lzf', choices=['lzf', 'gzip', 'none']),
        DeclareLaunchArgument('require_command', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=_setup),
    ])
