"""Launch B601-RS cameras, hardware/mock control, target ghost, and VLA policy runner."""

from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path
import runpy
import shlex
import shutil
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    TimerAction,
)
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


JOINTS = [f'joint{i}' for i in range(1, 7)] + ['gripper_joint1']
REQUIRED_CHECKPOINT_FILES = (
    'config.json',
    'model.safetensors',
    'policy_preprocessor.json',
    'policy_postprocessor.json',
)
ROS_ENV_VARS = (
    'ROS_DOMAIN_ID',
    'ROS_LOCALHOST_ONLY',
    'RMW_IMPLEMENTATION',
    'CYCLONEDDS_URI',
    'FASTRTPS_DEFAULT_PROFILES_FILE',
)


def speed_override(value: str) -> float:
    """Return finite positive speed limit or ``math.inf`` when ``value == 'hardware'``."""
    raw = str(value).strip()
    if raw == 'hardware':
        return math.inf
    speed = float(raw)
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError(f'Speed override must be finite and positive (or "hardware"), got {value!r}')
    return speed


def resolve_rviz(rviz_arg: str, display: str | None = None) -> bool:
    """Resolve ``rviz`` launch flag (``'auto'`` | ``'true'`` | ``'false'``)."""
    mode = str(rviz_arg).strip().lower()
    if mode == 'true':
        return True
    if mode == 'false':
        return False
    if mode == 'auto':
        env_display = os.environ.get('DISPLAY', '') if display is None else display
        return bool(env_display and env_display.strip())
    raise ValueError(f'Invalid rviz mode {rviz_arg!r}; expected auto, true, or false')


def _expand_env_value(value: str) -> str:
    if value.startswith('file://~'):
        return 'file://' + os.path.expanduser(value[len('file://'):])
    if value.startswith('~'):
        return os.path.expanduser(value)
    return value


def _build_runner_shell_cmd(
    ws_setup: Path,
    runner_args: Sequence[str],
    env: Mapping[str, str] | None = None,
    pause_on_error: bool = True,
    ros_setup: Path = Path('/opt/ros/humble/setup.bash'),
) -> str:
    """Build shell command forwarding ROS 2 DDS/domain env vars into runner terminal."""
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
        + ' '.join(shlex.quote(part) for part in runner_args)
    )
    cmd = '; '.join(prefix_parts) + '; ' + run_cmd
    if pause_on_error:
        cmd += (
            '; status=$?; '
            'if [ "$status" -ne 0 ]; then '
            'echo ""; '
            'echo "[B601 VLA Runner] Đã thoát với mã lỗi $status."; '
            'read -r -p "Nhấn Enter để đóng cửa sổ..." _ || true; '
            'fi; '
            'exit "$status"'
        )
    return cmd


def _resolve_bool(arg_value: str, default_value: bool) -> bool:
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


def _validate_checkpoint(checkpoint_str: str) -> Path:
    ckpt = Path(checkpoint_str).expanduser().resolve()
    if ckpt.is_file():
        lower_name = ckpt.name.lower()
        if lower_name.endswith('.tar') or '.tar.' in lower_name or lower_name.endswith('.tgz'):
            raise ValueError(
                f'Checkpoint is a tar archive, not an extracted directory: {ckpt}. '
                f'Extract it first, e.g.: tar -xf {ckpt}'
            )
        raise ValueError(f'Checkpoint path is a file, expected a directory: {ckpt}')
    if not ckpt.is_dir():
        raise FileNotFoundError(f'Checkpoint directory not found: {ckpt}')
    missing = [name for name in REQUIRED_CHECKPOINT_FILES if not (ckpt / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f'Checkpoint directory {ckpt} is missing required file(s): {", ".join(missing)}'
        )
    return ckpt


def _setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    vla_share = Path(get_package_share_directory('rebot_arm_vla'))
    ws_setup = Path(get_package_prefix('rebot_arm_vla')).parent / 'setup.bash'
    hardware_share = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    description_share = Path(get_package_share_directory('rebot_arm_rs_description'))

    mode = value('mode')
    control = mode == 'control'
    mock = value('mock') == 'true'
    auto_preview = value('auto_preview') == 'true'
    if auto_preview and control:
        raise ValueError('auto_preview:=true is only allowed when mode:=monitor.')

    ckpt = _validate_checkpoint(value('checkpoint'))
    lerobot_python = Path(value('lerobot_python')).expanduser()
    if not lerobot_python.is_file():
        raise FileNotFoundError(f'LeRobot Python not found: {lerobot_python}')

    motors_file = Path(value('motors_file')).expanduser()
    if not motors_file.is_file():
        raise FileNotFoundError(f'motors.yaml not found: {motors_file}')
    motors = yaml.safe_load(motors_file.read_text(encoding='utf-8'))

    if not mock:
        interface = motors.get('can_interface', 'can0')
        flags = Path('/sys/class/net') / interface / 'flags'
        if not flags.is_file() or not (int(flags.read_text(encoding='utf-8').strip(), 16) & 1):
            raise RuntimeError(
                f'SocketCAN {interface} is absent or DOWN. Connect the adapter and bring up CAN.'
            )

    builder = runpy.run_path(str(hardware_share / 'tools' / 'hardware_description.py'))
    root = ET.fromstring(
        builder['_build_description'](
            description_share, motors, not control, gravity_mode=value('gravity_mode')
        )
    )
    controls = root.find('ros2_control')
    if controls is None:
        raise RuntimeError('Generated robot description is missing <ros2_control>.')
    if mock:
        controls.find('hardware/plugin').text = 'mock_components/GenericSystem'
        for joint in controls.findall('joint'):
            if joint.find("param[@name='mimic']") is not None:
                continue
            initial = {'joint2': 1.0, 'joint3': 1.2}.get(joint.get('name'), 0.0)
            state = joint.find("state_interface[@name='position']")
            ET.SubElement(state, 'param', {'name': 'initial_value'}).text = str(initial)

    arm_speed = speed_override(value('arm_speed'))
    gripper_speed = speed_override(value('gripper_speed'))
    lower: list[float] = []
    upper: list[float] = []
    velocity: list[float] = []
    for name, speed in zip(JOINTS, [arm_speed] * 6 + [gripper_speed]):
        joint = controls.find(f"joint[@name='{name}']")
        lower.append(float(joint.find("param[@name='position_min']").text))
        upper.append(float(joint.find("param[@name='position_max']").text))
        speed_limit = joint.find("param[@name='max_velocity']")
        v_lim = min(float(speed_limit.text), speed)
        velocity.append(v_lim)
        if control:
            speed_limit.text = str(v_lim)

    manager_config = {
        'update_rate': 100,
        'joint_state_broadcaster': {'type': 'joint_state_broadcaster/JointStateBroadcaster'},
    }
    controller_settings = {'controller_manager': {'ros__parameters': manager_config}}
    controllers = ['joint_state_broadcaster']
    if control:
        manager_config['vla_joint_controller'] = {
            'type': 'rebot_arm_teleop_quest/PositionStreamController'
        }
        controller_settings['vla_joint_controller'] = {
            'ros__parameters': {
                'joints': JOINTS,
                'lower': lower,
                'upper': upper,
                'max_velocity': velocity,
                'max_acceleration': [15.0] * 6 + [0.8],
                'command_timeout_s': 0.2,
            }
        }
        controllers.append('vla_joint_controller')

    enable_wrist = value('enable_wrist')
    enable_ext = value('enable_ext')
    cam_spec = _enabled_camera_spec(vla_share, enable_wrist, enable_ext)
    use_rviz = resolve_rviz(value('rviz'))

    settings_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode='w', prefix='b601-vla-controllers-', suffix='.yaml', delete=False
        ) as tmp:
            settings_path = Path(tmp.name)
            yaml.safe_dump(controller_settings, tmp)

        robot_description = {'robot_description': ET.tostring(root, encoding='unicode')}
        target_root = ET.fromstring(ET.tostring(root, encoding='unicode'))
        target_controls = target_root.find('ros2_control')
        if target_controls is not None:
            target_root.remove(target_controls)

        actions = [
            LogInfo(
                msg=(
                    f"B601-RS VLA policy: {'MOCK' if mock else 'REAL'} mode={mode} "
                    f"ckpt={ckpt} device={value('device')}"
                )
            ),
            RegisterEventHandler(
                OnShutdown(
                    on_shutdown=[
                        OpaqueFunction(function=lambda _: settings_path.unlink(missing_ok=True))
                    ]
                )
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(vla_share / 'launch' / 'cameras.launch.py')),
                launch_arguments={
                    'enable_wrist': enable_wrist,
                    'enable_ext': enable_ext,
                    'view': value('view'),
                }.items(),
            ),
            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                parameters=[robot_description],
            ),
            Node(
                package='controller_manager',
                executable='ros2_control_node',
                output='screen',
                parameters=[str(settings_path)],
                remappings=[('~/robot_description', '/robot_description')],
            ),
            Node(
                package='controller_manager',
                executable='spawner',
                output='screen',
                arguments=[
                    *controllers,
                    '--controller-manager',
                    '/controller_manager',
                    '--controller-manager-timeout',
                    '60',
                ],
            ),
            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                namespace='target',
                parameters=[
                    {
                        'robot_description': ET.tostring(target_root, encoding='unicode'),
                        'frame_prefix': 'target/',
                    }
                ],
                remappings=[('joint_states', '/vla/target_joint_states')],
            ),
            Node(
                package='tf2_ros',
                executable='static_transform_publisher',
                arguments=[
                    '--x', '0', '--y', '0', '--z', '0',
                    '--roll', '0', '--pitch', '0', '--yaw', '0',
                    '--frame-id', 'world',
                    '--child-frame-id', 'target/world',
                ],
            ),
        ]

        if use_rviz:
            quest_share = Path(get_package_share_directory('rebot_arm_teleop_quest'))
            quest_rviz = quest_share / 'config' / 'quest_preview.rviz'
            rviz_cfg = quest_rviz if quest_rviz.is_file() else (description_share / 'rviz' / 'rs.rviz')
            actions.append(
                Node(
                    package='rviz2',
                    executable='rviz2',
                    name='vla_preview_rviz',
                    arguments=['-d', str(rviz_cfg)],
                )
            )

        runner_args = [
            'ros2', 'run', 'rebot_arm_vla', 'policy_runner.py',
            '--checkpoint', str(ckpt),
            '--lerobot-python', str(lerobot_python),
            '--cameras', cam_spec,
            '--fps', value('fps'),
            '--device', value('device'),
            '--max-arm-step-rad', value('max_arm_step_rad'),
            '--max-gripper-step-m', value('max_gripper_step_m'),
            '--max-action-jump-rad', value('max_action_jump_rad'),
            '--infer-timeout-s', value('infer_timeout_s'),
            '--motors-file', str(motors_file),
            '--lower', *(repr(v) for v in lower),
            '--upper', *(repr(v) for v in upper),
        ]
        if not control:
            runner_args.append('--dry-run')
        if auto_preview:
            runner_args.append('--auto-preview')
        if value('abort_on_large_jump') == 'true':
            runner_args.append('--abort-on-large-jump')
        if value('no_amp') == 'true':
            runner_args.append('--no-amp')
        te_coeff = value('temporal_ensemble_coeff').strip()
        if te_coeff:
            runner_args.extend(['--temporal-ensemble-coeff', te_coeff])
        rtc_enabled = value('rtc') == 'true'
        if rtc_enabled and te_coeff:
            raise ValueError('rtc:=true cannot be combined with temporal_ensemble_coeff.')
        if rtc_enabled:
            runner_args.extend([
                '--rtc',
                '--rtc-execution-horizon', value('rtc_execution_horizon'),
                '--rtc-max-guidance-weight', value('rtc_max_guidance_weight'),
                '--rtc-prefetch-steps', value('rtc_prefetch_steps'),
                '--rtc-blend-steps', value('rtc_blend_steps'),
            ])
        n_action_steps = value('n_action_steps').strip()
        if n_action_steps:
            runner_args.extend(['--n-action-steps', n_action_steps])
        task = value('task').strip()
        if task:
            runner_args.extend(['--task', task])
        rename_map = value('rename_map').strip()
        if rename_map:
            runner_args.extend(['--rename-map', rename_map])

        if value('runner_terminal') == 'true':
            terminal = shutil.which('gnome-terminal')
            if terminal and os.environ.get('DISPLAY'):
                shell_cmd = _build_runner_shell_cmd(ws_setup, runner_args, pause_on_error=True)
                actions.append(
                    TimerAction(
                        period=3.0,
                        actions=[
                            ExecuteProcess(
                                cmd=[
                                    terminal,
                                    '--wait',
                                    '--title=B601 VLA Policy Runner',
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
                shell_cmd = _build_runner_shell_cmd(ws_setup, runner_args, pause_on_error=False)
                actions.append(
                    LogInfo(
                        msg='Không tìm thấy gnome-terminal/DISPLAY; hãy tự chạy runner ở terminal khác:\n  '
                        + shell_cmd
                    )
                )
        else:
            shell_cmd = _build_runner_shell_cmd(ws_setup, runner_args, pause_on_error=False)
            actions.append(
                TimerAction(
                    period=3.0,
                    actions=[
                        ExecuteProcess(
                            cmd=['bash', '-c', shell_cmd],
                            output='screen',
                            emulate_tty=True,
                        )
                    ],
                )
            )

        return actions
    except Exception:
        if settings_path is not None:
            settings_path.unlink(missing_ok=True)
        raise


def generate_launch_description():
    hardware = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    return LaunchDescription([
        DeclareLaunchArgument(
            'checkpoint',
            description='Path to extracted LeRobot policy checkpoint directory (required).',
        ),
        DeclareLaunchArgument('mode', default_value='monitor', choices=['monitor', 'control']),
        DeclareLaunchArgument('mock', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('arm_speed', default_value='0.8'),
        DeclareLaunchArgument('gripper_speed', default_value='0.15'),
        DeclareLaunchArgument('fps', default_value='20.0'),
        DeclareLaunchArgument('temporal_ensemble_coeff', default_value=''),
        DeclareLaunchArgument('rtc', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rtc_execution_horizon', default_value='10'),
        DeclareLaunchArgument('rtc_max_guidance_weight', default_value='10.0'),
        DeclareLaunchArgument('rtc_prefetch_steps', default_value='0'),
        DeclareLaunchArgument('rtc_blend_steps', default_value='4'),
        DeclareLaunchArgument('n_action_steps', default_value=''),
        DeclareLaunchArgument('task', default_value=''),
        DeclareLaunchArgument('rename_map', default_value=''),
        DeclareLaunchArgument('device', default_value='cuda'),
        DeclareLaunchArgument('no_amp', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('max_arm_step_rad', default_value='0.04'),
        DeclareLaunchArgument('max_gripper_step_m', default_value='0.005'),
        DeclareLaunchArgument('max_action_jump_rad', default_value='1.0'),
        DeclareLaunchArgument('infer_timeout_s', default_value='0.5'),
        DeclareLaunchArgument('abort_on_large_jump', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('enable_wrist', default_value='config', choices=['config', 'true', 'false']),
        DeclareLaunchArgument('enable_ext', default_value='config', choices=['config', 'true', 'false']),
        DeclareLaunchArgument('view', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='auto', choices=['auto', 'true', 'false']),
        DeclareLaunchArgument('runner_terminal', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument(
            'lerobot_python',
            default_value=str(Path.home() / 'miniforge3/envs/lerobot/bin/python'),
        ),
        DeclareLaunchArgument('motors_file', default_value=str(hardware / 'config' / 'motors.yaml')),
        DeclareLaunchArgument(
            'gravity_mode', default_value='config', choices=['config', 'off', 'preview', 'on']
        ),
        DeclareLaunchArgument('auto_preview', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=_setup),
    ])
