"""Encoder-based Quest teleop. Default preview has NO command interfaces."""
import math
from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


_TUNING_KEYS = (
    'rate_hz',
    'input_timeout_s',
    'command_timeout_s',
    'soft_margin_rad',
    'acceleration_rad_s2',
    'gripper_acceleration_m_s2',
    'controller_acceleration_rad_s2',
    'controller_gripper_acceleration_m_s2',
    'home_velocity_rad_s',
    'home_acceleration_rad_s2',
    'home_gripper_velocity_m_s',
    'home_gripper_acceleration_m_s2',
)
_CONTROLLER_ONLY_KEYS = {
    'command_timeout_s',
    'controller_acceleration_rad_s2',
    'controller_gripper_acceleration_m_s2',
}


def _validate_tuning(tuning):
    if not isinstance(tuning, dict):
        raise ValueError(f'Teleop tuning must be a mapping, got {type(tuning).__name__}')
    for key in _TUNING_KEYS:
        if key not in tuning:
            raise ValueError(f'Missing teleop tuning parameter: {key}')
        val = tuning[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            raise ValueError(f'Teleop tuning parameter {key} must be finite and positive, got {val!r}')
    if not 10 <= tuning['rate_hz'] <= 100:
        raise ValueError(f"rate_hz must be in [10, 100], got {tuning['rate_hz']}")
    if tuning['controller_acceleration_rad_s2'] < tuning['acceleration_rad_s2']:
        raise ValueError(
            f"controller_acceleration_rad_s2 ({tuning['controller_acceleration_rad_s2']}) "
            f"must be >= acceleration_rad_s2 ({tuning['acceleration_rad_s2']})"
        )
    if tuning['controller_gripper_acceleration_m_s2'] < tuning['gripper_acceleration_m_s2']:
        raise ValueError(
            f"controller_gripper_acceleration_m_s2 ({tuning['controller_gripper_acceleration_m_s2']}) "
            f"must be >= gripper_acceleration_m_s2 ({tuning['gripper_acceleration_m_s2']})"
        )
    if tuning['home_acceleration_rad_s2'] > tuning['controller_acceleration_rad_s2']:
        raise ValueError(
            f"home_acceleration_rad_s2 ({tuning['home_acceleration_rad_s2']}) "
            f"must be <= controller_acceleration_rad_s2 ({tuning['controller_acceleration_rad_s2']})"
        )
    if tuning['home_gripper_acceleration_m_s2'] > tuning['controller_gripper_acceleration_m_s2']:
        raise ValueError(
            f"home_gripper_acceleration_m_s2 ({tuning['home_gripper_acceleration_m_s2']}) "
            f"must be <= controller_gripper_acceleration_m_s2 ({tuning['controller_gripper_acceleration_m_s2']})"
        )


def _setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)
    share = Path(get_package_share_directory('rebot_arm_teleop_quest'))
    hardware = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    description = Path(get_package_share_directory('rebot_arm_rs_description'))
    motors_file = str(Path(value('motors_file')).expanduser())
    motors = yaml.safe_load(Path(motors_file).read_text())
    tuning = yaml.safe_load((share / 'config/teleop.yaml').read_text())
    _validate_tuning(tuning)
    preview = value('mode') == 'preview'
    rotation = value('rotation')
    ik_backend = value('ik_backend')
    frax_python = Path(value('frax_python')).expanduser()
    if ik_backend == 'frax' and not frax_python.is_file():
        raise FileNotFoundError(f'FRAX Python not found at {frax_python}. See the Quest README.')
    mock = value('mock') == 'true'
    builder = runpy.run_path(str(hardware / 'tools/hardware_description.py'))
    xml = builder['_build_description'](description, motors, preview, gravity_mode=value('gravity_mode'))
    root = ET.fromstring(xml)
    controls = root.find('ros2_control')
    if mock:
        controls.find('hardware/plugin').text = 'mock_components/GenericSystem'
        for joint in controls.findall('joint'):
            if joint.find("param[@name='mimic']") is not None:
                continue
            initial = {'joint2': 1., 'joint3': 1.2}.get(joint.get('name'), 0.)
            state = joint.find("state_interface[@name='position']")
            ET.SubElement(state, 'param', {'name': 'initial_value'}).text = str(initial)
    robot = {'robot_description': ET.tostring(root, encoding='unicode')}
    controller_config = {
        'update_rate': 100,
        'joint_state_broadcaster': {'type': 'joint_state_broadcaster/JointStateBroadcaster'},
        'quest_joint_controller': {'type': 'rebot_arm_teleop_quest/PositionStreamController'},
    }
    actions = [
        LogInfo(msg=('MOCK TEST' if mock else 'REAL ENCODER') +
                (': PREVIEW ONLY, no motor command interfaces' if preview else ': CONTROL, motors will be enabled')),
        Node(package='robot_state_publisher', executable='robot_state_publisher', parameters=[robot]),
    ]
    # Controller-specific parameters must also reach the controller's ROS node.
    from tempfile import NamedTemporaryFile
    names = [f'joint{i}' for i in range(1, 7)] + ['gripper_joint1']
    lower, upper, velocity = [], [], []
    for name in names:
        joint = controls.find(f"joint[@name='{name}']")
        def number(key):
            return float(joint.find(f"param[@name='{key}']").text)
        lower.append(number('position_min')); upper.append(number('position_max'))
        velocity.append(number('max_velocity'))
    settings = {
        'controller_manager': {'ros__parameters': controller_config},
        'quest_joint_controller': {'ros__parameters': {
            'joints': names, 'lower': lower, 'upper': upper, 'max_velocity': velocity,
            'max_acceleration': (
                [tuning['controller_acceleration_rad_s2']] * 6
                + [tuning['controller_gripper_acceleration_m_s2']]
            ),
            'command_timeout_s': tuning['command_timeout_s'],
        }},
    }
    # Clean up the generated file at launch shutdown.
    temporary = NamedTemporaryFile(mode='w', prefix='b601-quest-controllers-', suffix='.yaml', delete=False)
    yaml.safe_dump(settings, temporary); temporary.close()
    from launch.actions import RegisterEventHandler, OpaqueFunction as Cleanup
    from launch.event_handlers import OnShutdown
    actions.append(Node(package='controller_manager', executable='ros2_control_node', output='screen',
        parameters=[temporary.name], remappings=[('~/robot_description', '/robot_description')]))
    actions.append(RegisterEventHandler(OnShutdown(on_shutdown=[Cleanup(
        function=lambda _: Path(temporary.name).unlink(missing_ok=True))])))
    controllers = ['joint_state_broadcaster'] + ([] if preview else ['quest_joint_controller'])
    actions.append(Node(package='controller_manager', executable='spawner', output='screen',
        arguments=controllers + ['--controller-manager', '/controller_manager', '--controller-manager-timeout', '60']))
    if value('endpoint') == 'true':
        actions.append(Node(package='ros_tcp_endpoint', executable='default_server_endpoint', output='screen',
                            parameters=[{'ROS_IP': '0.0.0.0', 'ROS_TCP_PORT': 10000}]))
    actions.append(Node(package='rebot_arm_teleop_quest', executable='quest_hardware.py', output='screen',
        additional_env={'PYTHONNOUSERSITE': '1'},
        parameters=[{**{k: v for k, v in tuning.items() if k not in _CONTROLLER_ONLY_KEYS},
                     'motors_file': motors_file, 'publish_commands': not preview,
                     'rotation_mode': rotation, 'ik_backend': ik_backend,
                     'frax_python': str(frax_python)}]))
    # A second robot model is a visualization only, with a separate description,
    # joint_states topic and TF prefix. It cannot write to ros2_control.
    root.remove(controls)
    actions.extend([
        Node(package='robot_state_publisher', executable='robot_state_publisher', namespace='target',
             parameters=[{'robot_description': ET.tostring(root, encoding='unicode'), 'frame_prefix': 'target/'}],
             remappings=[('joint_states', '/quest/target_joint_states')]),
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--x', '0', '--y', '0', '--z', '0', '--roll', '0', '--pitch', '0', '--yaw', '0',
                        '--frame-id', 'world', '--child-frame-id', 'target/world']),
    ])
    if value('rviz') == 'true':
        actions.append(Node(package='rviz2', executable='rviz2', name='quest_preview_rviz',
                            arguments=['-d', str(share / 'config/quest_preview.rviz')]))
    return actions


def generate_launch_description():
    hardware = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='preview', choices=['preview', 'control']),
        DeclareLaunchArgument('rotation', default_value='fixed', choices=['fixed', 'rpy'],
                              description='fixed: XYZ; rpy: XYZ + relative orientation'),
        DeclareLaunchArgument('ik_backend', default_value='pinocchio', choices=['pinocchio', 'frax']),
        DeclareLaunchArgument('frax_python', default_value=str(Path.home() / '.local/share/b601_rs/frax-ik/bin/python'),
                              description='Python executable in the FRAX environment.'),
        DeclareLaunchArgument('motors_file', default_value=str(hardware / 'config/motors.yaml')),
        DeclareLaunchArgument('gravity_mode', default_value='config', choices=['config', 'off', 'preview', 'on'],
                              description='Override URDF gravity compensation mode from motors.yaml.'),
        DeclareLaunchArgument('endpoint', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('mock', default_value='false', choices=['true', 'false'],
                              description='Use mock hardware for software tests, never opens SocketCAN'),
        OpaqueFunction(function=_setup),
    ])
