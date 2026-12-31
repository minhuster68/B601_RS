"""Monitor real follower encoders or run a gated joint position controller."""

import math
from pathlib import Path
import runpy
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnShutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


PACKAGE = 'rebot_arm_teleop_leader_follower'
NAMESPACE = 'leader_follower'
MANAGER = f'/{NAMESPACE}/controller_manager'
CONTROLLER = 'follower_joint_controller'
JOINTS = [f'joint{i}' for i in range(1, 7)] + ['gripper_joint1']


def speed_override(value):
    if value == 'hardware':
        return math.inf
    speed = float(value)
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError('Follower speed overrides must be finite and positive.')
    return speed


def setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    description_share = Path(get_package_share_directory('rebot_arm_rs_description'))
    hardware_share = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    motors = yaml.safe_load(Path(value('motors_file')).expanduser().read_text())
    calibration = Path(value('calibration')).expanduser()
    if not calibration.is_file():
        raise FileNotFoundError(f'Missing leader calibration: {calibration}')
    mock = value('mock') == 'true'
    control = value('mode') == 'control'
    if not mock:
        interface = motors['can_interface']
        flags = Path('/sys/class/net') / interface / 'flags'
        if not flags.is_file() or not int(flags.read_text().strip(), 16) & 1:
            raise RuntimeError(f'SocketCAN {interface} is absent or DOWN. Connect the adapter and bring up CAN.')

    builder = runpy.run_path(str(hardware_share / 'tools' / 'hardware_description.py'))
    root = ET.fromstring(builder['_build_description'](
        description_share, motors, not control, gravity_mode=value('gravity_mode')))
    controls = root.find('ros2_control')
    if mock:
        controls.find('hardware/plugin').text = 'mock_components/GenericSystem'

    manager_settings = {'update_rate': 100, 'joint_state_broadcaster': {
        'type': 'joint_state_broadcaster/JointStateBroadcaster'}}
    controller_settings = {MANAGER: {'ros__parameters': manager_settings}}
    controllers = ['joint_state_broadcaster']
    lower, upper = [], []
    if control:
        arm_speed = speed_override(value('arm_speed'))
        gripper_speed = speed_override(value('gripper_speed'))
        velocity = []
        for name, speed in zip(JOINTS, [arm_speed] * 6 + [gripper_speed]):
            joint = controls.find(f"joint[@name='{name}']")
            lower.append(float(joint.find("param[@name='position_min']").text))
            upper.append(float(joint.find("param[@name='position_max']").text))
            speed_limit = joint.find("param[@name='max_velocity']")
            velocity.append(min(float(speed_limit.text), speed))
            speed_limit.text = str(velocity[-1])
        tracking_error = [float(motors['joints'][name]['max_tracking_error']) for name in JOINTS]
        compliant_gripper = (not mock) and motors.get('control_mode') == 'mit'
        manager_settings[CONTROLLER] = {'type': 'rebot_arm_teleop_quest/PositionStreamController'}
        controller_settings[f'/{NAMESPACE}/{CONTROLLER}'] = {'ros__parameters': {
            'joints': JOINTS, 'lower': lower, 'upper': upper,
            # Keep braking distance within the command lead at the configured B601-RS speeds.
            'max_velocity': velocity, 'max_acceleration': [15.0] * 6 + [0.8], 'command_timeout_s': 0.2,
        }}
        controllers.append(CONTROLLER)

    with NamedTemporaryFile(mode='w', prefix='b601-leader-controllers-', suffix='.yaml', delete=False) as stream:
        yaml.safe_dump(controller_settings, stream)
        settings_path = Path(stream.name)

    description = {'robot_description': ET.tostring(root, encoding='unicode')}
    tf_remaps = [('/tf', f'/{NAMESPACE}/tf'), ('/tf_static', f'/{NAMESPACE}/tf_static')]
    manager_description_remap = [('~/robot_description', f'/{NAMESPACE}/robot_description')]
    leader_arguments = ['preview', '--port', value('port'), '--baud', value('baud'), '--calibration', str(calibration)]
    if control:
        leader_arguments.append('--unclamped')
    actions = [
        LogInfo(msg=f"{'MOCK' if mock else 'REAL B601-RS'} {value('mode')}: "
                f"{'motors hold at startup; following starts disarmed' if control else 'encoder monitoring'}"),
        RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(
            function=lambda _: settings_path.unlink(missing_ok=True))])),
        Node(package=PACKAGE, executable='leader_joint_states.py', namespace=NAMESPACE, output='screen',
             arguments=leader_arguments, remappings=[('joint_states', 'leader_joint_states')]),
        Node(package='robot_state_publisher', executable='robot_state_publisher', namespace=NAMESPACE,
             parameters=[description], remappings=tf_remaps),
        Node(package='controller_manager', executable='ros2_control_node', namespace=NAMESPACE, output='screen',
             parameters=[str(settings_path)], remappings=manager_description_remap),
        Node(package='controller_manager', executable='spawner', namespace=NAMESPACE, output='screen',
             arguments=[*controllers, '-c', MANAGER, '--param-file', str(settings_path),
                        '--controller-manager-timeout', '20']),
    ]
    if control:
        actions.append(Node(package=PACKAGE, executable='leader_follower.py', namespace=NAMESPACE, output='screen',
                            parameters=[{'lower': lower, 'upper': upper,
                                         'max_velocity': velocity,
                                         'tracking_error': tracking_error,
                                         'compliant_gripper': compliant_gripper,
                                         'terminal_enter': value('terminal_enter') == 'true'}]))
    if value('rviz') == 'true':
        actions.append(Node(package='rviz2', executable='rviz2', namespace=NAMESPACE,
                            arguments=['-d', str(description_share / 'rviz' / 'rs.rviz')],
                            remappings=[*tf_remaps, ('/robot_description', f'/{NAMESPACE}/robot_description')]))
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory(PACKAGE))
    hardware = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='monitor', choices=['monitor', 'control']),
        DeclareLaunchArgument('mock', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('terminal_enter', default_value='true', choices=['true', 'false'],
                              description='Toggle following with Enter in the launch terminal in control mode.'),
        DeclareLaunchArgument('port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('baud', default_value='1000000'),
        DeclareLaunchArgument('calibration', default_value=str(share / 'config' / 'leader_calibration.json')),
        DeclareLaunchArgument('motors_file', default_value=str(hardware / 'config' / 'motors.yaml')),
        DeclareLaunchArgument('gravity_mode', default_value='config', choices=['config', 'off', 'preview', 'on'],
                              description='Override URDF gravity compensation mode from motors.yaml.'),
        DeclareLaunchArgument('arm_speed', default_value='hardware',
                              description='Use motor limits or set a lower arm speed limit in rad/s.'),
        DeclareLaunchArgument('gripper_speed', default_value='hardware',
                              description='Use the motor limit or set a lower gripper speed limit in m/s.'),
        OpaqueFunction(function=setup),
    ])
