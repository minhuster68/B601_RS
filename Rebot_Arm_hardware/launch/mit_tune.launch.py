"""Start a dedicated MIT tuning session with simulated or real hardware."""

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


def setup(context):
    share = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    description = Path(get_package_share_directory('rebot_arm_rs_description'))
    path = Path(LaunchConfiguration('motors_file').perform(context)).expanduser().resolve()
    config = yaml.safe_load(path.read_text())
    real = LaunchConfiguration('hardware').perform(context) == 'true'
    builder = runpy.run_path(str(share / 'tools/hardware_description.py'))
    root = ET.fromstring(builder['_build_description'](description, config, False, mit_tuning=True))
    system = root.find('ros2_control')
    joints = []
    for joint in system.findall('joint'):
        if joint.find("command_interface[@name='position']") is None:
            continue
        name = joint.get('name')
        joints.append(name)
        speed = joint.find("param[@name='max_velocity']")
        speed.text = str(min(float(speed.text), .006 if name == 'gripper_joint1' else .10))
    if not real:
        system.find('hardware/plugin').text = 'mock_components/GenericSystem'

    ns = '/mit_tune'
    manager = f'{ns}/controller_manager'
    broadcaster = 'joint_state_broadcaster'
    position = 'mit_position'
    gains = ('mit_kp', 'mit_kd')
    settings = {
        manager: {'ros__parameters': {
            'update_rate': 100,
            broadcaster: {'type': 'joint_state_broadcaster/JointStateBroadcaster'},
            position: {'type': 'joint_trajectory_controller/JointTrajectoryController'},
            **{gain: {'type': 'forward_command_controller/ForwardCommandController'} for gain in gains},
        }},
        f'{ns}/{broadcaster}': {'ros__parameters': {'use_local_topics': True}},
        f'{ns}/{position}': {'ros__parameters': {
            'joints': joints,
            'command_interfaces': ['position'],
            'state_interfaces': ['position', 'velocity'],
            'state_publish_rate': 50.0,
            'allow_partial_joints_goal': True,
            'constraints': {'stopped_velocity_tolerance': 0.0, 'goal_time': 0.5},
        }},
        **{f'{ns}/{gain}': {'ros__parameters': {'joints': joints.copy(), 'interface_name': gain}}
           for gain in gains},
    }
    with NamedTemporaryFile(mode='w', prefix='b601-mit-tune-', suffix='.yaml', delete=False) as stream:
        yaml.safe_dump(settings, stream)
        parameter_file = Path(stream.name)
    return [
        LogInfo(msg=f"MIT tuning on {'real motors' if real else 'mock hardware'} using {path}"),
        RegisterEventHandler(OnShutdown(on_shutdown=[OpaqueFunction(
            function=lambda _: parameter_file.unlink(missing_ok=True))])),
        Node(package='robot_state_publisher', executable='robot_state_publisher', namespace=ns,
             parameters=[{'robot_description': ET.tostring(root, encoding='unicode')}],
             remappings=[('joint_states', f'{ns}/{broadcaster}/joint_states'),
                         ('/tf', f'{ns}/tf'), ('/tf_static', f'{ns}/tf_static')]),
        Node(package='controller_manager', executable='ros2_control_node', namespace=ns,
             parameters=[str(parameter_file)], output='screen',
             remappings=[('~/robot_description', f'{ns}/robot_description')]),
        Node(package='controller_manager', executable='spawner', namespace=ns, output='screen',
             arguments=[broadcaster, position, *gains, '-c', manager,
                        '--param-file', str(parameter_file), '--controller-manager-timeout', '20']),
    ]


def generate_launch_description():
    share = Path(get_package_share_directory('rebot_arm_rs_hardware'))
    return LaunchDescription([
        DeclareLaunchArgument('hardware', default_value='false', choices=('false', 'true'),
                              description='true enables real motors and holds their current pose.'),
        DeclareLaunchArgument('motors_file', default_value=str(share / 'config/motors.yaml')),
        OpaqueFunction(function=setup),
    ])
