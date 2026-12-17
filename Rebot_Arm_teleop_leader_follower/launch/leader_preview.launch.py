"""Visualize the leader through the B601-RS URDF without loading hardware."""

from pathlib import Path
import runpy

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory('rebot_arm_rs_description'))
    leader_share = Path(get_package_share_directory('rebot_arm_teleop_leader_follower'))
    loader = runpy.run_path(str(share / 'launch' / 'display.launch.py'))
    description = ParameterValue(loader['_robot_description'](share), value_type=str)
    namespace = 'leader_preview'
    tf_remaps = [('/tf', f'/{namespace}/tf'), ('/tf_static', f'/{namespace}/tf_static')]

    return LaunchDescription([
        DeclareLaunchArgument('port', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('baud', default_value='1000000'),
        DeclareLaunchArgument('calibration', default_value=str(leader_share / 'config' / 'leader_calibration.json'),
                              description='Calibration JSON created by leader_joint_states.py'),
        DeclareLaunchArgument('rviz', default_value='true'),
        Node(
            package='rebot_arm_teleop_leader_follower', executable='leader_joint_states.py',
            namespace=namespace, output='screen',
            arguments=['preview', '--port', LaunchConfiguration('port'), '--baud', LaunchConfiguration('baud'),
                       '--calibration', LaunchConfiguration('calibration')],
        ),
        Node(
            package='robot_state_publisher', executable='robot_state_publisher',
            namespace=namespace, parameters=[{'robot_description': description}], remappings=tf_remaps,
        ),
        Node(
            package='rviz2', executable='rviz2', namespace=namespace,
            condition=IfCondition(LaunchConfiguration('rviz')),
            arguments=['-d', str(share / 'rviz' / 'rs.rviz')],
            remappings=[*tf_remaps, ('/robot_description', f'/{namespace}/robot_description')],
        ),
    ])
