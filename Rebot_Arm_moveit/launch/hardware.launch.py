"""B601-RS real encoder monitoring or motor control through SocketCAN."""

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


def _build_description(description_share, moveit_share, config, read_only, gravity_mode=None):
    hardware_share = Path(get_package_share_directory("rebot_arm_rs_hardware"))
    builder = runpy.run_path(str(hardware_share / "tools" / "hardware_description.py"))
    return builder["_build_description"](description_share, config, read_only, gravity_mode=gravity_mode)


def _setup(context):
    description_share = Path(get_package_share_directory("rebot_arm_rs_description"))
    moveit_share = Path(get_package_share_directory("rebot_arm_moveit"))
    config_path = Path(LaunchConfiguration("motors_file").perform(context)).expanduser()
    config = yaml.safe_load(config_path.read_text())
    read_only = LaunchConfiguration("mode").perform(context) == "monitor"
    use_moveit = LaunchConfiguration("moveit").perform(context) == "true"
    use_rviz = LaunchConfiguration("rviz").perform(context) == "true"
    # Validation completes before any ROS nodes or CAN sockets are started.
    gravity_mode = LaunchConfiguration("gravity_mode").perform(context)
    description = {"robot_description": _build_description(
        description_share, moveit_share, config, read_only, gravity_mode)}
    controllers = ["joint_state_broadcaster"]
    if not read_only:
        controllers.extend(["arm_controller", "gripper_controller"])
    status = "READ-ONLY monitoring" if read_only else f"{config.get('control_mode', 'csp').upper()} CONTROL"
    actions = [
        LogInfo(msg=f"SocketCAN {config['can_interface']}: {status}"),
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[description]),
        Node(package="controller_manager", executable="ros2_control_node", output="screen",
             parameters=[str(moveit_share / "config" / "ros2_controllers.yaml")],
             remappings=[("~/robot_description", "/robot_description")]),
        Node(package="controller_manager", executable="spawner", output="screen",
             arguments=controllers + ["--controller-manager", "/controller_manager", "--controller-manager-timeout", "60"]),
    ]
    parameters = [description, {"use_sim_time": False}]
    if use_moveit:
        def load(name):
            return yaml.safe_load((moveit_share / "config" / name).read_text())
        planning_limits = load("joint_limits.yaml")
        for name, motor in config["joints"].items():
            planning_limits["joint_limits"][name]["max_velocity"] = min(
                planning_limits["joint_limits"][name]["max_velocity"], motor["max_velocity"])
        planning_limits["joint_limits"]["gripper_joint2"]["max_velocity"] = (
            planning_limits["joint_limits"]["gripper_joint1"]["max_velocity"])
        parameters.extend([
            {"robot_description_semantic": (moveit_share / "config" / "rebot_arm_rs.srdf").read_text()},
            {"robot_description_kinematics": load("kinematics.yaml")},
            {"robot_description_planning": planning_limits},
            {"planning_pipelines": ["ompl"], "default_planning_pipeline": "ompl", "ompl": load("ompl_planning.yaml")},
        ])
        # Humble constructs TrajectoryExecutionManager even when execution is
        # disabled. It still needs a controller manager plugin to initialize.
        execution = load("moveit_controllers.yaml")
        actions.append(Node(
            package="moveit_ros_move_group", executable="move_group", output="screen",
            parameters=parameters + [execution, {
                "allow_trajectory_execution": not read_only,
                "publish_robot_description_semantic": True, "publish_planning_scene": True,
                "publish_geometry_updates": True, "publish_state_updates": True,
                "publish_transforms_updates": True,
            }],
        ))
    if use_rviz:
        rviz_file = moveit_share / "config" / "moveit.rviz" if use_moveit else description_share / "rviz" / "rs.rviz"
        actions.append(Node(package="rviz2", executable="rviz2", name="hardware_rviz",
                            arguments=["-d", str(rviz_file)], parameters=parameters, output="screen"))
    return actions


def generate_launch_description():
    share = Path(get_package_share_directory("rebot_arm_rs_hardware"))
    return LaunchDescription([
        DeclareLaunchArgument("motors_file", default_value=str(share / "config" / "motors.yaml"),
                              description="YAML with actual motor IDs, calibration and limits."),
        DeclareLaunchArgument("mode", default_value="monitor", choices=["monitor", "control"],
                              description="Read-only encoder monitoring or calibrated motor control."),
        DeclareLaunchArgument("gravity_mode", default_value="config", choices=["config", "off", "preview", "on"],
                              description="Override URDF gravity compensation mode from motors.yaml."),
        DeclareLaunchArgument("moveit", default_value="true", choices=["true", "false"],
                              description="Run MoveIt; trajectory execution is disabled in monitor mode."),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"],
                              description="Open RViz visualization."),
        OpaqueFunction(function=_setup),
    ])
