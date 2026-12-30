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


def _optional_float(text, name):
    if text == "config":
        return None
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"{name} must be a finite number or 'config'") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number or 'config'")
    return value


def _build_description(description_share, moveit_share, config, read_only, gravity_mode=None,
                       gravity_scale=None, gravity_ramp_s=None, freedrive_damping_scale=None):
    hardware_share = Path(get_package_share_directory("rebot_arm_rs_hardware"))
    builder = runpy.run_path(str(hardware_share / "tools" / "hardware_description.py"))
    return builder["_build_description"](
        description_share, config, read_only, gravity_mode=gravity_mode,
        gravity_scale=gravity_scale, gravity_ramp_s=gravity_ramp_s,
        freedrive_damping_scale=freedrive_damping_scale)


def _setup(context):
    description_share = Path(get_package_share_directory("rebot_arm_rs_description"))
    moveit_share = Path(get_package_share_directory("rebot_arm_moveit"))
    config_path = Path(LaunchConfiguration("motors_file").perform(context)).expanduser()
    config = yaml.safe_load(config_path.read_text())
    mode = LaunchConfiguration("mode").perform(context)
    read_only = mode == "monitor"
    freedrive = mode == "freedrive"
    use_moveit = LaunchConfiguration("moveit").perform(context) == "true"
    use_rviz = LaunchConfiguration("rviz").perform(context) == "true"
    # Validation completes before any ROS nodes or CAN sockets are started.
    if config.get("gravity_mode") == "freedrive":
        raise ValueError("gravity_mode: freedrive cannot be configured in motors.yaml; use mode:=freedrive")
    gravity_mode = LaunchConfiguration("gravity_mode").perform(context)
    if freedrive:
        if gravity_mode not in ("config", "freedrive"):
            raise ValueError("mode:=freedrive requires gravity_mode to be 'config' or 'freedrive'")
        gravity_mode = "freedrive"
    elif gravity_mode == "freedrive":
        raise ValueError("gravity_mode:=freedrive requires mode:=freedrive")
    gravity_scale = _optional_float(LaunchConfiguration("gravity_scale").perform(context), "gravity_scale")
    gravity_ramp_s = _optional_float(LaunchConfiguration("gravity_ramp_s").perform(context), "gravity_ramp_s")
    damping_text = LaunchConfiguration("freedrive_damping_scale").perform(context)
    freedrive_damping_scale = _optional_float(damping_text, "freedrive_damping_scale")
    description = {"robot_description": _build_description(
        description_share, moveit_share, config, read_only,
        gravity_mode=gravity_mode, gravity_scale=gravity_scale,
        gravity_ramp_s=gravity_ramp_s, freedrive_damping_scale=freedrive_damping_scale)}
    controllers = ["joint_state_broadcaster"]
    if not read_only and not freedrive:
        controllers.extend(["arm_controller", "gripper_controller"])
    actions = []
    if freedrive and use_moveit:
        actions.append(LogInfo(msg="MoveIt is disabled in mode:=freedrive"))
        use_moveit = False
    if read_only:
        status = "READ-ONLY monitoring"
    elif freedrive:
        eff_scale = config.get("gravity_scale", 0.25) if gravity_scale is None else gravity_scale
        eff_ramp = config.get("gravity_ramp_s", 2.0) if gravity_ramp_s is None else gravity_ramp_s
        eff_damp = 0.3 if freedrive_damping_scale is None else freedrive_damping_scale
        status = (f"MIT FREEDRIVE (gravity_scale={eff_scale}, gravity_ramp_s={eff_ramp}, "
                  f"freedrive_damping_scale={eff_damp}; "
                  f"gripper torque disabled/read-only (must stay powered on CAN))")
    else:
        status = f"{config.get('control_mode', 'csp').upper()} CONTROL"
    actions.extend([
        LogInfo(msg=f"SocketCAN {config['can_interface']}: {status}"),
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[description]),
        Node(package="controller_manager", executable="ros2_control_node", output="screen",
             parameters=[str(moveit_share / "config" / "ros2_controllers.yaml")],
             remappings=[("~/robot_description", "/robot_description")]),
        Node(package="controller_manager", executable="spawner", output="screen",
             arguments=controllers + ["--controller-manager", "/controller_manager", "--controller-manager-timeout", "60"]),
    ])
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
        DeclareLaunchArgument("mode", default_value="monitor", choices=["monitor", "control", "freedrive"],
                              description="Read-only monitoring, calibrated motor control, or MIT freedrive."),
        DeclareLaunchArgument("gravity_mode", default_value="config",
                              choices=["config", "off", "preview", "on", "freedrive"],
                              description="Override URDF gravity compensation mode from motors.yaml."),
        DeclareLaunchArgument("gravity_scale", default_value="config",
                              description="Override gravity_scale from motors.yaml (0 < scale <= 1)."),
        DeclareLaunchArgument("gravity_ramp_s", default_value="config",
                              description="Override gravity_ramp_s from motors.yaml (>= 0.5 s)."),
        DeclareLaunchArgument("freedrive_damping_scale", default_value="0.3",
                              description="Fraction of mit_kd used for damping in mode:=freedrive (0.05 <= scale <= 1)."),
        DeclareLaunchArgument("moveit", default_value="true", choices=["true", "false"],
                              description="Run MoveIt; trajectory execution is disabled in monitor mode."),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"],
                              description="Open RViz visualization."),
        OpaqueFunction(function=_setup),
    ])
