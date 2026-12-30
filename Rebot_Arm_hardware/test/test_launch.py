"""Hardware launch configuration tests. Never starts ROS nodes or opens CAN."""

from pathlib import Path
import runpy
import xml.etree.ElementTree as ET

import pytest
import yaml


PACKAGE = Path(__file__).resolve().parents[1]
MOVEIT = PACKAGE.parent / "Rebot_Arm_moveit"
DESCRIPTION = PACKAGE.parent / "Rebot_Arm_description" / "RS_description"
LOADER = runpy.run_path(str(PACKAGE / "tools" / "hardware_description.py"))


@pytest.fixture
def description(tmp_path):
    for directory in ("launch", "meshes", "urdf"):
        (tmp_path / directory).symlink_to(DESCRIPTION / directory, target_is_directory=True)
    (tmp_path / "tools").symlink_to(DESCRIPTION.parent / "tools", target_is_directory=True)
    return tmp_path


def config():
    result = yaml.safe_load((PACKAGE / "config" / "motors.yaml").read_text())
    result["calibration_confirmed"] = False
    for index, motor in enumerate(result["joints"].values(), start=1):
        motor.update(motor_id=index, direction=1, motor_zero_rad=0.0,
                     motor_radians_per_joint_unit=100.0 if index == 7 else 1.0,
                     current_limit_a=1.0)
    return result


def build(description, configuration, monitor):
    return ET.fromstring(LOADER["_build_description"](description, configuration, monitor))


def test_config_allows_monitoring_but_blocks_control_until_confirmed(description):
    template = yaml.safe_load((PACKAGE / "config" / "motors.yaml").read_text())
    # Exercise both states regardless of the owner's current commissioning flag.
    template["calibration_confirmed"] = False
    robot = build(description, template, True)
    assert not robot.findall("ros2_control/joint/command_interface")
    with pytest.raises(ValueError, match="calibration_confirmed"):
        build(description, template, False)
    template["calibration_confirmed"] = True
    assert len(build(description, template, False).findall("ros2_control/joint/command_interface")) == 7
    template["joints"]["joint1"]["current_limit_a"] = None
    with pytest.raises(ValueError, match="joint1.current_limit_a"):
        build(description, template, False)


def test_monitor_has_only_state_interfaces_and_preserves_mimic(description):
    robot = build(description, config(), True)
    control = robot.find("ros2_control")
    assert len(robot.findall("ros2_control")) == 1
    assert control.find("hardware/plugin").text == "rebot_arm_rs_hardware/RSSystem"
    assert control.find("hardware/param[@name='read_only']").text == "true"
    assert control.find("hardware/param[@name='position_limit_tolerance_rad']").text == "0.05"
    assert not control.findall(".//command_interface")
    assert not control.findall(".//param[@name='initial_value']")
    assert len(control.findall("joint")) == 8
    follower = control.find("joint[@name='gripper_joint2']")
    assert follower.find("param[@name='motor_id']") is None
    assert follower.find("param[@name='mimic']").text == "gripper_joint1"
    assert robot.find("joint[@name='gripper_joint2']/mimic").get("multiplier") == "1"


def test_control_needs_calibration_and_has_seven_motor_commands(description):
    configuration = config()
    with pytest.raises(ValueError, match="calibration_confirmed"):
        build(description, configuration, False)
    configuration["calibration_confirmed"] = True
    control = build(description, configuration, False).find("ros2_control")
    assert len(control.findall(".//command_interface")) == 7
    assert control.find("hardware/param[@name='read_only']").text == "false"


def test_gravity_preview_exposes_arm_estimates_and_cannot_enable_torque(description):
    configuration = config()
    configuration["gravity_mode"] = "on"
    control = build(description, configuration, True).find("ros2_control")
    assert control.findtext("hardware/param[@name='gravity_mode']") == "preview"
    joints = [joint.get("name") for joint in control.findall("joint")
              if joint.find("state_interface[@name='gravity_torque']") is not None]
    assert joints == [f"joint{i}" for i in range(1, 7)]
    assert not control.findall(".//command_interface")


def test_gravity_feedforward_requires_mit_and_valid_scale(description):
    configuration = config()
    configuration.update(calibration_confirmed=True, control_mode="csp", gravity_mode="on")
    with pytest.raises(ValueError, match="requires MIT control"):
        build(description, configuration, False)
    configuration.update(control_mode="mit", gravity_scale=1.1)
    with pytest.raises(ValueError, match="gravity_scale"):
        build(description, configuration, False)


@pytest.mark.parametrize("change", ["duplicate_id", "host_collision", "bad_direction", "missing_scale", "wide_limits", "zero_current"])
def test_invalid_motor_configuration_is_rejected(description, change):
    configuration = config()
    configuration["calibration_confirmed"] = True
    motor = configuration["joints"]["joint2"]
    if change == "duplicate_id":
        motor["motor_id"] = 1
    elif change == "host_collision":
        motor["motor_id"] = 253
    elif change == "bad_direction":
        motor["direction"] = 0
    elif change == "missing_scale":
        motor["motor_radians_per_joint_unit"] = None
    elif change == "wide_limits":
        motor["position_min"] = -999
    elif change == "zero_current":
        motor["current_limit_a"] = 0
    with pytest.raises(ValueError):
        build(description, configuration, False)


@pytest.mark.parametrize("value", [-0.05, float("nan"), float("inf"), True, None])
def test_invalid_position_limit_tolerance_is_rejected_before_launch(description, value):
    configuration = config()
    configuration["position_limit_tolerance_rad"] = value
    with pytest.raises(ValueError, match="position_limit_tolerance_rad"):
        build(description, configuration, True)


def test_motors_yaml_keeps_safe_gravity_defaults():
    template = yaml.safe_load((PACKAGE / "config" / "motors.yaml").read_text())
    assert template["gravity_scale"] == 0.25
    assert template["gravity_ramp_s"] == 2.0
    assert template.get("gravity_mode") != "freedrive"


def test_freedrive_description_emits_no_commands_and_arm_gravity_states(description):
    configuration = config()
    configuration.update(calibration_confirmed=True, control_mode="mit")
    robot = ET.fromstring(LOADER["_build_description"](
        description, configuration, False,
        gravity_mode="freedrive", gravity_scale=0.8, freedrive_damping_scale=0.25))
    control = robot.find("ros2_control")
    assert not control.findall(".//command_interface")
    assert control.findtext("hardware/param[@name='gravity_mode']") == "freedrive"
    assert control.findtext("hardware/param[@name='gravity_scale']") == "0.8"
    assert control.findtext("hardware/param[@name='gravity_ramp_s']") == "2.0"
    assert control.findtext("hardware/param[@name='freedrive_damping_scale']") == "0.25"
    joints = [joint.get("name") for joint in control.findall("joint")
              if joint.find("state_interface[@name='gravity_torque']") is not None]
    assert joints == [f"joint{i}" for i in range(1, 7)]
    ff_joints = [joint.get("name") for joint in control.findall("joint")
                 if joint.find("state_interface[@name='gravity_feedforward']") is not None]
    assert ff_joints == [f"joint{i}" for i in range(1, 7)]


def test_freedrive_uses_default_scale_and_ramp_when_missing_from_yaml(description):
    configuration = config()
    configuration.update(calibration_confirmed=True, control_mode="mit")
    configuration.pop("gravity_scale", None)
    configuration.pop("gravity_ramp_s", None)
    control = ET.fromstring(LOADER["_build_description"](
        description, configuration, False, gravity_mode="freedrive")).find("ros2_control")
    assert control.findtext("hardware/param[@name='gravity_scale']") == "0.25"
    assert control.findtext("hardware/param[@name='gravity_ramp_s']") == "2.0"
    assert control.findtext("hardware/param[@name='freedrive_damping_scale']") == "0.3"


def test_freedrive_rejects_invalid_modes_and_config(description):
    configuration = config()
    configuration.update(calibration_confirmed=True, control_mode="mit")
    with pytest.raises(ValueError, match="read_only"):
        LOADER["_build_description"](description, configuration, True, gravity_mode="freedrive")
    with pytest.raises(ValueError, match="mit_tuning"):
        LOADER["_build_description"](description, configuration, False, mit_tuning=True, gravity_mode="freedrive")
    uncal = config()
    uncal.update(calibration_confirmed=False, control_mode="mit")
    with pytest.raises(ValueError, match="mode:=control/freedrive"):
        LOADER["_build_description"](description, uncal, False, gravity_mode="freedrive")
    csp_cfg = config()
    csp_cfg.update(calibration_confirmed=True, control_mode="csp")
    with pytest.raises(ValueError, match="MIT"):
        LOADER["_build_description"](description, csp_cfg, False, gravity_mode="freedrive")
    yaml_fd = config()
    yaml_fd.update(calibration_confirmed=True, control_mode="mit", gravity_mode="freedrive")
    with pytest.raises(ValueError, match="motors.yaml"):
        LOADER["_build_description"](description, yaml_fd, False)


@pytest.mark.parametrize("param,value", [
    ("gravity_scale", 0), ("gravity_scale", -0.1), ("gravity_scale", 1.1),
    ("gravity_scale", float("nan")), ("gravity_scale", float("inf")), ("gravity_scale", True),
    ("gravity_ramp_s", 0), ("gravity_ramp_s", -0.1), ("gravity_ramp_s", 0.49),
    ("gravity_ramp_s", float("nan")), ("gravity_ramp_s", float("inf")), ("gravity_ramp_s", True),
    ("freedrive_damping_scale", 0), ("freedrive_damping_scale", -0.1),
    ("freedrive_damping_scale", 0.049), ("freedrive_damping_scale", 1.1),
    ("freedrive_damping_scale", float("nan")), ("freedrive_damping_scale", float("inf")),
    ("freedrive_damping_scale", True),
])
def test_freedrive_rejects_invalid_numeric_parameters(description, param, value):
    configuration = config()
    configuration.update(calibration_confirmed=True, control_mode="mit")
    with pytest.raises(ValueError):
        LOADER["_build_description"](
            description, configuration, False, gravity_mode="freedrive", **{param: value})


def test_hardware_launch_validates_freedrive_mode_and_spawns_only_jsb(tmp_path):
    launch_mod = runpy.run_path(str(MOVEIT / "launch" / "hardware.launch.py"))
    from launch import LaunchContext
    cfg = config()
    cfg.update(calibration_confirmed=True, control_mode="mit")
    cfg_path = tmp_path / "motors.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    def make_context(mode, gravity_mode, moveit="true", path=cfg_path,
                     gravity_scale="config", gravity_ramp_s="config",
                     freedrive_damping_scale="0.3"):
        context = LaunchContext()
        context.launch_configurations.update({
            "motors_file": str(path),
            "mode": mode,
            "gravity_mode": gravity_mode,
            "gravity_scale": gravity_scale,
            "gravity_ramp_s": gravity_ramp_s,
            "freedrive_damping_scale": freedrive_damping_scale,
            "moveit": moveit,
            "rviz": "false",
        })
        return context

    for mode, gmode in [("monitor", "freedrive"), ("control", "freedrive"),
                        ("freedrive", "on"), ("freedrive", "off")]:
        with pytest.raises(ValueError):
            launch_mod["_setup"](make_context(mode, gmode))

    # motors.yaml with gravity_mode: freedrive rejected in all modes.
    bad_cfg = dict(cfg, gravity_mode="freedrive")
    bad_path = tmp_path / "bad_motors.yaml"
    bad_path.write_text(yaml.safe_dump(bad_cfg))
    for mode in ("freedrive", "control", "monitor"):
        with pytest.raises(ValueError, match="motors.yaml"):
            launch_mod["_setup"](make_context(mode, "config", path=bad_path))

    # Invalid numeric strings rejected in both freedrive and non-freedrive modes.
    for mode in ("freedrive", "control", "monitor"):
        for bad in ("nan", "inf", "0", "1.1", "abc"):
            with pytest.raises(ValueError):
                launch_mod["_setup"](make_context(mode, "config", gravity_scale=bad))
        for bad in ("nan", "inf", "0", "0.4", "abc"):
            with pytest.raises(ValueError):
                launch_mod["_setup"](make_context(mode, "config", gravity_ramp_s=bad))
        for bad in ("nan", "inf", "0", "0.04", "1.1", "abc"):
            with pytest.raises(ValueError):
                launch_mod["_setup"](make_context(mode, "config", freedrive_damping_scale=bad))

    actions = launch_mod["_setup"](make_context("freedrive", "config", moveit="true"))
    executables = [getattr(a, "_Node__node_executable", None) for a in actions]
    assert "spawner" in executables
    assert "move_group" not in executables
    spawner = next(a for a in actions if getattr(a, "_Node__node_executable", None) == "spawner")
    ctx = make_context("freedrive", "config", moveit="true")
    spawner_args = ["".join(sub.perform(ctx) for sub in arg) for arg in spawner.cmd]
    assert "joint_state_broadcaster" in spawner_args
    assert "arm_controller" not in spawner_args
    assert "gripper_controller" not in spawner_args

    # Regression checks for mode:=control and mode:=monitor.
    ctrl_actions = launch_mod["_setup"](make_context("control", "config", moveit="true"))
    ctrl_execs = [getattr(a, "_Node__node_executable", None) for a in ctrl_actions]
    assert "move_group" in ctrl_execs
    ctrl_spawner = next(a for a in ctrl_actions if getattr(a, "_Node__node_executable", None) == "spawner")
    ctrl_args = ["".join(sub.perform(make_context("control", "config")) for sub in arg) for arg in ctrl_spawner.cmd]
    assert {"joint_state_broadcaster", "arm_controller", "gripper_controller"}.issubset(ctrl_args)

    mon_actions = launch_mod["_setup"](make_context("monitor", "config", moveit="true"))
    mon_execs = [getattr(a, "_Node__node_executable", None) for a in mon_actions]
    assert "move_group" in mon_execs
    mon_spawner = next(a for a in mon_actions if getattr(a, "_Node__node_executable", None) == "spawner")
    mon_args = ["".join(sub.perform(make_context("monitor", "config")) for sub in arg) for arg in mon_spawner.cmd]
    assert "joint_state_broadcaster" in mon_args
    assert "arm_controller" not in mon_args
    assert "gripper_controller" not in mon_args
