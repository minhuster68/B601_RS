"""Build ros2_control hardware metadata from calibrated motor mapping."""
import math
import runpy
import xml.etree.ElementTree as ET

def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Fill a finite number for {label} in motors.yaml")
    return value


def _id(value, label):
    _number(value, label)
    if int(value) != value or not 1 <= value <= 254:
        raise ValueError(f"{label} must be an integer in [1,254]")
    return int(value)


def _build_description(description_share, config, read_only, mit_tuning=False,
                       gravity_mode=None, gravity_scale=None, gravity_ramp_s=None,
                       freedrive_damping_scale=None):
    loader = runpy.run_path(str(description_share / "launch" / "display.launch.py"))
    root = ET.fromstring(loader["_robot_description"](description_share))
    ET.SubElement(root, "link", {"name": "world"})
    fixed = ET.SubElement(root, "joint", {"name": "world_to_base", "type": "fixed"})
    ET.SubElement(fixed, "parent", {"link": "world"})
    ET.SubElement(fixed, "child", {"link": "base_link"})
    for control in root.findall("ros2_control"):
        root.remove(control)
    independent = {joint.get("name"): joint for joint in root.findall("joint")
                   if joint.get("type") in ("revolute", "prismatic") and joint.find("mimic") is None}
    if set(config.get("joints", {})) != set(independent):
        raise ValueError("motors.yaml must map exactly joint1..joint6 and gripper_joint1")
    if type(config.get("calibration_confirmed")) is not bool:
        raise ValueError("calibration_confirmed must be a YAML boolean")
    if not read_only and not config["calibration_confirmed"]:
        raise ValueError("mode:=control/freedrive requires calibration_confirmed: true in motors.yaml")
    interface = config.get("can_interface")
    if not isinstance(interface, str) or not interface or len(interface.encode()) >= 16:
        raise ValueError("Invalid can_interface in motors.yaml")
    host = _id(config.get("host_id"), "host_id")
    control = ET.SubElement(root, "ros2_control", {"name": "RebotArmRSSystem", "type": "system"})
    hardware = ET.SubElement(control, "hardware")
    ET.SubElement(hardware, "plugin").text = "rebot_arm_rs_hardware/RSSystem"

    def parameter(parent, name, value):
        if isinstance(value, bool):
            value = str(value).lower()
        ET.SubElement(parent, "param", {"name": name}).text = str(value)

    parameter(hardware, "can_interface", interface)
    parameter(hardware, "host_id", host)
    parameter(hardware, "read_only", read_only)
    parameter(hardware, "calibration_confirmed", config["calibration_confirmed"])
    control_mode = config.get("control_mode", "csp")
    if control_mode not in ("mit", "csp"):
        raise ValueError("control_mode must be mit or csp")
    if mit_tuning and (read_only or control_mode != "mit"):
        raise ValueError("Gain tuning requires control_mode: mit and command interfaces")
    parameter(hardware, "control_mode", control_mode)
    if config.get("gravity_mode") == "freedrive":
        raise ValueError("gravity_mode: freedrive cannot be configured in motors.yaml; use mode:=freedrive")
    if gravity_mode is None or gravity_mode == "config":
        gravity_mode = config.get("gravity_mode", "off")
    # A read-only launch can always display the estimate.
    if read_only and gravity_mode == "on":
        gravity_mode = "preview"
    if gravity_mode not in ("off", "preview", "on", "freedrive"):
        raise ValueError("gravity_mode must be off, preview, on or freedrive")
    if gravity_mode == "freedrive":
        if read_only:
            raise ValueError("gravity_mode: freedrive is incompatible with read_only mode")
        if mit_tuning:
            raise ValueError("gravity_mode: freedrive cannot be combined with mit_tuning")
        if control_mode != "mit":
            raise ValueError("gravity_mode: freedrive requires MIT control")
    if gravity_mode == "on" and control_mode != "mit":
        raise ValueError("gravity_mode: on requires MIT control")
    if gravity_mode != "off":
        parameter(hardware, "gravity_mode", gravity_mode)
    if gravity_scale is not None:
        scale_override = _number(gravity_scale, "gravity_scale")
        if not 0 < scale_override <= 1:
            raise ValueError("gravity_scale must be in (0,1]")
    if gravity_ramp_s is not None:
        ramp_override = _number(gravity_ramp_s, "gravity_ramp_s")
        if ramp_override < 0.5:
            raise ValueError("gravity_ramp_s must be >= 0.5")
    if gravity_mode in ("on", "freedrive"):
        scale_value = config.get("gravity_scale", 0.25) if gravity_scale is None else gravity_scale
        ramp_value = config.get("gravity_ramp_s", 2.0) if gravity_ramp_s is None else gravity_ramp_s
        scale = _number(scale_value, "gravity_scale")
        ramp = _number(ramp_value, "gravity_ramp_s")
        if not 0 < scale <= 1 or ramp < 0.5:
            raise ValueError("gravity_scale must be in (0,1] and gravity_ramp_s must be >= 0.5")
        parameter(hardware, "gravity_scale", scale)
        parameter(hardware, "gravity_ramp_s", ramp)
    if freedrive_damping_scale is not None:
        damping = _number(freedrive_damping_scale, "freedrive_damping_scale")
        if not 0.05 <= damping <= 1:
            raise ValueError("freedrive_damping_scale must be in [0.05,1]")
    if gravity_mode == "freedrive":
        damping_value = 0.3 if freedrive_damping_scale is None else freedrive_damping_scale
        damping = _number(damping_value, "freedrive_damping_scale")
        if not 0.05 <= damping <= 1:
            raise ValueError("freedrive_damping_scale must be in [0.05,1]")
        parameter(hardware, "freedrive_damping_scale", damping)
    if mit_tuning:
        parameter(hardware, "mit_tuning", True)
    for key in ("feedback_timeout_s", "startup_timeout_s", "poll_rate_hz", "max_control_period_s", "watchdog_ms"):
        parameter(hardware, key, _number(config.get(key), key))
    tolerance = _number(config.get("position_limit_tolerance_rad", 0.05), "position_limit_tolerance_rad")
    if tolerance < 0:
        raise ValueError("position_limit_tolerance_rad must be nonnegative")
    parameter(hardware, "position_limit_tolerance_rad", tolerance)

    ids = set()
    for name, source in independent.items():
        motor = config["joints"][name]
        motor_id = _id(motor.get("motor_id"), f"{name}.motor_id")
        if motor_id == host or motor_id in ids:
            raise ValueError(f"Duplicate motor ID or host/motor ID collision at {name}")
        ids.add(motor_id)
        if motor.get("direction") not in (-1, 1) or isinstance(motor.get("direction"), bool):
            raise ValueError(f"Set {name}.direction to +1 or -1")
        joint = ET.SubElement(control, "joint", {"name": name})
        parameter(joint, "motor_id", motor_id)
        for key in ("direction", "motor_zero_rad", "joint_zero", "motor_radians_per_joint_unit",
                    "max_velocity", "max_tracking_error"):
            parameter(joint, key, _number(motor.get(key), f"{name}.{key}"))
        if motor["motor_radians_per_joint_unit"] <= 0 or motor["max_tracking_error"] <= 0:
            raise ValueError(f"{name}: scale and tracking error must be positive")
        original_limit = source.find("limit")
        lower = _number(motor.get("position_min", float(original_limit.get("lower"))), f"{name}.position_min")
        upper = _number(motor.get("position_max", float(original_limit.get("upper"))), f"{name}.position_max")
        if not float(original_limit.get("lower")) <= lower < upper <= float(original_limit.get("upper")):
            raise ValueError(f"{name}: hardware position limits must stay inside the URDF limits")
        if not 0 < motor["max_velocity"] <= float(original_limit.get("velocity")):
            raise ValueError(f"{name}: invalid max_velocity")
        parameter(joint, "position_min", lower)
        parameter(joint, "position_max", upper)
        current = motor.get("current_limit_a")
        if current is None and read_only:
            current = 0.0
        _number(current, f"{name}.current_limit_a")
        if current < 0 or (not read_only and current <= 0):
            raise ValueError(f"{name}: control requires a positive current_limit_a")
        parameter(joint, "current_limit_a", current)
        if not read_only:
            if control_mode == "mit":
                model = motor.get("model")
                if model not in ("RS06", "RS00"):
                    raise ValueError(f"{name}: MIT requires model RS06 or RS00")
                parameter(joint, "model", model)
                for key in ("mit_kp", "mit_kd", "mit_torque_limit_nm"):
                    parameter(joint, key, _number(motor.get(key), f"{name}.{key}"))
                if name == "gripper_joint1":
                    key = "mit_hold_torque_limit_nm"
                    parameter(joint, key, _number(motor.get(key), f"{name}.{key}"))
                    if "mit_motor_damping" in motor:
                        key = "mit_motor_damping"
                        parameter(joint, key, _number(motor[key], f"{name}.{key}"))
            if gravity_mode != "freedrive":
                command = ET.SubElement(joint, "command_interface", {"name": "position"})
                parameter(command, "min", lower)
                parameter(command, "max", upper)
        ET.SubElement(joint, "state_interface", {"name": "position"})
        ET.SubElement(joint, "state_interface", {"name": "velocity"})
        if gravity_mode != "off" and source.get("type") == "revolute":
            ET.SubElement(joint, "state_interface", {"name": "gravity_torque"})
            ET.SubElement(joint, "state_interface", {"name": "gravity_feedforward"})
        if mit_tuning:
            for gain in ("mit_kp", "mit_kd"):
                ET.SubElement(joint, "command_interface", {"name": gain})
                state = ET.SubElement(joint, "state_interface", {"name": gain})
                parameter(state, "initial_value", motor[gain])

    for source in root.findall("joint"):
        mimic = source.find("mimic")
        if mimic is None:
            continue
        if mimic.get("joint") not in independent:
            raise ValueError("Mimic parent must be an independently controlled motor joint")
        joint = ET.SubElement(control, "joint", {"name": source.get("name")})
        parameter(joint, "mimic", mimic.get("joint"))
        parameter(joint, "multiplier", float(mimic.get("multiplier", "1")))
        parameter(joint, "offset", float(mimic.get("offset", "0")))
        ET.SubElement(joint, "state_interface", {"name": "position"})
        ET.SubElement(joint, "state_interface", {"name": "velocity"})
    return ET.tostring(root, encoding="unicode")


