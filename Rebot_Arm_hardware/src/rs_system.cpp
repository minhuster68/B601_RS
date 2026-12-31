#include "rebot_arm_rs_hardware/rs_system.hpp"

#include <hardware_interface/types/hardware_interface_type_values.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <thread>

namespace rebot_arm_rs_hardware
{
namespace
{
const auto logger = rclcpp::get_logger("rebot_arm_rs_hardware");
using Parameters = std::unordered_map<std::string, std::string>;

std::string required(const Parameters & parameters, const std::string & name)
{
  const auto entry = parameters.find(name);
  if (entry == parameters.end() || entry->second.empty()) {
    throw std::invalid_argument("Missing hardware parameter: " + name);
  }
  return entry->second;
}

double number(const Parameters & parameters, const std::string & name)
{
  const auto text = required(parameters, name);
  std::size_t count = 0;
  const auto result = std::stod(text, &count);
  if (count != text.size() || !std::isfinite(result)) {
    throw std::invalid_argument("Invalid finite number for " + name);
  }
  return result;
}

bool boolean(const Parameters & parameters, const std::string & name)
{
  const auto text = required(parameters, name);
  if (text == "true") {return true;}
  if (text == "false") {return false;}
  throw std::invalid_argument(name + " must be true or false");
}

uint8_t id(const Parameters & parameters, const std::string & name)
{
  const auto result = number(parameters, name);
  if (result < 1 || result > 254 || std::floor(result) != result) {
    throw std::invalid_argument(name + " must be an integer in [1,254]");
  }
  return static_cast<uint8_t>(result);
}

bool has_interfaces(
  const std::vector<hardware_interface::InterfaceInfo> & interfaces,
  const std::set<std::string> & expected)
{
  std::set<std::string> names;
  for (const auto & interface : interfaces) {names.insert(interface.name);}
  return names == expected && interfaces.size() == expected.size();
}
}  // namespace

double RSSystem::Motor::to_joint(double angle) const
{
  return joint_zero + direction * (angle - motor_zero) / scale;
}

double RSSystem::Motor::to_motor(double position) const
{
  return motor_zero + direction * scale * (position - joint_zero);
}

RSSystem::~RSSystem() {close();}
RSSystem::Clock::time_point RSSystem::now() const {return Clock::now();}
std::unique_ptr<CanTransport> RSSystem::make_transport() {return std::make_unique<SocketCan>(!read_only_);}

RSSystem::CallbackReturn RSSystem::on_init(const hardware_interface::HardwareInfo & info)
{
  if (SystemInterface::on_init(info) != CallbackReturn::SUCCESS) {return CallbackReturn::ERROR;}
  try {
    close();
    gravity_model_.reset();
    motors_.clear();
    mimics_.clear();
    freedrive_ = false;
    gravity_enabled_ = false;
    gravity_scale_ = 0.25;
    gravity_ramp_s_ = 2.0;
    freedrive_damping_scale_ = 0.3;
    const auto & parameters = info_.hardware_parameters;
    interface_ = required(parameters, "can_interface");
    host_ = id(parameters, "host_id");
    read_only_ = boolean(parameters, "read_only");
    calibrated_ = boolean(parameters, "calibration_confirmed");
    const auto mode = parameters.count("control_mode") ? required(parameters, "control_mode") : "csp";
    if (mode != "mit" && mode != "csp") {
      throw std::invalid_argument("control_mode must be mit or csp");
    }
    mit_ = mode == "mit";
    mit_tuning_ = parameters.count("mit_tuning") && boolean(parameters, "mit_tuning");
    if (mit_tuning_ && (!mit_ || read_only_)) {
      throw std::invalid_argument("MIT gain tuning requires MIT motion mode");
    }
    const auto gravity_mode = parameters.count("gravity_mode") ?
      required(parameters, "gravity_mode") : "off";
    if (gravity_mode != "off" && gravity_mode != "preview" &&
      gravity_mode != "on" && gravity_mode != "freedrive")
    {
      throw std::invalid_argument("gravity_mode must be off, preview, on or freedrive");
    }
    freedrive_ = gravity_mode == "freedrive";
    gravity_enabled_ = gravity_mode == "on" || freedrive_;
    if (freedrive_) {
      if (mit_tuning_) {
        throw std::invalid_argument("Freedrive cannot be combined with MIT gain tuning");
      }
      freedrive_damping_scale_ = number(parameters, "freedrive_damping_scale");
      if (freedrive_damping_scale_ < 0.05 || freedrive_damping_scale_ > 1.0) {
        throw std::invalid_argument("freedrive_damping_scale must be in [0.05,1]");
      }
    }
    if (gravity_enabled_) {
      gravity_scale_ = number(parameters, "gravity_scale");
      gravity_ramp_s_ = number(parameters, "gravity_ramp_s");
      if (!mit_ || read_only_ || gravity_scale_ <= 0 || gravity_scale_ > 1 || gravity_ramp_s_ < 0.5) {
        throw std::invalid_argument(
          "Gravity feedforward requires MIT motion, gravity_scale in (0,1] and gravity_ramp_s >= 0.5");
      }
    }
    feedback_timeout_ = number(parameters, "feedback_timeout_s");
    startup_timeout_ = number(parameters, "startup_timeout_s");
    const double rate = number(parameters, "poll_rate_hz");
    max_control_period_ = number(parameters, "max_control_period_s");
    position_limit_tolerance_rad_ = parameters.count("position_limit_tolerance_rad") ?
      number(parameters, "position_limit_tolerance_rad") : 0.05;
    if (position_limit_tolerance_rad_ < 0) {
      throw std::invalid_argument("position_limit_tolerance_rad must be nonnegative");
    }
    const double watchdog_ms = number(parameters, "watchdog_ms");
    if (rate < 1 || rate > 100 || feedback_timeout_ < 2 / rate || startup_timeout_ <= 0 ||
      startup_timeout_ > 10 || max_control_period_ <= 0 ||
      max_control_period_ >= feedback_timeout_ || watchdog_ms < 20 || watchdog_ms > 1000 ||
      feedback_timeout_ * 1000 >= watchdog_ms)
    {
      throw std::invalid_argument("Invalid poll, feedback, startup, control-period or watchdog timing");
    }
    if (!read_only_ && !calibrated_) {
      throw std::invalid_argument("Motion requires calibration_confirmed=true");
    }
    poll_period_ = 1 / rate;
    watchdog_ticks_ = static_cast<uint32_t>(std::lround(watchdog_ms * 20));
    if (info_.joints.empty() || info_.joints.size() > 32) {
      throw std::invalid_argument("Expected 1..32 ros2_control joints");
    }
    std::map<std::string, std::size_t> joints;
    for (std::size_t i = 0; i < info_.joints.size(); ++i) {
      if (!joints.emplace(info_.joints[i].name, i).second) {
        throw std::invalid_argument("Duplicate joint name");
      }
    }
    std::set<uint8_t> motor_ids;
    const std::set<std::string> position_states{"position", "velocity"};
    const std::set<std::string> motion_commands = mit_tuning_ ?
      std::set<std::string>{"position", "mit_kp", "mit_kd"} : std::set<std::string>{"position"};
    for (std::size_t i = 0; i < info_.joints.size(); ++i) {
      const auto & joint = info_.joints[i];
      const auto & p = joint.parameters;
      const bool gravity_axis = gravity_mode != "off" && joint.name.size() == 6 &&
        joint.name.compare(0, 5, "joint") == 0 && joint.name.back() >= '1' && joint.name.back() <= '6';
      auto expected_states = position_states;
      if (mit_tuning_ && !p.count("mimic")) {expected_states.insert({"mit_kp", "mit_kd"});}
      if (gravity_axis) {expected_states.insert({"gravity_torque", "gravity_feedforward"});}
      if (!has_interfaces(joint.state_interfaces, expected_states)) {
        throw std::invalid_argument("Unexpected state interfaces for " + joint.name);
      }
      if (p.count("mimic")) {
        if (!joint.command_interfaces.empty() || !joints.count(p.at("mimic")) ||
          joints.at(p.at("mimic")) == i || p.count("motor_id"))
        {
          throw std::invalid_argument("Mimic must have a valid parent and no command interface/motor ID");
        }
        mimics_.push_back({i, joints.at(p.at("mimic")), number(p, "multiplier"), number(p, "offset")});
        continue;
      }
      if (!has_interfaces(joint.command_interfaces,
        (!read_only_ && !freedrive_) ? motion_commands : std::set<std::string>{}))
      {
        throw std::invalid_argument("Command interfaces must match read_only/freedrive mode");
      }
      Motor motor;
      motor.joint = i;
      motor.gravity_axis = gravity_axis;
      motor.id = id(p, "motor_id");
      if (motor.id == host_ || !motor_ids.insert(motor.id).second) {
        throw std::invalid_argument("Duplicate motor ID or motor ID equals host ID");
      }
      motor.direction = number(p, "direction");
      motor.motor_zero = number(p, "motor_zero_rad");
      motor.joint_zero = number(p, "joint_zero");
      motor.scale = number(p, "motor_radians_per_joint_unit");
      motor.lower = number(p, "position_min");
      motor.upper = number(p, "position_max");
      motor.velocity = number(p, "max_velocity");
      motor.tracking_error = number(p, "max_tracking_error");
      motor.current = number(p, "current_limit_a");
      if ((motor.direction != 1 && motor.direction != -1) || motor.scale <= 0 ||
        motor.lower >= motor.upper || motor.velocity <= 0 || motor.tracking_error <= 0 ||
        motor.current < 0 || (!read_only_ && motor.current <= 0) ||
        !std::isfinite(motor.velocity * motor.scale) || motor.velocity * motor.scale > 20)
      {
        throw std::invalid_argument("Invalid calibration/limits for " + joint.name);
      }
      if (mit_ && !read_only_) {
        motor.mit_limits = protocol::mit_limits(required(p, "model"));
        motor.mit_kp = number(p, "mit_kp");
        motor.mit_kd = number(p, "mit_kd");
        motor.requested_kp = motor.mit_kp;
        motor.requested_kd = motor.mit_kd;
        motor.mit_torque_limit = number(p, "mit_torque_limit_nm");
        if (p.count("mit_hold_torque_limit_nm")) {
          motor.mit_hold_torque_limit = number(p, "mit_hold_torque_limit_nm");
        }
        if (p.count("mit_motor_damping")) {
          motor.mit_motor_damping = number(p, "mit_motor_damping");
          if (!motor.mit_hold_torque_limit || motor.mit_motor_damping < 0 ||
            motor.mit_motor_damping > motor.mit_limits.kd)
          {
            throw std::invalid_argument("Invalid MIT gripper motor damping for " + joint.name);
          }
        }
        if (motor.mit_kp <= 0 || motor.mit_kp > motor.mit_limits.kp ||
          motor.mit_kd <= 0 || motor.mit_kd > motor.mit_limits.kd ||
          motor.mit_torque_limit <= 0 || motor.mit_torque_limit > motor.mit_limits.torque ||
          (motor.mit_hold_torque_limit &&
          (*motor.mit_hold_torque_limit <= 0 || *motor.mit_hold_torque_limit > motor.mit_torque_limit)) ||
          std::abs(motor.to_motor(motor.lower)) > motor.mit_limits.position ||
          std::abs(motor.to_motor(motor.upper)) > motor.mit_limits.position)
        {
          throw std::invalid_argument("Invalid MIT gains, torque or motor angle range for " + joint.name);
        }
      }
      motors_.push_back(motor);
    }
    if (freedrive_) {
      if (std::none_of(motors_.begin(), motors_.end(),
        [](const Motor & motor) {return motor.gravity_axis;}))
      {
        throw std::invalid_argument("Freedrive requires at least one gravity_axis joint");
      }
      for (const auto & motor : motors_) {
        if (!motor.gravity_axis) {continue;}
        const double damping = freedrive_damping_scale_ * motor.mit_kd;
        if (!std::isfinite(damping) || damping <= 0 || damping > motor.mit_limits.kd) {
          throw std::invalid_argument("Invalid freedrive damping for " + info_.joints[motor.joint].name);
        }
        const auto wire_kd = static_cast<uint16_t>((float(damping) / motor.mit_limits.kd) * 65535.0f);
        if (wire_kd == 0) {
          throw std::invalid_argument(
            "Freedrive quantized damping kd is zero for " + info_.joints[motor.joint].name);
        }
      }
    }
    for (const auto & mimic : mimics_) {
      if (std::none_of(motors_.begin(), motors_.end(),
        [&](const Motor & motor) {return motor.joint == mimic.parent;}))
      {
        throw std::invalid_argument("Mimic chains/cycles are unsupported; parent must be a motor joint");
      }
    }
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    positions_.assign(info_.joints.size(), nan);
    velocities_.assign(info_.joints.size(), nan);
    commands_.assign(info_.joints.size(), nan);
    if (gravity_mode != "off") {
      std::vector<std::string> names;
      for (const auto & joint : info_.joints) {names.push_back(joint.name);}
      gravity_model_ = std::make_unique<rebot_arm_gravity_compensation::GravityModel>(
        info_.original_xml, names);
      RCLCPP_INFO(logger, "URDF gravity mode: %s", gravity_mode.c_str());
    }
    return CallbackReturn::SUCCESS;
  } catch (const std::exception & error) {
    RCLCPP_ERROR(logger, "Hardware initialization: %s", error.what());
    return CallbackReturn::ERROR;
  }
}

std::vector<hardware_interface::StateInterface> RSSystem::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> result;
  for (std::size_t i = 0; i < info_.joints.size(); ++i) {
    result.emplace_back(info_.joints[i].name, "position", &positions_[i]);
    result.emplace_back(info_.joints[i].name, "velocity", &velocities_[i]);
  }
  if (mit_tuning_) {
    for (auto & motor : motors_) {
      const auto & name = info_.joints[motor.joint].name;
      result.emplace_back(name, "mit_kp", &motor.mit_kp);
      result.emplace_back(name, "mit_kd", &motor.mit_kd);
    }
  }
  for (auto & motor : motors_) {
    if (motor.gravity_axis) {
      const auto & name = info_.joints[motor.joint].name;
      result.emplace_back(name, "gravity_torque", &motor.gravity_torque);
      result.emplace_back(name, "gravity_feedforward", &motor.gravity_feedforward);
    }
  }
  return result;
}

std::vector<hardware_interface::CommandInterface> RSSystem::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> result;
  if (!read_only_ && !freedrive_) {
    for (auto & motor : motors_) {
      const auto & name = info_.joints[motor.joint].name;
      result.emplace_back(name, "position", &commands_[motor.joint]);
      if (mit_tuning_) {
        result.emplace_back(name, "mit_kp", &motor.requested_kp);
        result.emplace_back(name, "mit_kd", &motor.requested_kd);
      }
    }
  }
  return result;
}

void RSSystem::receive()
{
  can_frame frame{};
  // Bounded drain: traffic addressed to other hosts is filtered in the socket.
  for (std::size_t count = 0; count < 256 && bus_->receive(frame); ++count) {
    const auto reply = protocol::decode(frame, host_);
    if (!reply) {continue;}
    const auto found = std::find_if(motors_.begin(), motors_.end(),
      [&](const Motor & motor) {return motor.id == reply->motor_id;});
    if (found == motors_.end()) {continue;}
    auto & motor = *found;
    if (reply->type == 17) {
      if (reply->flags) {
        throw std::runtime_error("Motor " + std::to_string(motor.id) + " rejected parameter read");
      }
      if (pending_ && pending_->motor == motor.id && pending_->index == reply->index) {
        pending_->reply = reply;
      }
      if (reply->index == protocol::kPosition || reply->index == protocol::kVelocity) {
        const double value = reply->as_float();
        if (!std::isfinite(value)) {throw std::runtime_error("Non-finite motor feedback");}
        if (reply->index == protocol::kPosition) {
          motor.motor_position = value;
          const double raw_position = motor.to_joint(value);
          if (!std::isfinite(raw_position)) {throw std::runtime_error("Joint conversion overflow");}
          const double bounded = std::clamp(raw_position, motor.lower, motor.upper);
          const double excess_rad = std::abs(raw_position - bounded) * motor.scale;
          // Encoder angles arrive as float32. Allow one rounding unit at the
          // threshold so a wire value of 0.05f is not rejected as > 0.05 rad.
          const double rounding_rad = std::numeric_limits<float>::epsilon() *
            std::max({1.0, std::abs(value), std::abs(motor.motor_zero)});
          if (!std::isfinite(excess_rad) ||
            excess_rad > position_limit_tolerance_rad_ + rounding_rad)
          {
            throw std::runtime_error("Motor " + std::to_string(motor.id) +
              " joint=" + info_.joints[motor.joint].name +
              " position exceeds limit tolerance: raw_joint=" + std::to_string(raw_position) +
              ", lower=" + std::to_string(motor.lower) + ", upper=" + std::to_string(motor.upper) +
              ", excess_motor_rad=" + std::to_string(excess_rad) +
              ", tolerance_rad=" + std::to_string(position_limit_tolerance_rad_));
          }
          // Keep motor_position raw for diagnostics and tracking-error checks;
          // publish a bounded state so MoveIt and initial targets stay valid.
          positions_[motor.joint] = bounded;
          if (raw_position != bounded && !motor.position_clamped &&
            (motor.clamp_warning_at == Clock::time_point{} ||
            std::chrono::duration<double>(now() - motor.clamp_warning_at).count() >= 5.0))
          {
            RCLCPP_WARN(logger,
              "Motor %u: raw joint %.9f clamped to %.9f (within %.6f motor rad limit tolerance)",
              motor.id, raw_position, bounded, position_limit_tolerance_rad_);
            motor.clamp_warning_at = now();
          }
          motor.position_clamped = raw_position != bounded;
          motor.position_at = now();
        } else {
          velocities_[motor.joint] = motor.direction * value / motor.scale;
          if (!std::isfinite(velocities_[motor.joint])) {throw std::runtime_error("Joint velocity conversion overflow");}
          motor.velocity_at = now();
        }
      }
    } else if (reply->type == 2 || reply->type == 24) {
      if (reply->flags & 0x3F) {
        throw std::runtime_error("Motor " + std::to_string(motor.id) + " reports fault flags " +
          std::to_string(reply->flags & 0x3F));
      }
      motor.mode = reply->flags >> 6;
      motor.status_at = now();
      if (active_ && motor.owned && motor.mode != 2) {
        throw std::runtime_error("Motor left Run mode; refusing automatic re-enable");
      }
    } else if (reply->type == 21 && (reply->fault || reply->warning)) {
      throw std::runtime_error("Motor " + std::to_string(motor.id) + " fault=" +
        std::to_string(reply->fault) + " warning=" + std::to_string(reply->warning));
    }
  }
  update_mimics();
}

void RSSystem::update_mimics()
{
  for (const auto & mimic : mimics_) {
    positions_[mimic.joint] = mimic.factor * positions_[mimic.parent] + mimic.offset;
    velocities_[mimic.joint] = mimic.factor * velocities_[mimic.parent];
  }
}

void RSSystem::update_gravity()
{
  if (!gravity_model_) {return;}
  const auto & torque = gravity_model_->compute(positions_);
  for (auto & motor : motors_) {
    if (motor.gravity_axis) {motor.gravity_torque = torque[motor.joint];}
  }
}

void RSSystem::query_states()
{
  for (const auto & motor : motors_) {
    bus_->send(protocol::read_parameter(host_, motor.id, protocol::kPosition));
    bus_->send(protocol::read_parameter(host_, motor.id, protocol::kVelocity));
  }
  last_poll_ = now();
}

bool RSSystem::fresh() const
{
  return std::all_of(motors_.begin(), motors_.end(), [&](const Motor & motor) {
      return motor.position_at != Clock::time_point{} && motor.velocity_at != Clock::time_point{} &&
             std::chrono::duration<double>(now() - motor.position_at).count() < feedback_timeout_ &&
             std::chrono::duration<double>(now() - motor.velocity_at).count() < feedback_timeout_;
    });
}

void RSSystem::wait_for_states()
{
  const auto deadline = now() + std::chrono::duration<double>(startup_timeout_);
  receive();
  for (auto & motor : motors_) {
    motor.position_at = {};
    motor.velocity_at = {};
  }
  query_states();
  while (now() < deadline) {
    receive();
    if (fresh()) {
      update_gravity();
      return;
    }
    if (std::chrono::duration<double>(now() - last_poll_).count() >= poll_period_) {query_states();}
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  throw std::runtime_error("Timed out reading position/velocity from all configured motors");
}

void RSSystem::verify(
  const Motor & motor, const can_frame & command, uint16_t index, uint32_t expected)
{
  receive();
  pending_ = Pending{motor.id, index, std::nullopt};
  bus_->send(command);
  bus_->send(protocol::read_parameter(host_, motor.id, index));
  const auto deadline = now() + std::chrono::duration<double>(startup_timeout_);
  while (now() < deadline) {
    receive();
    if (pending_->reply) {
      const auto value = pending_->reply->as_u32();
      pending_.reset();
      if (value != expected) {
        throw std::runtime_error("Motor parameter readback mismatch for index " + std::to_string(index));
      }
      return;
    }
    if (std::chrono::duration<double>(now() - last_poll_).count() >= poll_period_) {query_states();}
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  pending_.reset();
  throw std::runtime_error("Motor parameter readback timed out for index " + std::to_string(index));
}

double RSSystem::compute_gravity_feedforward(Motor & motor)
{
  if (!active_ || !gravity_enabled_ || !motor.gravity_axis) {return 0.;}
  const double elapsed = std::chrono::duration<double>(now() - activated_at_).count();
  const double ramp = std::clamp(elapsed / gravity_ramp_s_, 0., 1.);
  // Convert joint-coordinate torque to motor-coordinate torque using virtual work.
  const double requested = ramp * gravity_scale_ * motor.gravity_torque * motor.direction / motor.scale;
  if (!std::isfinite(requested)) {
    throw std::runtime_error("Non-finite gravity feedforward for motor " + std::to_string(motor.id));
  }
  const double gravity_budget = 0.8 * motor.mit_torque_limit;
  const double feedforward = std::clamp(requested, -gravity_budget, gravity_budget);
  if (std::abs(requested) > gravity_budget &&
    (motor.torque_clamp_warning_at == Clock::time_point{} ||
    std::chrono::duration<double>(now() - motor.torque_clamp_warning_at).count() >= 5.0))
  {
    RCLCPP_WARN(logger,
      "Motor %u: gravity feedforward %.3f N m clamped to %.3f N m budget",
      motor.id, requested, gravity_budget);
    motor.torque_clamp_warning_at = now();
  }
  return feedforward;
}

void RSSystem::send_target(Motor & motor, double target)
{
  const double angle = motor.to_motor(target);
  if (!std::isfinite(angle)) {
    throw std::runtime_error("Non-finite motor target angle for motor " + std::to_string(motor.id));
  }
  if (freedrive_) {
    if (!motor.gravity_axis) {return;}
    const double feedforward = compute_gravity_feedforward(motor);
    const double raw_damping = freedrive_damping_scale_ * motor.mit_kd;
    if (!std::isfinite(raw_damping)) {
      throw std::runtime_error("Non-finite freedrive damping for motor " + std::to_string(motor.id));
    }
    const double damping = std::clamp(raw_damping, 0., double(motor.mit_limits.kd));
    const double cmd_angle = std::clamp(
      angle, -double(protocol::MitLimits::position), double(protocol::MitLimits::position));
    bus_->send(protocol::mit_command(
      motor.id, motor.mit_limits, float(cmd_angle), 0.f, 0.f, float(damping), float(feedforward)));
    motor.gravity_feedforward = feedforward;
    return;
  }
  if (!mit_) {
    bus_->send(protocol::write_float(host_, motor.id, protocol::kPositionTarget, float(angle)));
    return;
  }
  const double error = angle - motor.motor_position;
  if (motor.mit_hold_torque_limit) {
    // Cap host PD torque before sending it alongside optional local damping.
    const double speed = velocities_[motor.joint] * motor.direction * motor.scale;
    const double limit = std::abs(speed) > 0.25 ?
      motor.mit_torque_limit : *motor.mit_hold_torque_limit;
    const double torque = std::clamp(motor.mit_kp * error - motor.mit_kd * speed, -limit, limit);
    bus_->send(protocol::mit_command(
      motor.id, motor.mit_limits, 0, 0, 0, float(motor.mit_motor_damping), float(torque)));
    return;
  }
  const double feedforward = compute_gravity_feedforward(motor);
  // Budget gravity feedforward and the estimated spring term together in the
  // direction of the position error. The firmware computes damping separately.
  const double spring_budget = motor.mit_torque_limit - (error >= 0. ? feedforward : -feedforward);
  double kp = motor.mit_kp;
  if (std::abs(error) * kp > spring_budget) {
    kp = spring_budget / std::abs(error);
  }
  bus_->send(protocol::mit_command(
      motor.id, motor.mit_limits, float(angle), 0, float(kp), float(motor.mit_kd), float(feedforward)));
  motor.gravity_feedforward = feedforward;
}

RSSystem::CallbackReturn RSSystem::on_configure(const rclcpp_lifecycle::State &)
{
  try {
    close();
    faulted_ = false;
    for (auto & motor : motors_) {
      motor.position_at = {};
      motor.velocity_at = {};
      motor.status_at = {};
      motor.owned = false;
      motor.position_clamped = false;
      motor.clamp_warning_at = {};
      motor.gravity_feedforward = 0.;
      motor.torque_clamp_warning_at = {};
    }
    bus_ = make_transport();
    bus_->open(interface_, host_);
    wait_for_states();
    RCLCPP_INFO(logger, "Received real encoder feedback from %zu motors on %s (%s)",
      motors_.size(), interface_.c_str(), read_only_ ? "read-only" : "motion not yet activated");
    return CallbackReturn::SUCCESS;
  } catch (const std::exception & error) {
    fail(error.what());
    close();
    return CallbackReturn::ERROR;
  }
}

RSSystem::CallbackReturn RSSystem::on_activate(const rclcpp_lifecycle::State &)
{
  try {
    if (!bus_ || faulted_) {throw std::runtime_error("Hardware is not configured");}
    wait_for_states();
    if (!read_only_) {
      const uint8_t mode = mit_ ? protocol::kMitMode : protocol::kCspMode;
      for (auto & motor : motors_) {
        if (freedrive_ && !motor.gravity_axis) {continue;}
        const double position = positions_[motor.joint];
        if (position < motor.lower || position > motor.upper) {
          throw std::runtime_error("Measured joint position outside configured limits; check zero/direction");
        }
        bus_->send(protocol::stop(host_, motor.id));
        verify(motor, protocol::write_u8(host_, motor.id, protocol::kRunMode, mode),
          protocol::kRunMode, mode);
        for (const auto & parameter : std::vector<std::pair<uint16_t, float>>{
          {protocol::kSpeedLimit, float(motor.velocity * motor.scale)},
          {protocol::kCurrentLimit, float(motor.current)}})
        {
          const auto frame = protocol::write_float(host_, motor.id, parameter.first, parameter.second);
          const uint32_t bits = uint32_t(frame.data[4]) | (uint32_t(frame.data[5]) << 8) |
            (uint32_t(frame.data[6]) << 16) | (uint32_t(frame.data[7]) << 24);
          verify(motor, frame, parameter.first, bits);
        }
        verify(motor, protocol::write_u32(host_, motor.id, protocol::kCanTimeout, watchdog_ticks_),
          protocol::kCanTimeout, watchdog_ticks_);
      }
      // Refresh after parameter handshakes; never use simulation initial_positions.
      wait_for_states();
      for (auto & motor : motors_) {
        if (positions_[motor.joint] < motor.lower || positions_[motor.joint] > motor.upper) {
          throw std::runtime_error("Joint moved outside its limits during activation");
        }
        motor.last_sent = positions_[motor.joint];
        commands_[motor.joint] = motor.last_sent;
        if (!mit_) {send_target(motor, motor.last_sent);}
      }
      for (auto & motor : motors_) {
        if (freedrive_ && !motor.gravity_axis) {continue;}
        const auto sent_at = now();
        motor.owned = true;  // Also stop this motor if its enable acknowledgment is lost.
        bus_->send(protocol::enable(host_, motor.id));
        send_target(motor, motor.last_sent);
        while (motor.status_at < sent_at || motor.mode != 2) {
          receive();
          if (std::chrono::duration<double>(now() - sent_at).count() >= startup_timeout_) {
            throw std::runtime_error("Motor enable did not acknowledge Run mode");
          }
          if (std::chrono::duration<double>(now() - last_poll_).count() >= poll_period_) {
            if (!fresh()) {throw std::runtime_error("Motor feedback became stale during activation");}
            query_states();
            for (auto & held : motors_) {
              if (held.owned) {
                send_target(held, held.last_sent);
              }
            }
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      }
      if (freedrive_) {
        const auto arm_count = std::count_if(motors_.begin(), motors_.end(),
          [](const Motor & motor) {return motor.gravity_axis;});
        RCLCPP_INFO(logger,
          "Activated %ld RobStride motors in MIT FREEDRIVE mode "
          "(gravity_scale=%.3f, gravity_ramp_s=%.3f, freedrive_damping_scale=%.3f; "
          "gripper torque disabled/read-only (must stay powered on CAN)). "
          "Arm joints enable sequentially at kp=0, t_ff=0: physically support the arm "
          "until ramp completes and before exit.",
          long(arm_count), gravity_scale_, gravity_ramp_s_, freedrive_damping_scale_);
      } else {
        RCLCPP_INFO(logger, "Activated %zu RobStride motors in %s mode", motors_.size(), mit_ ? "MIT" : "CSP");
      }
    }
    activated_at_ = now();
    first_write_ = true;
    active_ = true;
    return CallbackReturn::SUCCESS;
  } catch (const std::exception & error) {
    fail(error.what());
    return CallbackReturn::ERROR;
  }
}

hardware_interface::return_type RSSystem::read(const rclcpp::Time &, const rclcpp::Duration &)
{
  if (!bus_ || faulted_) {return hardware_interface::return_type::ERROR;}
  try {
    receive();
    // Allow a 20% jitter margin so a poll_rate_hz matching update_rate (e.g. 100 Hz)
    // does not skip cycles on normal timer jitter; 50 Hz at 100 Hz still polls every 2nd tick.
    if (std::chrono::duration<double>(now() - last_poll_).count() >= 0.8 * poll_period_) {
      query_states();
      receive();
    }
    if (!fresh()) {throw std::runtime_error("Motor position/velocity feedback is stale");}
    update_gravity();
    if (active_ && !read_only_) {
      for (const auto & motor : motors_) {
        const double raw = motor.to_joint(motor.motor_position);
        const bool outside = positions_[motor.joint] < motor.lower || positions_[motor.joint] > motor.upper;
        if (outside || (!freedrive_ && std::abs(raw - motor.last_sent) > motor.tracking_error))
        {
          std::ostringstream detail;
          detail << std::fixed << std::setprecision(9)
                 << (outside ? "Joint position limit exceeded" : "Joint tracking error exceeded")
                 << ": motor=" << unsigned(motor.id) << " joint=" << info_.joints[motor.joint].name
                 << " raw_joint=" << raw << " reported_joint=" << positions_[motor.joint]
                 << " last_sent=" << motor.last_sent << " requested=" << commands_[motor.joint]
                 << " error=" << (raw - motor.last_sent) << " max_tracking_error=" << motor.tracking_error
                 << " lower=" << motor.lower << " upper=" << motor.upper
                 << " motor_radians_per_joint_unit=" << motor.scale;
          throw std::runtime_error(detail.str());
        }
        if (freedrive_ && motor.gravity_axis && std::abs(velocities_[motor.joint]) > motor.velocity) {
          std::ostringstream detail;
          detail << std::fixed << std::setprecision(6)
                 << "Freedrive runaway velocity exceeded: motor=" << unsigned(motor.id)
                 << " joint=" << info_.joints[motor.joint].name
                 << " velocity=" << velocities_[motor.joint]
                 << " max_velocity=" << motor.velocity;
          throw std::runtime_error(detail.str());
        }
      }
    }
    return hardware_interface::return_type::OK;
  } catch (const std::exception & error) {
    fail(error.what());
    return hardware_interface::return_type::ERROR;
  }
}

hardware_interface::return_type RSSystem::write(
  const rclcpp::Time &, const rclcpp::Duration & period)
{
  if (!active_ || faulted_) {return hardware_interface::return_type::ERROR;}
  if (read_only_) {return hardware_interface::return_type::OK;}
  try {
    double dt = period.seconds();
    const double since_activation = std::chrono::duration<double>(now() - activated_at_).count();
    if (first_write_) {
      first_write_ = false;
      if (!(since_activation >= 0 && since_activation <= max_control_period_)) {
        throw std::runtime_error("First control write arrived too late after activation");
      }
    }
    // Depending on callback ordering, activation time can appear in either
    // of the first manager periods. Only while still inside the first regular
    // control deadline after activation, ignore that pre-activation time and
    // resend the held targets without advancing them (dt=0).
    const bool startup_period = std::isfinite(dt) && dt > max_control_period_ &&
      since_activation >= 0 && since_activation <= max_control_period_;
    if (startup_period) {dt = 0;}
    if ((!startup_period && !(dt > 0 && dt <= max_control_period_)) || !fresh()) {
      throw std::runtime_error("Control-loop period exceeded or motor feedback is stale: period_s=" +
        std::to_string(period.seconds()) + ", since_activation_s=" + std::to_string(since_activation));
    }
    if (freedrive_) {
      for (auto & motor : motors_) {
        if (!motor.gravity_axis) {continue;}
        motor.last_sent = positions_[motor.joint];
        send_target(motor, motor.last_sent);
      }
      return hardware_interface::return_type::OK;
    }
    // Validate the entire command set before sending anything to any motor.
    for (const auto & motor : motors_) {
      const double command = commands_[motor.joint];
      if (!std::isfinite(command) || command < motor.lower || command > motor.upper) {
        std::ostringstream detail;
        detail << std::fixed << std::setprecision(9)
               << "Invalid/non-finite/out-of-range joint command: motor=" << unsigned(motor.id)
               << " joint=" << info_.joints[motor.joint].name << " requested=" << command
               << " lower=" << motor.lower << " upper=" << motor.upper;
        throw std::runtime_error(detail.str());
      }
    }
    for (auto & motor : motors_) {
      if (mit_tuning_) {
        // An invalid tuning request leaves the current gains in place. In
        // particular it must not drop torque on the other joints.
        const auto ramp_gain = [dt](double current, double requested, double max, double rate) {
            if (!std::isfinite(requested) || requested <= 0 || requested > max) {return current;}
            const double step = rate * dt;
            return std::clamp(requested, current - step, current + step);
          };
        motor.mit_kp = ramp_gain(motor.mit_kp, motor.requested_kp, motor.mit_limits.kp, 10.0);
        motor.mit_kd = ramp_gain(motor.mit_kd, motor.requested_kd, motor.mit_limits.kd, 2.0);
      }
      const double step = motor.velocity * dt;
      double requested = commands_[motor.joint];
      if (motor.mit_hold_torque_limit) {
        // A held object can block closure indefinitely. Keep the reference
        // near the encoder while the full requested position remains pending.
        const double measured = motor.to_joint(motor.motor_position);
        const double window = 0.75 * motor.tracking_error;
        requested = std::clamp(requested, measured - window, measured + window);
        requested = std::clamp(requested, motor.lower, motor.upper);
      }
      const double target = std::clamp(requested, motor.last_sent - step, motor.last_sent + step);
      send_target(motor, target);
      motor.last_sent = target;
    }
    return hardware_interface::return_type::OK;
  } catch (const std::exception & error) {
    fail(error.what());
    return hardware_interface::return_type::ERROR;
  }
}

void RSSystem::stop_owned() noexcept
{
  active_ = false;
  if (!bus_) {return;}
  for (auto & motor : motors_) {
    if (!motor.owned) {continue;}
    try {bus_->send(protocol::stop(host_, motor.id));} catch (...) {
      RCLCPP_ERROR(logger, "Could not send stop to motor %u; firmware watchdog remains configured", motor.id);
    }
    motor.owned = false;
    motor.gravity_feedforward = 0.;
  }
}

void RSSystem::fail(const std::string & reason) noexcept
{
  faulted_ = true;
  RCLCPP_ERROR(logger, "Hardware fault latched: %s", reason.c_str());
  stop_owned();
}

void RSSystem::close() noexcept
{
  stop_owned();
  pending_.reset();
  if (bus_) {bus_->close();}
  bus_.reset();
}

RSSystem::CallbackReturn RSSystem::on_deactivate(const rclcpp_lifecycle::State &)
{
  stop_owned();
  return CallbackReturn::SUCCESS;
}
RSSystem::CallbackReturn RSSystem::on_cleanup(const rclcpp_lifecycle::State &)
{
  close();
  return CallbackReturn::SUCCESS;
}
RSSystem::CallbackReturn RSSystem::on_shutdown(const rclcpp_lifecycle::State &)
{
  close();
  return CallbackReturn::SUCCESS;
}
RSSystem::CallbackReturn RSSystem::on_error(const rclcpp_lifecycle::State &)
{
  close();
  return CallbackReturn::SUCCESS;
}
}  // namespace rebot_arm_rs_hardware

PLUGINLIB_EXPORT_CLASS(rebot_arm_rs_hardware::RSSystem, hardware_interface::SystemInterface)
