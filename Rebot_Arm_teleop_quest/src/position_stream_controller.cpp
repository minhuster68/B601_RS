// Position command stream with controller-local freshness and rate limits.
#include <controller_interface/controller_interface.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <realtime_tools/realtime_buffer.hpp>
#include "rebot_arm_teleop_quest/msg/teleop_command.hpp"
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>

namespace rebot_arm_teleop_quest {
class PositionStreamController : public controller_interface::ControllerInterface {
  using Clock = std::chrono::steady_clock;
  struct Packet { std::array<double, 7> q{}; Clock::time_point received{}; bool valid{false}; bool hold_arm{true}, hold_gripper{true}; };
  std::vector<std::string> joints_;
  std::vector<double> lower_, upper_, velocity_, acceleration_;
  std::array<double, 7> held_{}, speed_{};
  std::array<size_t, 7> commands_{}, states_{};
  realtime_tools::RealtimeBuffer<Packet> buffer_;
  rclcpp::Subscription<rebot_arm_teleop_quest::msg::TeleopCommand>::SharedPtr sub_;
  Clock::time_point activated_{};
  double timeout_{.1};
  bool holding_{true}, hold_arm_{true}, hold_gripper_{true};
public:
  controller_interface::CallbackReturn on_init() override {
    auto_declare<std::vector<std::string>>("joints", {});
    for (auto name : {"lower", "upper", "max_velocity", "max_acceleration"})
      auto_declare<std::vector<double>>(name, {});
    auto_declare<double>("command_timeout_s", .1);
    return controller_interface::CallbackReturn::SUCCESS;
  }
  controller_interface::InterfaceConfiguration command_interface_configuration() const override {
    controller_interface::InterfaceConfiguration result;
    result.type = controller_interface::interface_configuration_type::INDIVIDUAL;
    for (const auto & name : joints_) result.names.push_back(name + "/position");
    return result;
  }
  controller_interface::InterfaceConfiguration state_interface_configuration() const override {
    return command_interface_configuration();
  }
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State &) override {
    auto node = get_node();
    joints_ = node->get_parameter("joints").as_string_array();
    lower_ = node->get_parameter("lower").as_double_array();
    upper_ = node->get_parameter("upper").as_double_array();
    velocity_ = node->get_parameter("max_velocity").as_double_array();
    acceleration_ = node->get_parameter("max_acceleration").as_double_array();
    timeout_ = node->get_parameter("command_timeout_s").as_double();
    if (joints_.size() != 7 || lower_.size() != 7 || upper_.size() != 7 ||
        velocity_.size() != 7 || acceleration_.size() != 7 || !std::isfinite(timeout_) || timeout_ <= 0)
      return controller_interface::CallbackReturn::ERROR;
    for (size_t i = 0; i < 7; ++i)
      if (!std::isfinite(lower_[i]) || !std::isfinite(upper_[i]) || lower_[i] >= upper_[i] ||
          !std::isfinite(velocity_[i]) || !std::isfinite(acceleration_[i]) ||
          velocity_[i] <= 0 || acceleration_[i] <= 0 ||
          std::count(joints_.begin(), joints_.end(), joints_[i]) != 1)
        return controller_interface::CallbackReturn::ERROR;
    sub_ = node->create_subscription<rebot_arm_teleop_quest::msg::TeleopCommand>("~/commands", rclcpp::QoS(1),
      [this](rebot_arm_teleop_quest::msg::TeleopCommand::ConstSharedPtr msg) {
        Packet packet;
        packet.received = Clock::now();
        const double age = (get_node()->now() - rclcpp::Time(msg->header.stamp)).seconds();
        packet.valid = msg->joint_names == joints_ &&
                       age >= -.02 && age <= timeout_;
        if (packet.valid) for (size_t i = 0; i < 7; ++i) {
          const double q = msg->positions[i];
          if (!std::isfinite(q) || q < lower_[i] || q > upper_[i]) {packet.valid = false; break;}
          packet.q[i] = q;
        }
        packet.hold_arm = msg->hold_arm; packet.hold_gripper = msg->hold_gripper;
        buffer_.writeFromNonRT(packet);
      });
    return controller_interface::CallbackReturn::SUCCESS;
  }
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override {
    for (size_t i = 0; i < 7; ++i) {
      bool command = false, state = false;
      for (size_t j = 0; j < command_interfaces_.size(); ++j)
        if (command_interfaces_[j].get_name() == joints_[i] + "/position") {commands_[i] = j; command = true;}
      for (size_t j = 0; j < state_interfaces_.size(); ++j)
        if (state_interfaces_[j].get_name() == joints_[i] + "/position") {states_[i] = j; state = true;}
      if (!command || !state) return controller_interface::CallbackReturn::ERROR;
      held_[i] = state_interfaces_[states_[i]].get_value();
      if (!std::isfinite(held_[i]) || held_[i] < lower_[i] || held_[i] > upper_[i])
        return controller_interface::CallbackReturn::ERROR;
      speed_[i] = 0;
      command_interfaces_[commands_[i]].set_value(held_[i]);
    }
    activated_ = Clock::now(); holding_ = hold_arm_ = hold_gripper_ = true;
    return controller_interface::CallbackReturn::SUCCESS;
  }
  controller_interface::return_type update(const rclcpp::Time &, const rclcpp::Duration & period) override {
    const auto packet = *buffer_.readFromRT();
    const double dt = period.seconds();
    const bool fresh = packet.valid && packet.received > activated_ &&
      std::chrono::duration<double>(Clock::now() - packet.received).count() <= timeout_ &&
      std::isfinite(dt) && dt > 0 && dt <= .05;
    if (!fresh) {
      if (!holding_) for (size_t i = 0; i < 7; ++i) {
        const double measured = state_interfaces_[states_[i]].get_value();
        if (!std::isfinite(measured)) return controller_interface::return_type::ERROR;
        held_[i] = std::clamp(measured, lower_[i], upper_[i]); speed_[i] = 0;
      }
      holding_ = hold_arm_ = hold_gripper_ = true;
    } else {
      holding_ = false;
      for (size_t i = 0; i < 7; ++i) {
        const bool hold = i < 6 ? packet.hold_arm : packet.hold_gripper;
        const bool was_hold = i < 6 ? hold_arm_ : hold_gripper_;
        if (hold) {
          if (!was_hold) {
            const double measured = state_interfaces_[states_[i]].get_value();
            if (!std::isfinite(measured)) return controller_interface::return_type::ERROR;
            held_[i] = std::clamp(measured, lower_[i], upper_[i]);
          }
          speed_[i] = 0;
          continue;
        }
        const double delta = packet.q[i] - held_[i];
        const double bound = std::min(velocity_[i], std::sqrt(2 * acceleration_[i] * std::abs(delta)));
        const double wanted = std::clamp(delta / dt, -bound, bound);
        speed_[i] = std::clamp(wanted, speed_[i] - acceleration_[i] * dt, speed_[i] + acceleration_[i] * dt);
        const double next = held_[i] + speed_[i] * dt;
        if ((packet.q[i] - held_[i]) * (packet.q[i] - next) <= 0) {held_[i] = packet.q[i]; speed_[i] = 0;}
        else held_[i] = std::clamp(next, lower_[i], upper_[i]);
      }
    }
    if (fresh) {hold_arm_ = packet.hold_arm; hold_gripper_ = packet.hold_gripper;}
    for (size_t i = 0; i < 7; ++i) command_interfaces_[commands_[i]].set_value(held_[i]);
    return controller_interface::return_type::OK;
  }
};
}
PLUGINLIB_EXPORT_CLASS(rebot_arm_teleop_quest::PositionStreamController, controller_interface::ControllerInterface)
