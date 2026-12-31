#include "rebot_arm_rs_hardware/robstride_protocol.hpp"
#include "rebot_arm_rs_hardware/rs_system.hpp"

#include <gtest/gtest.h>
#include <pluginlib/class_loader.hpp>
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <system_error>

namespace hw = rebot_arm_rs_hardware;
namespace p = rebot_arm_rs_hardware::protocol;
using Return = hardware_interface::return_type;
using Callback = hw::RSSystem::CallbackReturn;

namespace
{
uint32_t bits(float value)
{
  uint32_t result;
  std::memcpy(&result, &value, 4);
  return result;
}

can_frame reply(uint8_t motor, uint16_t index, uint32_t value, uint8_t flags = 0)
{
  auto frame = p::write_u32(253, motor, index, value);
  frame.can_id = CAN_EFF_FLAG | (17u << 24) | (uint32_t(flags) << 16) | (uint32_t(motor) << 8) | 253;
  return frame;
}

can_frame status(uint8_t motor, uint8_t flags)
{
  can_frame frame{};
  frame.can_id = CAN_EFF_FLAG | (2u << 24) | (uint32_t(flags) << 16) | (uint32_t(motor) << 8) | 253;
  frame.can_dlc = 8;
  return frame;
}

struct FakeMotor
{
  float position{1.5}, velocity{0};
  bool running{false};
  std::map<uint16_t, uint32_t> registers;
};

struct FakeBus
{
  std::map<uint8_t, FakeMotor> motors{{1, {}}, {2, {}}};
  std::deque<can_frame> queue;
  std::vector<can_frame> sent;
  bool position_replies{true}, velocity_replies{true};
  bool open{false}, fail_send{false}, follow_target{false};
  std::optional<uint16_t> ignore_register;
  std::optional<uint8_t> ignore_enable;
};

class FakeTransport : public hw::CanTransport
{
public:
  explicit FakeTransport(std::shared_ptr<FakeBus> bus) : bus_(std::move(bus)) {}
  void open(const std::string &, uint8_t host) override
  {
    EXPECT_EQ(host, 253);
    bus_->open = true;
  }
  void close() noexcept override {bus_->open = false;}
  void send(const can_frame & frame) override
  {
    if (bus_->fail_send) {throw std::runtime_error("Injected CAN send failure");}
    bus_->sent.push_back(frame);
    const auto id = static_cast<uint8_t>(frame.can_id & 0xFF);
    const auto type = (frame.can_id >> 24) & 0x1F;
    if (!bus_->motors.count(id)) {return;}
    auto & motor = bus_->motors.at(id);
    const uint16_t index = frame.data[0] | (uint16_t(frame.data[1]) << 8);
    if (type == 17) {
      if ((index == p::kPosition && !bus_->position_replies) ||
        (index == p::kVelocity && !bus_->velocity_replies)) {return;}
      const uint32_t value = index == p::kPosition ? bits(motor.position) :
        index == p::kVelocity ? bits(motor.velocity) : motor.registers[index];
      bus_->queue.push_back(reply(id, index, value));
    } else if (type == 18) {
      const uint32_t value = frame.data[4] | (uint32_t(frame.data[5]) << 8) |
        (uint32_t(frame.data[6]) << 16) | (uint32_t(frame.data[7]) << 24);
      if (!bus_->ignore_register || *bus_->ignore_register != index) {motor.registers[index] = value;}
      if (bus_->follow_target && index == p::kPositionTarget) {
        std::memcpy(&motor.position, &value, 4);
      }
      bus_->queue.push_back(status(id, motor.running ? 0x80 : 0));
    } else if (type == 3) {
      if (bus_->ignore_enable && *bus_->ignore_enable == id) {return;}
      motor.running = true;
      bus_->queue.push_back(status(id, 0x80));
    } else if (type == 4) {
      motor.running = false;
      bus_->queue.push_back(status(id, 0));
    }
  }
  bool receive(can_frame & frame) override
  {
    if (bus_->queue.empty()) {return false;}
    frame = bus_->queue.front();
    bus_->queue.pop_front();
    return true;
  }
private:
  std::shared_ptr<FakeBus> bus_;
};

class TestSystem : public hw::RSSystem
{
public:
  std::shared_ptr<FakeBus> fake = std::make_shared<FakeBus>();
  std::chrono::milliseconds offset{};
protected:
  std::unique_ptr<hw::CanTransport> make_transport() override
  {
    return std::make_unique<FakeTransport>(fake);
  }
  Clock::time_point now() const override {return Clock::now() + offset;}
};

class CongestedSocket : public hw::SocketCan
{
public:
  std::deque<int> errors;
  std::vector<can_frame> attempts, accepted;
  std::vector<std::chrono::steady_clock::time_point> accepted_at;
  int persistent_error{0};
  bool short_send{false};
protected:
  ssize_t transmit(const can_frame & frame) override
  {
    attempts.push_back(frame);
    int error = persistent_error;
    if (!errors.empty()) {error = errors.front(); errors.pop_front();}
    if (error) {errno = error; return -1;}
    if (short_send) {return sizeof(frame) - 1;}
    accepted.push_back(frame);
    accepted_at.push_back(std::chrono::steady_clock::now());
    return sizeof(frame);
  }
};

hardware_interface::InterfaceInfo interface(const std::string & name)
{
  hardware_interface::InterfaceInfo result;
  result.name = name;
  return result;
}

hardware_interface::HardwareInfo info(bool read_only, int count = 2)
{
  hardware_interface::HardwareInfo result;
  result.name = "test_rs_system";
  result.type = "system";
  result.hardware_parameters = {
    {"can_interface", "not_a_real_can_interface"}, {"host_id", "253"},
    {"read_only", read_only ? "true" : "false"}, {"calibration_confirmed", "true"},
    {"feedback_timeout_s", "0.15"}, {"startup_timeout_s", "0.03"},
    {"poll_rate_hz", "50"}, {"max_control_period_s", "0.05"}, {"watchdog_ms", "200"}};
  for (int i = 1; i <= count; ++i) {
    hardware_interface::ComponentInfo joint;
    joint.name = "joint" + std::to_string(i);
    joint.type = "joint";
    joint.parameters = {
      {"motor_id", std::to_string(i)}, {"direction", "1"}, {"motor_zero_rad", "1.0"},
      {"joint_zero", "0"}, {"motor_radians_per_joint_unit", "1"},
      {"position_min", "-2"}, {"position_max", "2"}, {"max_velocity", "0.2"},
      {"max_tracking_error", "0.15"}, {"current_limit_a", "1.0"}};
    joint.state_interfaces = {interface("position"), interface("velocity")};
    if (!read_only) {joint.command_interfaces = {interface("position")};}
    result.joints.push_back(joint);
  }
  hardware_interface::ComponentInfo mimic;
  mimic.name = "follower";
  mimic.parameters = {{"mimic", "joint1"}, {"multiplier", "1"}, {"offset", "0"}};
  mimic.state_interfaces = {interface("position"), interface("velocity")};
  result.joints.push_back(mimic);
  return result;
}

void activate(TestSystem & system, bool read_only = false)
{
  ASSERT_EQ(system.on_init(info(read_only)), Callback::SUCCESS);
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
}

bool is_type(const can_frame & frame, unsigned type) {return ((frame.can_id >> 24) & 0x1F) == type;}

bool is_target(const can_frame & frame)
{
  return is_type(frame, 18) && (frame.data[0] | (uint16_t(frame.data[1]) << 8)) == p::kPositionTarget;
}

float target(const can_frame & frame)
{
  auto feedback = reply(1, p::kPositionTarget, 0);
  std::copy(frame.data + 4, frame.data + 8, feedback.data + 4);
  return p::decode(feedback, 253)->as_float();
}
}  // namespace

TEST(Protocol, PrivateMitMatchesMotorBridgeForRs06AndRs00)
{
  const auto rs06 = p::mit_limits("RS06");
  const auto rs00 = p::mit_limits("RS00");
  const auto shoulder = p::mit_command(1, rs06, 1.5f, 0, 50, 3, 0);
  const auto wrist = p::mit_command(4, rs00, -1.5f, 0, 50, 5, 0);
  const auto gripper = p::mit_command(7, rs00, 0, 0, 0, 0, -1);
  EXPECT_EQ(shoulder.can_id, 0x817fff01u);
  EXPECT_EQ(wrist.can_id, 0x817fff04u);
  EXPECT_EQ(gripper.can_id, 0x8176da07u);
  EXPECT_EQ(shoulder.can_dlc, 8);
  const std::array<uint8_t, 8> shoulder_bytes{0x8f, 0x46, 0x7f, 0xff, 0x02, 0x8f, 0x07, 0xae};
  const std::array<uint8_t, 8> wrist_bytes{0x70, 0xb7, 0x7f, 0xff, 0x19, 0x99, 0xff, 0xff};
  EXPECT_TRUE(std::equal(shoulder_bytes.begin(), shoulder_bytes.end(), shoulder.data));
  EXPECT_TRUE(std::equal(wrist_bytes.begin(), wrist_bytes.end(), wrist.data));
  EXPECT_THROW(p::mit_command(1, rs00, 0, 0, 50, 10, 0), std::invalid_argument);
  EXPECT_THROW(p::mit_command(1, rs06, 13, 0, 50, 3, 0), std::invalid_argument);
}

TEST(Driver, MitStartsAtFeedbackAndStopsWhenFeedbackIsStale)
{
  TestSystem system;
  auto hardware = info(false, 1);
  hardware.hardware_parameters["control_mode"] = "mit";
  auto & joint = hardware.joints[0].parameters;
  joint["model"] = "RS06";
  joint["mit_kp"] = "50";
  joint["mit_kd"] = "3";
  joint["mit_torque_limit_nm"] = "11";
  ASSERT_EQ(system.on_init(hardware), Callback::SUCCESS);
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  const auto & frames = system.fake->sent;
  EXPECT_EQ(system.fake->motors.at(1).registers.count(p::kRunMode), 1u);
  EXPECT_EQ(system.fake->motors.at(1).registers.at(p::kRunMode), p::kMitMode);
  EXPECT_TRUE(std::none_of(frames.begin(), frames.end(), is_target));
  const auto mit = std::find_if(frames.begin(), frames.end(), [](const auto & frame) {
      return is_type(frame, 1);
    });
  ASSERT_NE(mit, frames.end());
  ASSERT_NE(mit, frames.begin());
  EXPECT_TRUE(is_type(*std::prev(mit), 3));
  EXPECT_EQ(mit->data[0], 0x8f);
  EXPECT_EQ(mit->data[1], 0x46);

  auto commands = system.export_command_interfaces();
  ASSERT_EQ(commands.size(), 1u);
  commands[0].set_value(1.0);
  const auto period = rclcpp::Duration::from_seconds(0.02);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  const auto expected = p::mit_command(1, p::mit_limits("RS06"), 1.504f, 0, 50, 3, 0);
  EXPECT_TRUE(std::equal(expected.data, expected.data + 8, frames.back().data));
  system.fake->velocity_replies = false;
  system.offset += std::chrono::milliseconds(160);
  EXPECT_EQ(system.read(rclcpp::Time{}, period), Return::ERROR);
  EXPECT_TRUE(is_type(frames.back(), 4));
  EXPECT_FALSE(system.fake->motors.at(1).running);
}

TEST(Driver, MitTuningRampsGainsAndIgnoresInvalidValuesWhileHolding)
{
  TestSystem system;
  auto hardware = info(false, 1);
  hardware.hardware_parameters["control_mode"] = "mit";
  hardware.hardware_parameters["mit_tuning"] = "true";
  auto & joint = hardware.joints[0];
  joint.parameters["model"] = "RS06";
  joint.parameters["mit_kp"] = "20";
  joint.parameters["mit_kd"] = "3";
  joint.parameters["mit_torque_limit_nm"] = "11";
  for (const auto & gain : {"mit_kp", "mit_kd"}) {
    joint.command_interfaces.push_back(interface(gain));
    joint.state_interfaces.push_back(interface(gain));
  }
  ASSERT_EQ(system.on_init(hardware), Callback::SUCCESS);
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  auto commands = system.export_command_interfaces();
  auto states = system.export_state_interfaces();
  ASSERT_EQ(commands.size(), 3u);
  ASSERT_EQ(states.size(), 6u);
  ASSERT_EQ(commands[1].get_name(), "joint1/mit_kp");
  ASSERT_EQ(commands[2].get_name(), "joint1/mit_kd");
  commands[1].set_value(10.);
  commands[2].set_value(2.);
  const auto period = rclcpp::Duration::from_seconds(.02);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  EXPECT_DOUBLE_EQ(states[4].get_value(), 19.8);
  EXPECT_DOUBLE_EQ(states[5].get_value(), 2.96);
  commands[1].set_value(std::numeric_limits<double>::quiet_NaN());
  commands[2].set_value(200.);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  EXPECT_DOUBLE_EQ(states[4].get_value(), 19.8);
  EXPECT_DOUBLE_EQ(states[5].get_value(), 2.96);
  EXPECT_TRUE(system.fake->motors.at(1).running);
}

TEST(Protocol, VendorReadExampleAndKnownFloatBytes)
{
  const auto frame = p::read_parameter(0xFD, 0x7F, 0x701E);
  EXPECT_EQ(frame.can_id, CAN_EFF_FLAG | 0x1100FD7Fu);
  const std::array<uint8_t, 8> bytes{0x1E, 0x70, 0, 0, 0, 0, 0, 0};
  EXPECT_EQ(std::memcmp(frame.data, bytes.data(), 8), 0);
  const auto command = p::write_float(253, 1, p::kPositionTarget, 1.25f);
  EXPECT_EQ(command.can_id, CAN_EFF_FLAG | 0x1200FD01u);
  const std::array<uint8_t, 8> position{0x16, 0x70, 0, 0, 0, 0, 0xA0, 0x3F};
  EXPECT_EQ(std::memcmp(command.data, position.data(), 8), 0);
  const auto mode = p::write_u8(253, 1, p::kRunMode, 5);
  EXPECT_EQ(mode.data[0], 0x05);
  EXPECT_EQ(mode.data[4], 5);
  const auto watchdog = p::write_u32(253, 1, p::kCanTimeout, 4000);
  EXPECT_EQ(watchdog.data[4], 0xA0);
  EXPECT_EQ(watchdog.data[5], 0x0F);
}

TEST(Protocol, PreservesMultiturnPositionAndAllStatusFlags)
{
  const auto value = p::decode(reply(7, p::kPosition, bits(100.25f)), 253);
  ASSERT_TRUE(value);
  EXPECT_EQ(value->motor_id, 7);
  EXPECT_FLOAT_EQ(value->as_float(), 100.25f);
  const auto state = p::decode(status(7, 0xE1), 253);
  ASSERT_TRUE(state);
  EXPECT_EQ(state->flags & 0x3F, 0x21);
  EXPECT_EQ(state->flags >> 6, 3);
}

TEST(Protocol, RejectsWrongAddressAndMalformedFrames)
{
  auto frame = reply(1, p::kPosition, bits(0));
  EXPECT_FALSE(p::decode(frame, 252));
  frame.can_dlc = 7;
  EXPECT_FALSE(p::decode(frame, 253));
  frame.can_dlc = 8;
  frame.can_id &= ~CAN_EFF_FLAG;
  EXPECT_FALSE(p::decode(frame, 253));
  frame.can_id |= CAN_EFF_FLAG | CAN_RTR_FLAG;
  EXPECT_FALSE(p::decode(frame, 253));
  EXPECT_THROW(p::write_float(253, 1, p::kPositionTarget,
    std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
  EXPECT_THROW(p::read_parameter(253, 253, p::kPosition), std::invalid_argument);
}

TEST(Driver, ReadOnlyNeverEnablesDisablesOrWritesParameters)
{
  TestSystem system;
  activate(system, true);
  EXPECT_TRUE(system.export_command_interfaces().empty());
  auto states = system.export_state_interfaces();
  EXPECT_DOUBLE_EQ(states[0].get_value(), 0.5);
  EXPECT_DOUBLE_EQ(states[4].get_value(), 0.5);  // Mimic of joint1.
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::OK);
  system.on_deactivate(rclcpp_lifecycle::State{});
  system.on_cleanup(rclcpp_lifecycle::State{});
  for (const auto & frame : system.fake->sent) {EXPECT_TRUE(is_type(frame, 17));}
}

TEST(Driver, StartsAtMeasuredPositionAndVerifiesFirmwareWatchdog)
{
  TestSystem system;
  activate(system);
  auto commands = system.export_command_interfaces();
  ASSERT_EQ(commands.size(), 2u);
  EXPECT_DOUBLE_EQ(commands[0].get_value(), 0.5);
  EXPECT_EQ(system.fake->motors[1].registers[p::kCanTimeout], 4000u);
  EXPECT_EQ(system.fake->motors[1].registers[p::kRunMode], 5u);
  for (const auto & frame : system.fake->sent) {
    if (is_target(frame)) {EXPECT_FLOAT_EQ(target(frame), 1.5f);}
  }
  system.on_deactivate(rclcpp_lifecycle::State{});
  EXPECT_FALSE(system.fake->motors[1].running);
  EXPECT_FALSE(system.fake->motors[2].running);
}

TEST(Driver, MotorScaleDirectionAndPrismaticConversionAreConsistent)
{
  TestSystem system;
  auto configuration = info(false, 1);
  auto & parameters = configuration.joints[0].parameters;
  parameters["direction"] = "-1";
  parameters["motor_radians_per_joint_unit"] = "100";
  parameters["joint_zero"] = "0.01";
  parameters["max_velocity"] = "0.01";
  system.fake->motors[1].velocity = 0.2f;
  ASSERT_EQ(system.on_init(configuration), Callback::SUCCESS);
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  auto states = system.export_state_interfaces();
  EXPECT_NEAR(states[0].get_value(), 0.005, 1e-9);
  EXPECT_NEAR(states[1].get_value(), -0.002, 1e-9);
  auto commands = system.export_command_interfaces();
  commands[0].set_value(0.00505);
  system.fake->sent.clear();
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::OK);
  ASSERT_EQ(system.fake->sent.size(), 1u);
  EXPECT_NEAR(target(system.fake->sent[0]), 1.495, 1e-6);
}

TEST(Driver, LimitsPositionTargetSlew)
{
  TestSystem system;
  activate(system);
  auto commands = system.export_command_interfaces();
  commands[0].set_value(1.5);
  system.fake->sent.clear();
  ASSERT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::OK);
  EXPECT_NEAR(target(system.fake->sent[0]), 1.502f, 1e-6);
}

TEST(Driver, FeedbackAtToleranceIsBoundedAndInitialTargetsStayInsideLimits)
{
  for (const float measured : {-0.05f, 1.05f}) {
    TestSystem system;
    auto configuration = info(false, 1);
    configuration.hardware_parameters["position_limit_tolerance_rad"] = "0.05";
    auto & params = configuration.joints[0].parameters;
    params["motor_zero_rad"] = "0";
    params["position_min"] = "0";
    params["position_max"] = "1";
    system.fake->motors[1].position = measured;
    ASSERT_EQ(system.on_init(configuration), Callback::SUCCESS);
    ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    const double boundary = measured < 0 ? 0.0 : 1.0;
    EXPECT_DOUBLE_EQ(system.export_state_interfaces()[0].get_value(), boundary);
    EXPECT_DOUBLE_EQ(system.export_state_interfaces()[2].get_value(), boundary);  // Mimic.
    EXPECT_DOUBLE_EQ(system.export_command_interfaces()[0].get_value(), boundary);
    for (const auto & frame : system.fake->sent) {
      if (is_target(frame)) {EXPECT_FLOAT_EQ(target(frame), float(boundary));}
    }
    EXPECT_EQ(system.read(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::OK);
  }
}

TEST(Driver, MonitorAcceptsSmallOvertravelButRejectsBeyondToleranceWithoutWrites)
{
  for (const float measured : {-0.049f, -0.0501f, 1.049f, 1.0501f}) {
    TestSystem system;
    auto configuration = info(true, 1);
    auto & params = configuration.joints[0].parameters;
    params["motor_zero_rad"] = "0";
    params["position_min"] = "0";
    params["position_max"] = "1";
    system.fake->motors[1].position = measured;
    ASSERT_EQ(system.on_init(configuration), Callback::SUCCESS);
    const bool allowed = measured >= -0.05f && measured <= 1.05f;
    EXPECT_EQ(system.on_configure(rclcpp_lifecycle::State{}),
      allowed ? Callback::SUCCESS : Callback::ERROR);
    if (allowed) {
      EXPECT_DOUBLE_EQ(system.export_state_interfaces()[0].get_value(), measured < 0 ? 0.0 : 1.0);
    }
    for (const auto & frame : system.fake->sent) {EXPECT_TRUE(is_type(frame, 17));}
  }
}

TEST(Driver, GripperToleranceUsesMotorRadiansWithScaleAndDirection)
{
  for (const float measured : {0.05f, 0.0501f}) {
    TestSystem system;
    auto configuration = info(true, 1);
    auto & params = configuration.joints[0].parameters;
    params["motor_zero_rad"] = "0";
    params["direction"] = "-1";
    params["motor_radians_per_joint_unit"] = "119.2602";
    params["max_velocity"] = "0.01";
    params["position_min"] = "0";
    params["position_max"] = "0.05";
    system.fake->motors[1].position = measured;
    ASSERT_EQ(system.on_init(configuration), Callback::SUCCESS);
    EXPECT_EQ(system.on_configure(rclcpp_lifecycle::State{}),
      measured == 0.05f ? Callback::SUCCESS : Callback::ERROR);
    if (measured == 0.05f) {EXPECT_DOUBLE_EQ(system.export_state_interfaces()[0].get_value(), 0);}
  }
}

TEST(Driver, OvertravelFaultStopsOwnedMotorsAndLatches)
{
  TestSystem system;
  activate(system);
  system.fake->queue.clear();
  system.fake->queue.push_back(reply(1, p::kPosition, bits(-1.0501f)));  // q < -2 - 0.05.
  system.fake->sent.clear();
  EXPECT_EQ(system.read(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
  EXPECT_FALSE(system.fake->motors[1].running);
  EXPECT_FALSE(system.fake->motors[2].running);
  ASSERT_EQ(system.fake->sent.size(), 2u);
  for (const auto & frame : system.fake->sent) {EXPECT_TRUE(is_type(frame, 4));}
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
  EXPECT_EQ(system.fake->sent.size(), 2u);
}

TEST(Driver, BoundedFeedbackDoesNotHideRawTrackingErrorOrAllowOutOfRangeCommands)
{
  for (const bool invalid_command : {false, true}) {
    TestSystem system;
    auto configuration = info(false, 1);
    auto & params = configuration.joints[0].parameters;
    params["motor_zero_rad"] = "0";
    params["position_min"] = "0";
    params["position_max"] = "1";
    params["max_tracking_error"] = "0.01";
    system.fake->motors[1].position = invalid_command ? 0.0f : -0.02f;
    ASSERT_EQ(system.on_init(configuration), Callback::SUCCESS);
    ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    EXPECT_DOUBLE_EQ(system.export_state_interfaces()[0].get_value(), 0);
    system.fake->sent.clear();
    testing::internal::CaptureStderr();
    if (invalid_command) {
      system.export_command_interfaces()[0].set_value(-0.001);
      EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
    } else {
      EXPECT_EQ(system.read(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
    }
    const auto diagnostic = testing::internal::GetCapturedStderr();
    EXPECT_NE(diagnostic.find("motor=1 joint=joint1"), std::string::npos);
    EXPECT_NE(diagnostic.find("lower="), std::string::npos);
    if (!invalid_command) {
      EXPECT_NE(diagnostic.find("Joint tracking error exceeded"), std::string::npos);
      EXPECT_NE(diagnostic.find("raw_joint="), std::string::npos);
      EXPECT_NE(diagnostic.find("last_sent="), std::string::npos);
      EXPECT_NE(diagnostic.find("max_tracking_error="), std::string::npos);
    }
    EXPECT_FALSE(system.fake->motors[1].running);
    for (const auto & frame : system.fake->sent) {EXPECT_TRUE(is_type(frame, 4));}
  }
}

TEST(Driver, RejectsInvalidPositionToleranceBeforeOpeningBus)
{
  for (const std::string tolerance : {"-0.05", "nan", "inf"}) {
    TestSystem system;
    auto configuration = info(true, 1);
    configuration.hardware_parameters["position_limit_tolerance_rad"] = tolerance;
    EXPECT_EQ(system.on_init(configuration), Callback::ERROR);
    EXPECT_FALSE(system.fake->open);
  }
}

TEST(Driver, InvalidCommandStopsAllMotorsBeforeSendingAnyNewTarget)
{
  TestSystem system;
  activate(system);
  auto commands = system.export_command_interfaces();
  commands[0].set_value(0.6);
  commands[1].set_value(std::numeric_limits<double>::quiet_NaN());
  system.fake->sent.clear();
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
  ASSERT_EQ(system.fake->sent.size(), 2u);
  for (const auto & frame : system.fake->sent) {EXPECT_TRUE(is_type(frame, 4));}
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
  EXPECT_EQ(system.fake->sent.size(), 2u);  // No automatic re-enable.
}

TEST(Driver, StaleVelocityFailsEvenWhenPositionIsFresh)
{
  TestSystem system;
  activate(system);
  system.fake->queue.clear();
  system.fake->velocity_replies = false;
  system.offset = std::chrono::milliseconds(180);
  EXPECT_EQ(system.read(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
  EXPECT_FALSE(system.fake->motors[1].running);
  EXPECT_FALSE(system.fake->motors[2].running);
}

TEST(Driver, AllSixFaultBitsAreHandledAndResetModeDoesNotAutoEnable)
{
  for (const auto flags : {uint8_t(0xA0), uint8_t(0x00)}) {
    TestSystem system;
    activate(system);
    system.fake->queue.clear();
    system.fake->queue.push_back(status(1, flags));
    EXPECT_EQ(system.read(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
    EXPECT_FALSE(system.fake->motors[1].running);
    EXPECT_FALSE(system.fake->motors[2].running);
  }
}

TEST(Driver, ReadErrorAndNonFiniteFeedbackLatchFaults)
{
  for (const auto bad_reply : {
    reply(1, p::kPosition, bits(0), 1),
    reply(1, p::kPosition, bits(std::numeric_limits<float>::infinity()))})
  {
    TestSystem system;
    activate(system);
    system.fake->queue.clear();
    system.fake->queue.push_back(bad_reply);
    EXPECT_EQ(system.read(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
    EXPECT_FALSE(system.fake->motors[1].running);
  }
}

TEST(Driver, RejectsLongControlCycleAndSendFailure)
{
  TestSystem system;
  activate(system);
  ASSERT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::OK);
  system.offset = std::chrono::milliseconds(100);
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.1)), Return::ERROR);
  EXPECT_FALSE(system.fake->motors[1].running);
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  system.fake->fail_send = true;
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
}

TEST(Driver, FirstWriteExcludesStartupTimeButLaterLongPeriodsStillFault)
{
  TestSystem system;
  activate(system);
  system.fake->sent.clear();
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.5)), Return::OK);
  for (const auto & frame : system.fake->sent) {
    ASSERT_TRUE(is_target(frame));
    EXPECT_FLOAT_EQ(target(frame), 1.5f);  // Startup period cannot cause a target jump.
  }
  system.offset = std::chrono::milliseconds(100);
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.1)), Return::ERROR);
  EXPECT_FALSE(system.fake->motors[1].running);
}

TEST(Driver, DelayedFirstWriteStillFaultsAfterActivation)
{
  TestSystem system;
  activate(system);
  system.offset = std::chrono::milliseconds(60);
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::ERROR);
  EXPECT_FALSE(system.fake->motors[1].running);
}

TEST(Driver, StartupTimeReportedOnSecondWriteStillHoldsWithoutAdvancingTargets)
{
  TestSystem system;
  activate(system);
  ASSERT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.01)), Return::OK);
  system.export_command_interfaces()[0].set_value(1.0);
  system.fake->sent.clear();
  EXPECT_EQ(system.write(rclcpp::Time{}, rclcpp::Duration::from_seconds(0.1)), Return::OK);
  for (const auto & frame : system.fake->sent) {
    ASSERT_TRUE(is_target(frame));
    EXPECT_FLOAT_EQ(target(frame), 1.5f);
  }
}

TEST(Driver, WatchdogReadbackFailurePreventsAllEnableCommands)
{
  TestSystem system;
  ASSERT_EQ(system.on_init(info(false)), Callback::SUCCESS);
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  system.fake->ignore_register = p::kCanTimeout;
  EXPECT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::ERROR);
  for (const auto & frame : system.fake->sent) {EXPECT_FALSE(is_type(frame, 3));}
}

TEST(Driver, PartialEnableFailureStopsPreviouslyEnabledMotors)
{
  TestSystem system;
  ASSERT_EQ(system.on_init(info(false)), Callback::SUCCESS);
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  system.fake->ignore_enable = 2;
  EXPECT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::ERROR);
  EXPECT_FALSE(system.fake->motors[1].running);
  EXPECT_FALSE(system.fake->motors[2].running);
}

TEST(Driver, MissingMotorFailsConfigurationWithoutAnyEnable)
{
  TestSystem system;
  system.fake->motors.erase(2);
  ASSERT_EQ(system.on_init(info(false)), Callback::SUCCESS);
  EXPECT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::ERROR);
  EXPECT_FALSE(system.fake->open);
  for (const auto & frame : system.fake->sent) {EXPECT_TRUE(is_type(frame, 17));}
}

TEST(Driver, RejectsBadMappingAndUnconfirmedCalibrationBeforeOpeningBus)
{
  TestSystem system;
  auto configuration = info(false);
  configuration.hardware_parameters["calibration_confirmed"] = "false";
  EXPECT_EQ(system.on_init(configuration), Callback::ERROR);
  configuration = info(false);
  configuration.joints[1].parameters["motor_id"] = "1";
  EXPECT_EQ(system.on_init(configuration), Callback::ERROR);
  configuration = info(false);
  configuration.joints[0].parameters["direction"] = "0";
  EXPECT_EQ(system.on_init(configuration), Callback::ERROR);
  EXPECT_FALSE(system.fake->open);
}

TEST(Plugin, LoadsUsingRos2ControlPluginlibName)
{
  pluginlib::ClassLoader<hardware_interface::SystemInterface> loader(
    "hardware_interface", "hardware_interface::SystemInterface");
  EXPECT_NO_THROW(loader.createSharedInstance("rebot_arm_rs_hardware/RSSystem"));
}

TEST(SocketCan, MissingInterfaceFailsWithoutTouchingRealCan0)
{
  hw::SocketCan socket;
  EXPECT_THROW(socket.open("no_such_can", 253), std::exception);
  EXPECT_THROW(socket.open(std::string(30, 'x'), 253), std::invalid_argument);
}

TEST(SocketCan, TransientCongestionRetriesOnlyUnacceptedFrameAndKeepsOrder)
{
  CongestedSocket socket;
  const auto first = p::read_parameter(253, 1, p::kPosition);
  const auto second = p::write_float(253, 2, p::kPositionTarget, 1.0f);
  socket.errors = {ENOBUFS, EAGAIN, EINTR, 0};
  EXPECT_NO_THROW(socket.send(first));
  EXPECT_NO_THROW(socket.send(second));
  ASSERT_EQ(socket.attempts.size(), 5u);
  ASSERT_EQ(socket.accepted.size(), 2u);
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(std::memcmp(&socket.attempts[i], &first, sizeof(first)), 0);
  }
  EXPECT_EQ(std::memcmp(&socket.accepted[0], &first, sizeof(first)), 0);
  EXPECT_EQ(std::memcmp(&socket.accepted[1], &second, sizeof(second)), 0);
  EXPECT_GE(socket.accepted_at[1] - socket.accepted_at[0], std::chrono::microseconds(200));
}

TEST(SocketCan, PermanentCongestionTimesOutAndNeverAcceptsOrReordersCommands)
{
  CongestedSocket socket;
  socket.persistent_error = ENOBUFS;
  const auto start = std::chrono::steady_clock::now();
  try {
    socket.send(p::write_float(253, 1, p::kPositionTarget, 1.0f));
    FAIL() << "Persistent congestion must fail";
  } catch (const std::system_error & error) {
    EXPECT_EQ(error.code().value(), ENOBUFS);
    EXPECT_NE(std::string(error.what()).find("within 5 ms"), std::string::npos);
  }
  EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(5));
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(250));
  EXPECT_TRUE(socket.accepted.empty());
}

TEST(SocketCan, PermanentIoErrorsAndShortFramesFailWithoutRetry)
{
  CongestedSocket socket;
  socket.persistent_error = ENETDOWN;
  EXPECT_THROW(socket.send(p::read_parameter(253, 1, p::kPosition)), std::system_error);
  EXPECT_EQ(socket.attempts.size(), 1u);
  socket.persistent_error = 0;
  socket.short_send = true;
  EXPECT_THROW(socket.send(p::read_parameter(253, 1, p::kPosition)), std::runtime_error);
  EXPECT_EQ(socket.attempts.size(), 2u);
  EXPECT_TRUE(socket.accepted.empty());
}

namespace
{
std::string freedrive_urdf()
{
  return R"xml(
<robot name="freedrive_test">
  <link name="base_link"/>
  <link name="link1">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <link name="gripper_link">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="30.0" velocity="3.0"/>
  </joint>
  <joint name="gripper_joint1" type="prismatic">
    <parent link="link1"/>
    <child link="gripper_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="0.0" upper="0.05" effort="10.0" velocity="0.1"/>
  </joint>
</robot>
)xml";
}

hardware_interface::HardwareInfo freedrive_info(
  double mit_torque_limit = 20.0, bool include_arm_joint = true)
{
  hardware_interface::HardwareInfo result;
  result.name = "test_rs_system";
  result.type = "system";
  result.original_xml = freedrive_urdf();
  result.hardware_parameters = {
    {"can_interface", "not_a_real_can_interface"}, {"host_id", "253"},
    {"read_only", "false"}, {"calibration_confirmed", "true"},
    {"control_mode", "mit"}, {"gravity_mode", "freedrive"},
    {"gravity_scale", "1.0"}, {"gravity_ramp_s", "2.0"},
    {"freedrive_damping_scale", "0.3"},
    {"feedback_timeout_s", "0.15"}, {"startup_timeout_s", "0.03"},
    {"poll_rate_hz", "50"}, {"max_control_period_s", "0.05"}, {"watchdog_ms", "200"}};
  if (include_arm_joint) {
    hardware_interface::ComponentInfo joint1;
    joint1.name = "joint1";
    joint1.type = "joint";
    joint1.parameters = {
      {"motor_id", "1"}, {"direction", "1"}, {"motor_zero_rad", "0.0"},
      {"joint_zero", "0.0"}, {"motor_radians_per_joint_unit", "1.0"},
      {"position_min", "-2.0"}, {"position_max", "2.0"}, {"max_velocity", "3.0"},
      {"max_tracking_error", "0.15"}, {"current_limit_a", "14.3"},
      {"model", "RS06"}, {"mit_kp", "50.0"}, {"mit_kd", "3.0"},
      {"mit_torque_limit_nm", std::to_string(mit_torque_limit)}};
    joint1.state_interfaces = {
      interface("position"), interface("velocity"),
      interface("gravity_torque"), interface("gravity_feedforward")};
    result.joints.push_back(joint1);
  }
  hardware_interface::ComponentInfo gripper;
  gripper.name = "gripper_joint1";
  gripper.type = "joint";
  gripper.parameters = {
    {"motor_id", "7"}, {"direction", "1"}, {"motor_zero_rad", "0.0"},
    {"joint_zero", "0.0"}, {"motor_radians_per_joint_unit", "100.0"},
    {"position_min", "0.0"}, {"position_max", "0.05"}, {"max_velocity", "0.1"},
    {"max_tracking_error", "0.02"}, {"current_limit_a", "4.7"},
    {"model", "RS00"}, {"mit_kp", "12.0"}, {"mit_kd", "0.05"},
    {"mit_torque_limit_nm", "3.5"}, {"mit_hold_torque_limit_nm", "1.0"}};
  gripper.state_interfaces = {interface("position"), interface("velocity")};
  result.joints.push_back(gripper);
  return result;
}

uint16_t u16_be(const uint8_t * data, std::size_t offset)
{
  return (uint16_t(data[offset]) << 8) | uint16_t(data[offset + 1]);
}

double find_state(
  const std::vector<hardware_interface::StateInterface> & states,
  const std::string & name)
{
  for (const auto & state : states) {
    if (state.get_name() == name) {return state.get_value();}
  }
  ADD_FAILURE() << "Missing state interface: " << name;
  return std::numeric_limits<double>::quiet_NaN();
}

uint8_t frame_motor_id(const can_frame & frame)
{
  return static_cast<uint8_t>(frame.can_id & 0xFF);
}

double decode_mit_torque(const can_frame & frame, float max_torque)
{
  const uint16_t torque_code = (frame.can_id >> 8) & 0xFFFFu;
  return (double(torque_code) / 32767.0 - 1.0) * double(max_torque);
}

can_frame fault21(uint8_t motor, uint32_t fault, uint32_t warning = 0)
{
  can_frame frame{};
  frame.can_id = CAN_EFF_FLAG | (21u << 24) | (uint32_t(motor) << 8) | 253;
  frame.can_dlc = 8;
  std::memcpy(frame.data, &fault, 4);
  std::memcpy(frame.data + 4, &warning, 4);
  return frame;
}

std::string two_arm_freedrive_urdf()
{
  return R"xml(
<robot name="two_arm_freedrive_test">
  <link name="base_link"/>
  <link name="link1">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial>
      <origin xyz="0.5 0 0" rpy="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="30.0" velocity="3.0"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="30.0" velocity="3.0"/>
  </joint>
</robot>
)xml";
}
}  // namespace

TEST(Driver, FreedriveSendsPureGravityCompAndLeavesGripperReadOnly)
{
  TestSystem system;
  system.fake->motors.clear();
  system.fake->motors[1] = FakeMotor{0.0f, 0.0f, false, {}};
  system.fake->motors[7] = FakeMotor{0.0f, 0.0f, false, {}};
  ASSERT_EQ(system.on_init(freedrive_info(20.0)), Callback::SUCCESS);
  EXPECT_TRUE(system.export_command_interfaces().empty());
  const auto states = system.export_state_interfaces();
  std::set<std::string> state_names;
  for (const auto & state : states) {state_names.insert(state.get_name());}
  EXPECT_EQ(state_names, (std::set<std::string>{
      "joint1/position", "joint1/velocity",
      "joint1/gravity_torque", "joint1/gravity_feedforward",
      "gripper_joint1/position", "gripper_joint1/velocity"}));

  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  EXPECT_TRUE(system.fake->motors.at(1).running);
  EXPECT_FALSE(system.fake->motors.at(7).running);

  // Verify initial MIT enable frame on ID 1 has kp=0, vel=0x7FFF, torque=0x7FFF, expected kd.
  const auto & frames = system.fake->sent;
  const auto first_mit = std::find_if(frames.begin(), frames.end(), [](const can_frame & frame) {
      return is_type(frame, 1);
    });
  ASSERT_NE(first_mit, frames.end());
  EXPECT_EQ(frame_motor_id(*first_mit), 1u);
  EXPECT_EQ(u16_be(first_mit->data, 2), 0x7FFFu);
  EXPECT_EQ(u16_be(first_mit->data, 4), 0u);
  const auto expected_kd = static_cast<uint16_t>((float(0.3 * 3.0) / 100.0f) * 65535.0f);
  EXPECT_EQ(u16_be(first_mit->data, 6), expected_kd);
  EXPECT_EQ((first_mit->can_id >> 8) & 0xFFFFu, 0x7FFFu);

  // Exact physical sign: 3.0 kg at +0.5 m X around +Y axis with -Z gravity -> tau_y = -14.715 N m.
  const auto period = rclcpp::Duration::from_seconds(0.02);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  const double initial_gravity = find_state(states, "joint1/gravity_torque");
  ASSERT_NEAR(initial_gravity, -14.715, 0.01);
  system.offset += std::chrono::milliseconds(1000);
  system.fake->queue.clear();
  system.fake->queue.push_back(reply(1, p::kPosition, bits(0.0f)));
  system.fake->queue.push_back(reply(1, p::kVelocity, bits(0.0f)));
  system.fake->queue.push_back(reply(7, p::kPosition, bits(0.0f)));
  system.fake->queue.push_back(reply(7, p::kVelocity, bits(0.0f)));
  ASSERT_EQ(system.read(rclcpp::Time{}, period), Return::OK);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  EXPECT_NEAR(find_state(states, "joint1/gravity_feedforward"), 0.5 * initial_gravity, 0.25);
  EXPECT_NEAR(decode_mit_torque(frames.back(), 36.0f), 0.5 * initial_gravity, 0.25);

  // Past ramp, move joint1 well beyond max_tracking_error (0.15) -> must NOT fault and updates t_ff.
  system.offset += std::chrono::milliseconds(1500);
  system.fake->motors.at(1).position = 0.5f;
  system.fake->queue.clear();
  system.fake->queue.push_back(reply(1, p::kPosition, bits(0.5f)));
  system.fake->queue.push_back(reply(1, p::kVelocity, bits(0.0f)));
  system.fake->queue.push_back(reply(7, p::kPosition, bits(0.0f)));
  system.fake->queue.push_back(reply(7, p::kVelocity, bits(0.0f)));
  ASSERT_EQ(system.read(rclcpp::Time{}, period), Return::OK);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  const double moved_gravity = find_state(states, "joint1/gravity_torque");
  EXPECT_NEAR(moved_gravity, -14.715 * std::cos(0.5), 0.01);
  EXPECT_GT(moved_gravity, initial_gravity + 1.0);  // Less negative at q1 = 0.5 rad.
  EXPECT_NEAR(find_state(states, "joint1/gravity_feedforward"), moved_gravity, 1e-6);
  EXPECT_TRUE(is_type(frames.back(), 1));
  EXPECT_EQ(frame_motor_id(frames.back()), 1u);
  EXPECT_EQ(u16_be(frames.back().data, 4), 0u);
  EXPECT_NEAR(decode_mit_torque(frames.back(), 36.0f), moved_gravity, 36.0 / 32767.0 + 1e-4);
  const uint16_t pos_code = u16_be(frames.back().data, 0);
  const double sent_pos = (double(pos_code) / 32767.0 - 1.0) * p::MitLimits::position;
  EXPECT_NEAR(sent_pos, 0.5, 0.002);

  // Moving gripper_joint1 to 0.05 m moves 2.0 kg outward by 0.05 m -> more negative torque.
  system.offset += std::chrono::milliseconds(20);
  system.fake->motors.at(7).position = 5.0f;  // 0.05 m per finger.
  system.fake->queue.clear();
  system.fake->queue.push_back(reply(1, p::kPosition, bits(0.5f)));
  system.fake->queue.push_back(reply(1, p::kVelocity, bits(0.0f)));
  system.fake->queue.push_back(reply(7, p::kPosition, bits(5.0f)));
  system.fake->queue.push_back(reply(7, p::kVelocity, bits(0.0f)));
  ASSERT_EQ(system.read(rclcpp::Time{}, period), Return::OK);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  const double gripper_moved_gravity = find_state(states, "joint1/gravity_torque");
  EXPECT_NEAR(gripper_moved_gravity, -(1.0 * 0.5 + 2.0 * 0.55) * 9.81 * std::cos(0.5), 0.01);
  EXPECT_LT(gripper_moved_gravity, moved_gravity - 0.5);
  EXPECT_NEAR(find_state(states, "joint1/gravity_feedforward"), gripper_moved_gravity, 1e-6);
  EXPECT_NEAR(decode_mit_torque(frames.back(), 36.0f), gripper_moved_gravity, 36.0 / 32767.0 + 1e-4);

  // All frames sent to ID 7 must be type 17 (read-only).
  for (const auto & frame : frames) {
    if (frame_motor_id(frame) == 7u) {
      EXPECT_TRUE(is_type(frame, 17));
    }
  }

  // Deactivate stops only ID 1 and zeroes gravity_feedforward.
  const std::size_t before_stop = frames.size();
  ASSERT_EQ(system.on_deactivate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  EXPECT_DOUBLE_EQ(find_state(states, "joint1/gravity_feedforward"), 0.0);
  bool stopped_id1 = false;
  for (std::size_t i = before_stop; i < frames.size(); ++i) {
    if (is_type(frames[i], 4)) {
      EXPECT_EQ(frame_motor_id(frames[i]), 1u);
      stopped_id1 = true;
    }
  }
  EXPECT_TRUE(stopped_id1);

  // Saturated clamp case: mit_torque_limit_nm = 5.0 -> budget = -4.0 N m, plus 5 s warning throttle.
  TestSystem clamped;
  clamped.fake->motors.clear();
  clamped.fake->motors[1] = FakeMotor{0.0f, 0.0f, false, {}};
  clamped.fake->motors[7] = FakeMotor{0.0f, 0.0f, false, {}};
  ASSERT_EQ(clamped.on_init(freedrive_info(5.0)), Callback::SUCCESS);
  ASSERT_EQ(clamped.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(clamped.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(clamped.write(rclcpp::Time{}, period), Return::OK);
  const auto clamped_states = clamped.export_state_interfaces();
  const auto count_warnings = [](const std::string & text) {
      std::size_t count = 0;
      std::size_t pos = 0;
      while ((pos = text.find("clamped to 4.000 N m budget", pos)) != std::string::npos) {
        ++count;
        pos += 1;
      }
      return count;
    };
  testing::internal::CaptureStderr();
  for (int i = 0; i < 3; ++i) {
    clamped.offset += (i == 0) ? std::chrono::milliseconds(2500) : std::chrono::milliseconds(20);
    clamped.fake->queue.clear();
    clamped.fake->queue.push_back(reply(1, p::kPosition, bits(0.0f)));
    clamped.fake->queue.push_back(reply(1, p::kVelocity, bits(0.0f)));
    clamped.fake->queue.push_back(reply(7, p::kPosition, bits(0.0f)));
    clamped.fake->queue.push_back(reply(7, p::kVelocity, bits(0.0f)));
    ASSERT_EQ(clamped.read(rclcpp::Time{}, period), Return::OK);
    ASSERT_EQ(clamped.write(rclcpp::Time{}, period), Return::OK);
  }
  const auto first_warnings = testing::internal::GetCapturedStderr();
  EXPECT_EQ(count_warnings(first_warnings), 1u);
  EXPECT_DOUBLE_EQ(find_state(clamped_states, "joint1/gravity_feedforward"), -4.0);
  EXPECT_NEAR(decode_mit_torque(clamped.fake->sent.back(), 36.0f), -4.0, 36.0 / 32767.0 + 1e-4);

  // After > 5 s, a second warning should be logged.
  testing::internal::CaptureStderr();
  clamped.offset += std::chrono::milliseconds(5100);
  clamped.fake->queue.clear();
  clamped.fake->queue.push_back(reply(1, p::kPosition, bits(0.0f)));
  clamped.fake->queue.push_back(reply(1, p::kVelocity, bits(0.0f)));
  clamped.fake->queue.push_back(reply(7, p::kPosition, bits(0.0f)));
  clamped.fake->queue.push_back(reply(7, p::kVelocity, bits(0.0f)));
  ASSERT_EQ(clamped.read(rclcpp::Time{}, period), Return::OK);
  ASSERT_EQ(clamped.write(rclcpp::Time{}, period), Return::OK);
  const auto second_warnings = testing::internal::GetCapturedStderr();
  EXPECT_EQ(count_warnings(second_warnings), 1u);
}

TEST(Driver, FreedriveHandlesDirectionScaleAndMultiMotorKeepalive)
{
  TestSystem system;
  system.fake->motors.clear();
  system.fake->motors[1] = FakeMotor{0.0f, 0.0f, false, {}};
  system.fake->motors[2] = FakeMotor{0.0f, 0.0f, false, {}};
  hardware_interface::HardwareInfo cfg;
  cfg.name = "two_arm_rs_system";
  cfg.type = "system";
  cfg.original_xml = two_arm_freedrive_urdf();
  cfg.hardware_parameters = {
    {"can_interface", "not_a_real_can_interface"}, {"host_id", "253"},
    {"read_only", "false"}, {"calibration_confirmed", "true"},
    {"control_mode", "mit"}, {"gravity_mode", "freedrive"},
    {"gravity_scale", "1.0"}, {"gravity_ramp_s", "0.5"},
    {"freedrive_damping_scale", "0.3"},
    {"feedback_timeout_s", "0.15"}, {"startup_timeout_s", "0.08"},
    {"poll_rate_hz", "50"}, {"max_control_period_s", "0.05"}, {"watchdog_ms", "200"}};
  hardware_interface::ComponentInfo j1;
  j1.name = "joint1";
  j1.type = "joint";
  j1.parameters = {
    {"motor_id", "1"}, {"direction", "-1"}, {"motor_zero_rad", "0.0"},
    {"joint_zero", "0.0"}, {"motor_radians_per_joint_unit", "1.0"},
    {"position_min", "-2.0"}, {"position_max", "2.0"}, {"max_velocity", "3.0"},
    {"max_tracking_error", "0.15"}, {"current_limit_a", "14.3"},
    {"model", "RS06"}, {"mit_kp", "50.0"}, {"mit_kd", "3.0"},
    {"mit_torque_limit_nm", "25.0"}};
  j1.state_interfaces = {
    interface("position"), interface("velocity"),
    interface("gravity_torque"), interface("gravity_feedforward")};
  hardware_interface::ComponentInfo j2;
  j2.name = "joint2";
  j2.type = "joint";
  j2.parameters = {
    {"motor_id", "2"}, {"direction", "1"}, {"motor_zero_rad", "0.0"},
    {"joint_zero", "0.0"}, {"motor_radians_per_joint_unit", "2.0"},
    {"position_min", "-2.0"}, {"position_max", "2.0"}, {"max_velocity", "3.0"},
    {"max_tracking_error", "0.15"}, {"current_limit_a", "14.3"},
    {"model", "RS06"}, {"mit_kp", "50.0"}, {"mit_kd", "3.0"},
    {"mit_torque_limit_nm", "25.0"}};
  j2.state_interfaces = {
    interface("position"), interface("velocity"),
    interface("gravity_torque"), interface("gravity_feedforward")};
  cfg.joints = {j1, j2};

  ASSERT_EQ(system.on_init(cfg), Callback::SUCCESS);
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  // Force ID 2 enable to time out so ID 1 receives keepalive MIT frames during on_activate().
  system.fake->ignore_enable = 2;
  EXPECT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::ERROR);
  std::size_t id1_mit_frames = 0;
  for (const auto & frame : system.fake->sent) {
    if (is_type(frame, 1) && frame_motor_id(frame) == 1u) {
      ++id1_mit_frames;
      EXPECT_EQ(u16_be(frame.data, 4), 0u);
      EXPECT_EQ((frame.can_id >> 8) & 0xFFFFu, 0x7FFFu);
    }
  }
  EXPECT_GE(id1_mit_frames, 2u);  // Initial enable frame + at least one keepalive frame.

  // Re-configure and activate cleanly to verify direction=-1 and scale=2.0 feedforward math.
  system.fake->ignore_enable.reset();
  system.fake->sent.clear();
  ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
  const auto period = rclcpp::Duration::from_seconds(0.02);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  system.offset += std::chrono::milliseconds(600);
  system.fake->queue.clear();
  system.fake->queue.push_back(reply(1, p::kPosition, bits(0.0f)));
  system.fake->queue.push_back(reply(1, p::kVelocity, bits(0.0f)));
  system.fake->queue.push_back(reply(2, p::kPosition, bits(0.0f)));
  system.fake->queue.push_back(reply(2, p::kVelocity, bits(0.0f)));
  system.fake->sent.clear();
  ASSERT_EQ(system.read(rclcpp::Time{}, period), Return::OK);
  ASSERT_EQ(system.write(rclcpp::Time{}, period), Return::OK);
  const auto states = system.export_state_interfaces();
  const double g1 = find_state(states, "joint1/gravity_torque");
  const double g2 = find_state(states, "joint2/gravity_torque");
  EXPECT_NEAR(g1, -14.715, 0.01);
  EXPECT_NEAR(g2, -9.81, 0.01);
  // Virtual work: t_motor = g * direction / scale.
  EXPECT_NEAR(find_state(states, "joint1/gravity_feedforward"), -g1, 1e-6);  // +14.715
  EXPECT_NEAR(find_state(states, "joint2/gravity_feedforward"), g2 / 2.0, 1e-6);  // -4.905
  bool checked_id1 = false, checked_id2 = false;
  for (const auto & frame : system.fake->sent) {
    if (is_type(frame, 1) && frame_motor_id(frame) == 1u) {
      EXPECT_NEAR(decode_mit_torque(frame, 36.0f), 14.715, 36.0 / 32767.0 + 1e-2);
      checked_id1 = true;
    } else if (is_type(frame, 1) && frame_motor_id(frame) == 2u) {
      EXPECT_NEAR(decode_mit_torque(frame, 36.0f), -4.905, 36.0 / 32767.0 + 1e-2);
      checked_id2 = true;
    }
  }
  EXPECT_TRUE(checked_id1 && checked_id2);
}

TEST(Driver, FreedriveFaultsOnStatusFlagsRunawayVelocityAndGripperOvertravel)
{
  const auto period = rclcpp::Duration::from_seconds(0.02);
  const auto run_fault_case = [&](auto inject_fault, bool expect_id7_read_only = false) {
      TestSystem system;
      system.fake->motors.clear();
      system.fake->motors[1] = FakeMotor{0.0f, 0.0f, false, {}};
      system.fake->motors[7] = FakeMotor{0.0f, 0.0f, false, {}};
      ASSERT_EQ(system.on_init(freedrive_info(20.0)), Callback::SUCCESS);
      ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
      ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
      system.fake->sent.clear();
      system.fake->queue.clear();
      inject_fault(system);
      EXPECT_EQ(system.read(rclcpp::Time{}, period), Return::ERROR);
      bool stopped_id1 = false;
      for (const auto & frame : system.fake->sent) {
        if (is_type(frame, 4)) {
          EXPECT_EQ(frame_motor_id(frame), 1u);
          stopped_id1 = true;
        }
        EXPECT_FALSE(is_type(frame, 3));
        if (expect_id7_read_only && frame_motor_id(frame) == 7u) {
          EXPECT_TRUE(is_type(frame, 17));
        }
      }
      EXPECT_TRUE(stopped_id1);
      EXPECT_FALSE(system.fake->motors.at(1).running);
      const std::size_t after_fault = system.fake->sent.size();
      EXPECT_EQ(system.write(rclcpp::Time{}, period), Return::ERROR);
      EXPECT_EQ(system.fake->sent.size(), after_fault);
    };

  // Type 2 fault bits (0xA0).
  run_fault_case([](TestSystem & s) {s.fake->queue.push_back(status(1, 0xA0));});
  // Type 2 mode != Run (0x00).
  run_fault_case([](TestSystem & s) {s.fake->queue.push_back(status(1, 0x00));});
  // Type 21 fault frame.
  run_fault_case([](TestSystem & s) {s.fake->queue.push_back(fault21(1, 1));});
  // Runaway velocity (|vel| > max_velocity = 3.0 rad/s).
  run_fault_case([](TestSystem & s) {
      s.fake->queue.push_back(reply(1, p::kVelocity, bits(3.5f)));
    });
  // Gripper overtravel (> 0.05 m + 0.05 rad / 100 scale = 5.05 motor rad).
  run_fault_case([](TestSystem & s) {
      s.fake->queue.push_back(reply(7, p::kPosition, bits(5.06f)));
    }, true);
}

TEST(Driver, FreedriveStillStopsOnOvertravelAndStaleFeedback)
{
  const auto period = rclcpp::Duration::from_seconds(0.02);
  // Overtravel past tolerance.
  {
    TestSystem system;
    system.fake->motors.clear();
    system.fake->motors[1] = FakeMotor{0.0f, 0.0f, false, {}};
    system.fake->motors[7] = FakeMotor{0.0f, 0.0f, false, {}};
    ASSERT_EQ(system.on_init(freedrive_info(20.0)), Callback::SUCCESS);
    ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    system.fake->sent.clear();
    system.fake->queue.clear();
    system.fake->queue.push_back(reply(1, p::kPosition, bits(-2.051f)));
    EXPECT_EQ(system.read(rclcpp::Time{}, period), Return::ERROR);
    ASSERT_EQ(system.fake->sent.size(), 1u);
    EXPECT_TRUE(is_type(system.fake->sent[0], 4));
    EXPECT_EQ(frame_motor_id(system.fake->sent[0]), 1u);
    EXPECT_FALSE(system.fake->motors.at(1).running);
    EXPECT_EQ(system.write(rclcpp::Time{}, period), Return::ERROR);
    EXPECT_EQ(system.fake->sent.size(), 1u);
  }
  // Stale velocity feedback.
  {
    TestSystem system;
    system.fake->motors.clear();
    system.fake->motors[1] = FakeMotor{0.0f, 0.0f, false, {}};
    system.fake->motors[7] = FakeMotor{0.0f, 0.0f, false, {}};
    ASSERT_EQ(system.on_init(freedrive_info(20.0)), Callback::SUCCESS);
    ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    system.fake->sent.clear();
    system.fake->queue.clear();
    system.fake->velocity_replies = false;
    system.offset += std::chrono::milliseconds(180);
    EXPECT_EQ(system.read(rclcpp::Time{}, period), Return::ERROR);
    bool stopped_id1 = false;
    for (const auto & frame : system.fake->sent) {
      if (is_type(frame, 4)) {
        EXPECT_EQ(frame_motor_id(frame), 1u);
        stopped_id1 = true;
      }
      EXPECT_FALSE(is_type(frame, 3));
    }
    EXPECT_TRUE(stopped_id1);
    EXPECT_FALSE(system.fake->motors.at(1).running);
    const std::size_t after_fault = system.fake->sent.size();
    EXPECT_EQ(system.write(rclcpp::Time{}, period), Return::ERROR);
    EXPECT_EQ(system.fake->sent.size(), after_fault);
  }
}

TEST(Driver, FreedriveRejectsInvalidParametersBeforeOpeningBus)
{
  const auto check_rejected = [](const hardware_interface::HardwareInfo & cfg) {
      TestSystem system;
      EXPECT_EQ(system.on_init(cfg), Callback::ERROR);
      EXPECT_FALSE(system.fake->open);
    };
  {auto cfg = freedrive_info(); cfg.hardware_parameters["control_mode"] = "csp"; check_rejected(cfg);}
  {auto cfg = freedrive_info(); cfg.hardware_parameters["read_only"] = "true"; check_rejected(cfg);}
  {
    auto cfg = freedrive_info();
    cfg.hardware_parameters["mit_tuning"] = "true";
    cfg.joints[0].state_interfaces.push_back(interface("mit_kp"));
    cfg.joints[0].state_interfaces.push_back(interface("mit_kd"));
    check_rejected(cfg);
  }
  for (const std::string bad : {"0", "1.1", "nan"}) {
    auto cfg = freedrive_info();
    cfg.hardware_parameters["gravity_scale"] = bad;
    check_rejected(cfg);
  }
  for (const std::string bad : {"0", "0.49"}) {
    auto cfg = freedrive_info();
    cfg.hardware_parameters["gravity_ramp_s"] = bad;
    check_rejected(cfg);
  }
  for (const std::string bad : {"0", "0.049", "-0.1", "1.1", "nan"}) {
    auto cfg = freedrive_info();
    cfg.hardware_parameters["freedrive_damping_scale"] = bad;
    check_rejected(cfg);
  }
  {
    // Quantized wire kd == 0 on RS06 (0.01 * 0.05 / 100 * 65535 = 0.327 -> 0).
    auto cfg = freedrive_info();
    cfg.hardware_parameters["freedrive_damping_scale"] = "0.05";
    cfg.joints[0].parameters["mit_kd"] = "0.01";
    check_rejected(cfg);
  }
  {
    auto cfg = freedrive_info();
    cfg.joints[0].command_interfaces.push_back(interface("position"));
    check_rejected(cfg);
  }
  check_rejected(freedrive_info(20.0, false));
}

TEST(Driver, ReadAppliesJitterMarginToPollPeriod)
{
  // 100 Hz poll (10 ms period): skips at 7 ms, polls at 9 ms (>= 0.8 * 10 ms).
  {
    TestSystem system;
    auto cfg = info(true, 1);
    cfg.hardware_parameters["poll_rate_hz"] = "100";
    ASSERT_EQ(system.on_init(cfg), Callback::SUCCESS);
    ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    system.fake->sent.clear();
    const auto period = rclcpp::Duration::from_seconds(0.01);
    system.offset += std::chrono::milliseconds(7);
    ASSERT_EQ(system.read(rclcpp::Time{}, period), Return::OK);
    EXPECT_TRUE(system.fake->sent.empty());
    system.offset += std::chrono::milliseconds(2);
    ASSERT_EQ(system.read(rclcpp::Time{}, period), Return::OK);
    EXPECT_FALSE(system.fake->sent.empty());
    EXPECT_TRUE(std::all_of(system.fake->sent.begin(), system.fake->sent.end(),
      [](const auto & frame) {return is_type(frame, 17);}));
  }
  // 50 Hz poll (20 ms period): skips at 10 ms, polls at 16 ms (>= 0.8 * 20 ms).
  {
    TestSystem system;
    auto cfg = info(true, 1);
    cfg.hardware_parameters["poll_rate_hz"] = "50";
    ASSERT_EQ(system.on_init(cfg), Callback::SUCCESS);
    ASSERT_EQ(system.on_configure(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    ASSERT_EQ(system.on_activate(rclcpp_lifecycle::State{}), Callback::SUCCESS);
    system.fake->sent.clear();
    const auto period = rclcpp::Duration::from_seconds(0.01);
    system.offset += std::chrono::milliseconds(10);
    ASSERT_EQ(system.read(rclcpp::Time{}, period), Return::OK);
    EXPECT_TRUE(system.fake->sent.empty());
    system.offset += std::chrono::milliseconds(6);
    ASSERT_EQ(system.read(rclcpp::Time{}, period), Return::OK);
    EXPECT_FALSE(system.fake->sent.empty());
    EXPECT_TRUE(std::all_of(system.fake->sent.begin(), system.fake->sent.end(),
      [](const auto & frame) {return is_type(frame, 17);}));
  }
}
