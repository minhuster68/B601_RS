#include "rebot_arm_gravity_compensation/gravity_model.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <stdexcept>

int main(int argc, char ** argv)
{
  if (argc != 1 && argc != 7 && argc != 8) {
    std::cerr << "Usage: gravity_at_pose [q1 q2 q3 q4 q5 q6 [opening_m_per_finger]]\n"
              << "Arm angles are in radians. With no arguments the model uses URDF zero.\n";
    return 2;
  }
  try {
    const std::vector<std::string> joints{
      "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper_joint1", "gripper_joint2"};
    std::vector<double> positions(joints.size(), 0.0);
    for (int i = 1; i < argc; ++i) {
      std::size_t used = 0;
      const std::string argument(argv[i]);
      positions[i - 1] = std::stod(argument, &used);
      if (used != argument.size() || !std::isfinite(positions[i - 1])) {
        throw std::invalid_argument("Invalid joint position: " + argument);
      }
    }
    positions[7] = positions[6];  // URDF gripper mimic has multiplier 1 and offset 0.
    const auto path = ament_index_cpp::get_package_share_directory("rebot_arm_rs_description") +
      "/urdf/ReBot_Arm_RS.urdf";
    std::ifstream file(path);
    if (!file) {throw std::runtime_error("Cannot read " + path);}
    const std::string xml((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    rebot_arm_gravity_compensation::GravityModel model(xml, joints);
    const auto & torque = model.compute(positions);
    std::cout << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < 6; ++i) {
      std::cout << joints[i] << " q_rad=" << positions[i] << " gravity_nm=" << torque[i] << '\n';
    }
  } catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
