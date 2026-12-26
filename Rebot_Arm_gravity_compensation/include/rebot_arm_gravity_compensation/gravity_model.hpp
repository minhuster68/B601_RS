#pragma once

#include <kdl/treeidsolver_recursive_newton_euler.hpp>

#include <memory>
#include <string>
#include <vector>

namespace rebot_arm_gravity_compensation
{
class GravityModel
{
public:
  // Joint order is supplied by the caller. Include both movable gripper joints
  // so that their masses and current positions contribute to the arm torques.
  GravityModel(const std::string & urdf, const std::vector<std::string> & joint_names);
  GravityModel(const GravityModel &) = delete;
  GravityModel & operator=(const GravityModel &) = delete;
  const std::vector<double> & compute(const std::vector<double> & positions);

private:
  KDL::Tree tree_;
  std::unique_ptr<KDL::TreeIdSolver_RNE> solver_;
  KDL::JntArray q_, zero_, efforts_;
  std::vector<unsigned> kdl_indices_;
  std::vector<double> result_;
};
}  // namespace rebot_arm_gravity_compensation
