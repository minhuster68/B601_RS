#include "rebot_arm_gravity_compensation/gravity_model.hpp"

#include <kdl_parser/kdl_parser.hpp>

#include <cmath>
#include <map>
#include <stdexcept>

namespace rebot_arm_gravity_compensation
{
GravityModel::GravityModel(const std::string & urdf, const std::vector<std::string> & joint_names)
{
  if (!kdl_parser::treeFromString(urdf, tree_) || tree_.getNrOfJoints() == 0) {
    throw std::invalid_argument("Cannot build gravity model from URDF");
  }
  std::map<std::string, unsigned> indices;
  for (const auto & entry : tree_.getSegments()) {
    const auto & joint = GetTreeElementSegment(entry.second).getJoint();
    if (joint.getType() != KDL::Joint::Fixed) {
      indices.emplace(joint.getName(), GetTreeElementQNr(entry.second));
    }
  }
  for (const auto & name : joint_names) {
    const auto found = indices.find(name);
    if (found == indices.end()) {
      throw std::invalid_argument("Gravity model joint is missing or duplicated: " + name);
    }
    kdl_indices_.push_back(found->second);
    indices.erase(found);
  }
  if (!indices.empty()) {
    throw std::invalid_argument("Gravity model needs a position for joint " + indices.begin()->first);
  }
  const auto count = tree_.getNrOfJoints();
  q_.resize(count);
  zero_.resize(count);
  efforts_.resize(count);
  KDL::SetToZero(zero_);
  result_.resize(joint_names.size());
  solver_ = std::make_unique<KDL::TreeIdSolver_RNE>(tree_, KDL::Vector(0., 0., -9.81));
}

const std::vector<double> & GravityModel::compute(const std::vector<double> & positions)
{
  if (positions.size() != kdl_indices_.size()) {
    throw std::invalid_argument("Wrong number of joint positions for gravity model");
  }
  for (std::size_t i = 0; i < positions.size(); ++i) {
    if (!std::isfinite(positions[i])) {throw std::invalid_argument("Non-finite gravity model position");}
    q_(kdl_indices_[i]) = positions[i];
  }
  // Static inverse dynamics g(q) = RNEA(q, 0, 0), with no external wrench.
  if (solver_->CartToJnt(q_, zero_, zero_, {}, efforts_) != KDL::SolverI::E_NOERROR) {
    throw std::runtime_error("URDF gravity calculation failed");
  }
  for (std::size_t i = 0; i < positions.size(); ++i) {
    result_[i] = efforts_(kdl_indices_[i]);
    if (!std::isfinite(result_[i])) {throw std::runtime_error("Non-finite gravity model effort");}
  }
  return result_;
}
}  // namespace rebot_arm_gravity_compensation
