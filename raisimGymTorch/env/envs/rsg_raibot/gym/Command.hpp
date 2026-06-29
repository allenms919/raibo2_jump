// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef _RAISIM_GYM_TORCH_COMMAND_HPP
#define _RAISIM_GYM_TORCH_COMMAND_HPP

#include "Common.hpp"

namespace raisim {

struct Command {
  Command(double v) : value(v) {}
  double value;
  operator double() const { return value; }
  Command& operator= (const double& other) { value = other; return *this; }

  double startValue;
  double finalValue;
};

struct CommandLimit {
  static Command FORWARD;
  static Command BACKWARD;
  static Command LATERAL;
  static Command YAW_RATE;

  static void initializeFromConfigurationFile(const Yaml::Node& cfg) {
    std::vector<double> vec;
    vec = stringYamlWithCurriculumFlagToVector<double>(cfg["forward"].As<std::string>());
    FORWARD.startValue = vec[0];
    FORWARD.finalValue = vec.size() > 1 ? vec[1]: vec[0];
    vec = stringYamlWithCurriculumFlagToVector<double>(cfg["backward"].As<std::string>());
    BACKWARD.startValue = vec[0];
    BACKWARD.finalValue = vec.size() > 1 ? vec[1]: vec[0];
    vec = stringYamlWithCurriculumFlagToVector<double>(cfg["lateral"].As<std::string>());
    LATERAL.startValue = vec[0];
    LATERAL.finalValue = vec.size() > 1 ? vec[1]: vec[0];
    vec = stringYamlWithCurriculumFlagToVector<double>(cfg["yaw_rate"].As<std::string>());
    YAW_RATE.startValue = vec[0];
    YAW_RATE.finalValue = vec.size() > 1 ? vec[1]: vec[0];
  }
};

Command CommandLimit::FORWARD = 1.0;
Command CommandLimit::BACKWARD = 1.0;
Command CommandLimit::LATERAL = 1.0;
Command CommandLimit::YAW_RATE = 1.0;

} // namespace raisim

#endif //_RAISIM_GYM_TORCH_COMMAND_HPP
