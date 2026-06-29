// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef _RAIBO_GYM_TORCH_CURRICULUM_HPP
#define _RAIBO_GYM_TORCH_CURRICULUM_HPP

#include "Common.hpp"

namespace raisim {

struct CurriculumElement {
  int start = 0;
  double factor = 1;
  double pow = 0;
};

class Curriculum {
 public:
  Curriculum(const std::initializer_list<std::string> names) {
    for (auto &name : names)
      curriculums_[name] = CurriculumElement();
  }
  
  Curriculum() = default;

  void initializeFromConfigurationFile(const Yaml::Node& cfg) {
    for(auto cur = cfg.Begin(); cur != cfg.End(); cur++) {
      curriculums_[(*cur).first] = CurriculumElement();
      RSFATAL_IF((*cur).second.IsNone(),
                 "Node " + (*cur).first + " or its coefficient doesn't exist")
      std::vector<double> vec = stringYamlToVector((*cur).second.As<std::string>());
      curriculums_[(*cur).first].start = static_cast<int>(vec[0]);
      curriculums_[(*cur).first].factor = vec[1];
      curriculums_[(*cur).first].pow = vec[2];
    }
  }

  double& operator [] (const std::string& name) {
    RSWARN_IF(curriculums_.find(name) == curriculums_.end(),
              "Detected un-configured curriculum factor '" + name + "'. This will be set to 1.0 (curriculum disabled)")
    return curriculums_[name].factor;
  }

  void update() {
    ++iteration_;
    for (auto& [curriculumType, curriculum]: curriculums_) {
      if (iteration_ > curriculum.start)
        curriculum.factor = std::pow(curriculum.factor, curriculum.pow);
    }
  }

 private:
  int iteration_ = 0;
  std::map<std::string, CurriculumElement> curriculums_;
};

} // namespace raisim

#endif //_RAIBO_GYM_TORCH_CURRICULUM_HPP
