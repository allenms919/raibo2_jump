//
// Created by jemin on 20. 9. 22..
//

#ifndef _RAISIM_GYM_TORCH_RAISIMGYMTORCH_ENV_REWARD_HPP_
#define _RAISIM_GYM_TORCH_RAISIMGYMTORCH_ENV_REWARD_HPP_

#include <initializer_list>
#include <string>
#include <map>
#include "Yaml.hpp"
#include <functional>
#include "Common.hpp"


namespace raisim {

struct RewardElement {
  float coefficient;
  float reward;
  float integral;
};

struct RewardCurriculumElement {
  float startCoefficient;
  float endCoefficient;
};

class Reward {
 public:
  Reward (std::initializer_list<std::string> names)
  : kernel_(defaultKernelFn) {
    for(auto& nm: names)
      rewards_[nm] = raisim::RewardElement();
  }

  Reward () : kernel_(defaultKernelFn) {}

  void initializeFromConfigurationFile(const Yaml::Node& cfg) {
    for(auto rw = cfg.Begin(); rw != cfg.End(); rw++) {
      rewards_[(*rw).first] = raisim::RewardElement();
      RSFATAL_IF((*rw).second.IsNone(),
                 "Node " + (*rw).first + " or its coefficient doesn't exist");
      auto str = (*rw).second.As<std::string>();
      std::vector<float> vec = stringYamlWithCurriculumFlagToVector<float>(str);
      if (vec.size() == 1) {
        rewards_[(*rw).first].coefficient = vec[0];
      } else if (vec.size() == 2) {
        rewardCurriculums_[(*rw).first] = raisim::RewardCurriculumElement();
        rewardCurriculums_[(*rw).first].startCoefficient = vec[0];
        rewardCurriculums_[(*rw).first].endCoefficient = vec[1];
        rewards_[(*rw).first].coefficient = rewardCurriculums_[(*rw).first].startCoefficient;
      } else {
        RSFATAL("Invalid reward configuration: " + str)
      }
    }
  }

  const float& operator [] (const std::string& name) {
    return rewards_[name].reward;
  }

  void record (const std::string& name, float reward, bool accumulate=false) {
    RSFATAL_IF(rewards_.find(name) == rewards_.end(), name<<" was not found in the configuration file")
    RSISNAN_MSG(reward, name<<" is nan")

    if(!accumulate)
      rewards_[name].reward = 0.f;
    rewards_[name].reward += reward * rewards_[name].coefficient;
    rewards_[name].integral += rewards_[name].reward;
  }

  void record (const std::string& name, double reward, bool accumulate=false) {
    record(name, static_cast<float>(reward), accumulate);
  }

  float sum() {
    return kernel_(rewards_);
  }

  void applyCurriculum(const std::string &name, const double &factor) {
    RSFATAL_IF(rewardCurriculums_.find(name) == rewardCurriculums_.end(),
               name<<" was not found in the curriculum configuration")
    rewards_[name].coefficient =
        static_cast<float>(factor) * (rewardCurriculums_[name].endCoefficient -
        rewardCurriculums_[name].startCoefficient) +
        rewardCurriculums_[name].startCoefficient;
  }

  void setZero() {
    for(auto& rw: rewards_)
      rw.second.reward = 0.f;
  }

  void reset() {
    for(auto& rw: rewards_) {
      rw.second.integral = 0.f;
      rw.second.reward = 0.f;
    }
  }

  const std::map<std::string, float>& getStdMapOfRewardIntegral() {
    for(auto& rw: rewards_)
      costSum_[rw.first] = rw.second.integral;

    return costSum_;
  }

  const std::map<std::string, float>& getStdMap() {
    for(auto& rw: rewards_)
      rewardMap_[rw.first] = rw.second.reward;
    rewardMap_["reward_sum"] = sum();

    return rewardMap_;
  }

  void setKernelFn(const std::function<float(
      const std::map<std::string, raisim::RewardElement>& rw)> &fn) {
    kernel_ = fn;
  }

 private:
  std::map<std::string, raisim::RewardElement> rewards_;
  std::map<std::string, raisim::RewardCurriculumElement> rewardCurriculums_;
  std::map<std::string, float> costSum_;
  std::map<std::string, float> rewardMap_;
  std::function<float(const std::map<std::string, raisim::RewardElement>& rw)> kernel_;

  static float defaultKernelFn(
      const std::map<std::string, raisim::RewardElement>& rewards) {
    float sum = 0.f;
    for(auto& rw: rewards)
      sum += rw.second.reward;

    return sum;
  }
};

}  // namespace raisim

#endif //_RAISIM_GYM_TORCH_RAISIMGYMTORCH_ENV_REWARD_HPP_
