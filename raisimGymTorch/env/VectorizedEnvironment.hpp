//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#ifndef SRC_RAISIMGYMVECENV_HPP
#define SRC_RAISIMGYMVECENV_HPP

#include "RaisimGymEnv.hpp"
#include "omp.h"
#include "Yaml.hpp"
#include "Common.hpp"

namespace raisim {

int THREAD_COUNT;

template<class ChildEnvironment>
class VectorizedEnvironment {

 public:

  explicit VectorizedEnvironment(std::string resourceDir, std::string cfg, bool normalizeObservation=true)
      : resourceDir_(resourceDir), cfgString_(cfg), normalizeObservation_(normalizeObservation) {
    Yaml::Parse(cfg_, cfg);

    if(&cfg_["render"])
      render_ = cfg_["render"].template As<bool>();
    init();
  }

  ~VectorizedEnvironment() {
    for (auto *ptr: environments_)
      delete ptr;
  }

  const std::string& getResourceDir() const { return resourceDir_; }
  const std::string& getCfgString() const { return cfgString_; }

  void init() {
    THREAD_COUNT = cfg_["num_threads"].template As<int>();
    omp_set_num_threads(THREAD_COUNT);
    num_envs_ = cfg_["num_envs"].template As<int>();

    environments_.reserve(num_envs_);
    rewardInformation_.reserve(num_envs_);
    phaseInformation_.reserve(num_envs_);
    for (int i = 0; i < num_envs_; i++) {
      environments_.push_back(new ChildEnvironment(resourceDir_, cfg_, render_ && i == 0));
      environments_.back()->setSimulationTimeStep(cfg_["simulation_dt"].template As<double>());
      environments_.back()->setControlTimeStep(cfg_["control_dt"].template As<double>());
      rewardInformation_.push_back(environments_.back()->getRewards().getStdMap());
      phaseInformation_.push_back(environments_.back()->getJumpPhase());
    }

    for (int i = 0; i < num_envs_; i++) {
      // only the first environment is visualized
      environments_[i]->init();
      environments_[i]->reset();
    }

    obDim_ = environments_[0]->getObDim();
    actionDim_ = environments_[0]->getActionDim();
    asymObsDim_ = environments_[0]->getAsymObsDim();
    RSFATAL_IF(obDim_ == 0 || actionDim_ == 0, "Observation/Action dimension must be defined in the constructor of each environment!")

    /// ob scaling
    if (normalizeObservation_) {
      obNorm_.create(obDim_, num_envs_);
      vobNorm_.create(obDim_ + asymObsDim_, num_envs_);
    }
  }

  // resets all environments and returns observation
  void reset() {
    for (auto env: environments_)
      env->reset();
  }

  /*
  void observe(Eigen::Ref<EigenRowMajorMat> &ob, bool updateStatistics) {
#pragma omp parallel for schedule(auto)
    for (int i = 0; i < num_envs_; i++)
      environments_[i]->observe(ob.row(i));

    if (normalizeObservation_)
      obNorm_.updateAndNormalize(ob, updateStatistics);
  }
  */

  void step(Eigen::Ref<EigenRowMajorMat> &action,
            Eigen::Ref<EigenVec> &reward,
            Eigen::Ref<EigenBoolVec> &done) {
#pragma omp parallel for schedule(auto)
    for (int i = 0; i < num_envs_; i++)
      perAgentStep(i, action, reward, done);
  }

  void turnOnVisualization() { if(render_) environments_[0]->turnOnVisualization(); }
  void turnOffVisualization() { if(render_) environments_[0]->turnOffVisualization(); }
  void startRecordingVideo(const std::string& videoName) { if(render_) environments_[0]->startRecordingVideo(videoName); }
  void stopRecordingVideo() { if(render_) environments_[0]->stopRecordingVideo(); }
  void getObStatistics(Eigen::Ref<EigenVec> &mean, Eigen::Ref<EigenVec> &var, float &count) {
    obNorm_.getStatistics(mean, var, count); }
  void setObStatistics(Eigen::Ref<EigenVec> &mean, Eigen::Ref<EigenVec> &var, float count) {
    obNorm_.setStatistics(mean, var, count); }

  void setSeed(int seed) {
    int seed_inc = seed;

    #pragma omp parallel for schedule(auto)
    for(int i=0; i<num_envs_; i++)
      environments_[i]->setSeed(seed_inc++);
  }

  void close() {
    for (auto *env: environments_)
      env->close();
  }

  void isTerminalState(Eigen::Ref<EigenBoolVec>& terminalState) {
    for (int i = 0; i < num_envs_; i++) {
      float terminalReward;
      terminalState[i] = environments_[i]->isTerminalState(terminalReward);
    }
  }

  void setSimulationTimeStep(double dt) {
    for (auto *env: environments_)
      env->setSimulationTimeStep(dt);
  }

  void setControlTimeStep(double dt) {
    for (auto *env: environments_)
      env->setControlTimeStep(dt);
  }

  int getObDim() { return obDim_; }
  int getActionDim() { return actionDim_; }
  int getNumOfEnvs() { return num_envs_; }

  ////// optional methods //////
  int getAsymObsDim() { return asymObsDim_; }

  void observe(Eigen::Ref<EigenRowMajorMat> &ob,
               Eigen::Ref<EigenRowMajorMat> &valueOb,
               bool updateStatistics) {
#pragma omp parallel for schedule(auto)
    for (int i = 0; i < num_envs_; i++)
      environments_[i]->observe(ob.row(i), valueOb.row(i));

    if (normalizeObservation_) {
      obNorm_.updateAndNormalize(ob, updateStatistics);
      vobNorm_.updateAndNormalize(valueOb, updateStatistics);
    }
  }

  void getValueObStatistics(Eigen::Ref<EigenVec> &mean, Eigen::Ref<EigenVec> &var, float &count) {
    vobNorm_.getStatistics(mean, var, count); }

  void setValueObStatistics(Eigen::Ref<EigenVec> &mean, Eigen::Ref<EigenVec> &var, float count) {
    vobNorm_.setStatistics(mean, var, count); }

  void curriculumUpdate() {
    for (auto *env: environments_)
      env->curriculumUpdate();
  };

  const std::vector<std::map<std::string, float>>& getRewardInfo() { return rewardInformation_; }

  // [DEBUG] Per-env jump phase, captured at the same point in perAgentStep() as rewardInformation_
  // (right after step(), before any auto-reset) — so index i's entry always corresponds to the same
  // step whose reward breakdown is in rewardInformation_[i], never a post-reset next-episode phase.
  // Lets Python group/mask reward samples by phase across all envs during evaluate(), unlike
  // getJumpPhase() below which only ever reads environments_[0] (a single representative env).
  const std::vector<int>& getPhaseInfo() { return phaseInformation_; }
  // [/DEBUG]

  void setCurriculumFactor(const std::string& factorName, const double &factorValue) {
    for (auto *env: environments_)
      env->setCurriculumFactor(factorName, factorValue);
  }

  // [DEBUG] Buffers are inline static — env 0 is representative of all 200.
  std::map<std::string, double> getCurriculumStats() { return environments_[0]->getCurriculumStats(); }
  // [/DEBUG]

  void clearCurriculumBuffers()  { environments_[0]->clearCurriculumBuffers(); }
  void advanceCurriculumLimits() { environments_[0]->advanceCurriculumLimits(); }
  void setCurriculumLimits(double lim_h, double lim_px, double lim_nx, double lim_py, double lim_ny) {
    environments_[0]->setCurriculumLimits(lim_h, lim_px, lim_nx, lim_py, lim_ny);
  }

  std::pair<double, double> getJointStats() { return environments_[0]->getJointStats(); }
  std::vector<double> getPerJointStats() { return environments_[0]->getPerJointStats(); }
  std::vector<double> getPerJointStatsSigned() { return environments_[0]->getPerJointStatsSigned(); }
  std::vector<double> getSubstepPerJointStatsSigned() { return environments_[0]->getSubstepPerJointStatsSigned(); }
  std::vector<double> getBodyState() { return environments_[0]->getBodyState(); }
  std::vector<double> getJointAngles() { return environments_[0]->getJointAngles(); }
  std::vector<double> getLastJointAngles() { return environments_[0]->getLastJointAngles(); }
  double getVzRequired() { return environments_[0]->getVzRequired(); }
  double getMotorEmf() { return environments_[0]->getMotorEmf(); }
  void setFixedCommand(double h, double vx, double vy) { environments_[0]->setFixedCommand(h, vx, vy); }
  void setForcedStartPhase(int phase) { environments_[0]->setForcedStartPhase(phase); }
  int getJumpDoneReason() { return environments_[0]->getJumpDoneReason(); }
  int getJumpPhase() { return environments_[0]->getJumpPhase(); }
  std::string getContactDebugInfo() { return environments_[0]->getContactDebugInfo(); }
  std::string getLastTerminalBodyName() { return environments_[0]->getLastTerminalBodyName(); }

  int getLastJumpPhase() { return environments_[0]->getLastJumpPhase(); }
  std::pair<double, double> getLastJointStats() { return environments_[0]->getLastJointStats(); }
  std::vector<double> getLastPerJointStats() { return environments_[0]->getLastPerJointStats(); }
  std::vector<double> getLastPerJointStatsSigned() { return environments_[0]->getLastPerJointStatsSigned(); }
  std::vector<double> getLastSubstepPerJointStatsSigned() { return environments_[0]->getLastSubstepPerJointStatsSigned(); }
  std::vector<double> getLastBodyState() { return environments_[0]->getLastBodyState(); }
  std::string getLastContactDebugInfo() { return environments_[0]->getLastContactDebugInfo(); }

  // [TEST] tester.py support.
  // When false, perAgentStep() leaves a terminated env exactly as it is instead of silently
  // resetting it inside step() — the caller must call reset() explicitly once ready to continue.
  void setAutoReset(bool enabled) { autoReset_ = enabled; }
  void setDisableSuccessTerminal(bool disable) {
    for (auto *env: environments_) env->setDisableSuccessTerminal(disable);
  }
  void setDisableAutoJumpCommand(bool disable) {
    for (auto *env: environments_) env->setDisableAutoJumpCommand(disable);
  }
  int getLiveJumpDoneReason() { return environments_[0]->getLiveJumpDoneReason(); }
  void forceJumpPhase(int phase) { environments_[0]->forceJumpPhase(phase); }
  void setCommandLive(double h, double vx, double vy) { environments_[0]->setCommandLive(h, vx, vy); }

 private:

  inline void perAgentStep(int agentId,
                           Eigen::Ref<EigenRowMajorMat> &action,
                           Eigen::Ref<EigenVec> &reward,
                           Eigen::Ref<EigenBoolVec> &done) {
    reward[agentId] = environments_[agentId]->step(action.row(agentId));
    rewardInformation_[agentId] = environments_[agentId]->getRewards().getStdMap();
    phaseInformation_[agentId]  = environments_[agentId]->getJumpPhase();  // pre-reset — see getPhaseInfo()

    float terminalReward = 0;
    done[agentId] = environments_[agentId]->isTerminalState(terminalReward);

    if (done[agentId]) {
      if (autoReset_) environments_[agentId]->reset();
      reward[agentId] += terminalReward;
    }
  }

  std::vector<ChildEnvironment *> environments_;
  std::vector<std::map<std::string, float>> rewardInformation_;
  std::vector<int> phaseInformation_;  // [DEBUG] see getPhaseInfo()

  int num_envs_ = 1;
  int obDim_ = 0, actionDim_ = 0;
  bool recordVideo_=false, render_=false;
  bool autoReset_=true;  // [TEST] tester.py sets this false; see setAutoReset()
  std::string resourceDir_;
  Yaml::Node cfg_;
  std::string cfgString_;

  /// observation running mean
  bool normalizeObservation_ = true;
  ObservationNormalization obNorm_;

  /// optional: value observation running mean
  int asymObsDim_ = 0;
  ObservationNormalization vobNorm_;
};


class NormalDistribution {
 public:
  NormalDistribution() : normDist_(0.f, 1.f) {}

  float sample() { return normDist_(gen_); }
  void seed(int i) { gen_.seed(i); }

 private:
  std::normal_distribution<float> normDist_;
  static thread_local std::mt19937 gen_;
};
thread_local std::mt19937 raisim::NormalDistribution::gen_;


class NormalSampler {
 public:
  NormalSampler(int dim) {
    dim_ = dim;
    normal_.resize(THREAD_COUNT);
    seed(0);
  }

  void seed(int seed) {
    // this ensures that every thread gets a different seed
#pragma omp parallel for schedule(static, 1)
    for (int i = 0; i < THREAD_COUNT; i++)
      normal_[0].seed(i + seed);
  }

  inline void sample(Eigen::Ref<EigenRowMajorMat> &mean,
                     Eigen::Ref<EigenVec> &std,
                     Eigen::Ref<EigenRowMajorMat> &samples,
                     Eigen::Ref<EigenVec> &log_prob) {
    int agentNumber = log_prob.rows();

#pragma omp parallel for schedule(auto)
    for (int agentId = 0; agentId < agentNumber; agentId++) {
      log_prob(agentId) = 0;
      for (int i = 0; i < dim_; i++) {
        const float noise = normal_[omp_get_thread_num()].sample();
        samples(agentId, i) = mean(agentId, i) + noise * std(i);
        log_prob(agentId) -= noise * noise * 0.5 + std::log(std(i));
      }
      log_prob(agentId) -= float(dim_) * 0.9189385332f;
    }
  }
  int dim_;
  std::vector<NormalDistribution> normal_;
};

}

#endif //SRC_RAISIMGYMVECENV_HPP
