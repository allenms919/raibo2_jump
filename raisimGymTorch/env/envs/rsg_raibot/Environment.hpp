// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef _RSG_RAIBOT_ENVIRONMENT_HPP
#define _RSG_RAIBOT_ENVIRONMENT_HPP

#include <cstdlib>
#include <set>
#include "../../RaisimGymEnv.hpp"
#include "raibotController.hpp"
#include "trainManager.hpp"
#include "util/RandomHeightMapGenerator.hpp"

namespace raisim {

class ENVIRONMENT : public RaisimGymEnv {

 public:

  explicit ENVIRONMENT(const std::string& resourceDir, const Yaml::Node& cfg, bool visualizable) :
      RaisimGymEnv(resourceDir, cfg), visualizable_(visualizable) {

    /// set time
    READ_YAML(double, simulation_dt_, cfg["simulation_dt"])
    READ_YAML(double, control_dt_, cfg["control_dt"])
    simulation_per_control_ = int(control_dt_ / simulation_dt_ + 1e-10);

    /// create world
    world_ = std::make_unique<raisim::World>();
    world_->setTimeStep(simulation_dt_);

    /// create objects
    auto* robot = world_->addArticulatedSystem(resourceDir + "/raibo2/urdf/raibo2.urdf");
    robot->setName("robot");
    // MOR torque-command architecture (2026-08-10): this call is actually moot — raibotController::
    // create() (below) calls setPdGains(), which unconditionally forces PD_PLUS_FEEDFORWARD_TORQUE
    // as a side effect regardless of what's set here, then immediately overrides it back to
    // FORCE_AND_TORQUE (see that function's comment for why). Stated as FORCE_AND_TORQUE here too,
    // matching the real intended final mode, purely so this line doesn't read misleadingly.
    robot->setControlMode(raisim::ControlMode::FORCE_AND_TORQUE);

    /// create terrain
    bool heightMapEnabled;
    READ_YAML(bool, heightMapEnabled, cfg["flags"]["terrain_shape_rand"])
    if (heightMapEnabled) {
      heightMap_ = terrainGenerator_.generateTerrain(world_.get(),
                                                     RandomHeightMapGenerator::GroundType::FLAT,
                                                     manager_.gen_, manager_.uniDist_);
    } else {
      world_->addGround(0.0);
      heightMap_ = nullptr;
    }

    /// config training core
    rewards_.initializeFromConfigurationFile(cfg["reward"]);
    curriculums_.initializeFromConfigurationFile(cfg["curriculum"]);
    CommandLimit::initializeFromConfigurationFile(cfg["command_limit"]);

    /// visualize if it is the first environment
    if (visualizable_) {
      int port; READ_YAML(int, port, cfg["server_port"])
      server_ = std::make_unique<raisim::RaisimServer>(world_.get());
      server_->launchServer(port);
      server_->focusOn(robot);

      bool visualizeHeightRuler;
      READ_YAML(bool, visualizeHeightRuler, cfg["flags"]["visualize_height_ruler"])
      if (visualizeHeightRuler) addHeightRuler();
    }

    /// create controller and train manager
    controller_.create(world_.get());
    manager_.create(world_.get(), server_.get(),
                    &controller_, &rewards_, &curriculums_, &terrainGenerator_, cfg, control_dt_);
    // Wired after create() so motor_ actually exists — see raibotController::setMotorModel()'s
    // own comment for why advance() needs this (the action-level clip, 2026-08-11).
    controller_.setMotorModel(manager_.getMotorModel());
    manager_.reset_env(world_.get(), heightMap_);
    READ_YAML(bool, historyInput_, cfg["flags"]["observation_history_input"])

    obDim_ = historyInput_ ? controller_.getHistoryDim() : controller_.getObDim();
    actionDim_ = controller_.getActionDim();
  }

  void init() final {}

  void reset() final {
    world_->setWorldTime(0.0);
    manager_.reset_env(world_.get(), heightMap_);
    Eigen::Vector3f command = manager_.reset_cmd();
    controller_.reset(world_.get());
    controller_.setCommand(command);
    updateInputs();
  }

  float step(Eigen::Ref<EigenVec> action) final {
    manager_.beforeStep(world_.get());

    world_->setTimeStep(manager_.randomizeSimulationDt());
    int t_act = manager_.randomizeActionDelay();
    t_act = t_act >= simulation_per_control_ ? simulation_per_control_ - 1 : t_act;

    float terminalReward = 0;
    for (int i = 0; i < simulation_per_control_; i++) {
      if (std::abs(terminalReward) > 1e-3) continue;
      if (server_) server_->lockVisualizationServerMutex();

      if (i == t_act) {
        controller_.advance(world_.get(), action);
        manager_.atAction();
      }

      manager_.simulate();
      world_->integrate();
      manager_.accumulateSim(world_.get(), heightMap_);
      isTerminalState(terminalReward);

      if (server_) server_->unlockVisualizationServerMutex();
    }
    manager_.afterStep(world_.get(), heightMap_);

    manager_.updateReward();
    updateInputs();

    return (float)manager_.getReward();
  }

  void updateInputs() {
    controller_.setMaxHeight(manager_.getMaxHeight());
    controller_.setJumpToggle(manager_.getJumpToggle());
    controller_.updateObservation(world_.get());
    manager_.updateAsymObservation(heightMap_);
  }

  // Builds the actor obs: historyInput_=true stacks the noised 42-dim state across history frames;
  // historyInput_=false noises just the state portion of the flat cmd(4)+state(42) fallback vector.
  Eigen::VectorXf buildActorObs() {
    if (historyInput_) {
      controller_.updateHistory(manager_.randomizeState(controller_.getState()).cast<float>());
      return controller_.getHistory();
    }
    Eigen::VectorXd flat = controller_.getObservation();  // cmd(4) + state(42)
    flat.tail(raibotController::STATE_DIM) = manager_.randomizeState(flat.tail(raibotController::STATE_DIM));
    return flat.cast<float>();
  }

  void observe(Eigen::Ref<EigenVec> ob) final {
    ob = buildActorObs();
  }

  void observe(Eigen::Ref<EigenVec> ob, Eigen::Ref<EigenVec> valueOb) final {
    ob = buildActorObs();
    valueOb.head(obDim_) = ob;
    valueOb.tail(manager_.getAsymObsDim()) = manager_.getAsymObservation().cast<float>();  // critic-only privileged obs
  }

  bool isTerminalState(float &terminalReward) final {
    return manager_.isTerminalState(terminalReward, heightMap_);
  }

  void curriculumUpdate() final {
    curriculums_.update();
    manager_.curriculumUpdate();
  };

  // [DEBUG] Exposes CommandCurriculum stats upward to VectorizedEnvironment → Python.
  std::map<std::string, double> getCurriculumStats() const { return manager_.getCurriculumStats(); }
  // [/DEBUG]

  void clearCurriculumBuffers()  { manager_.clearCurriculumBuffers(); }
  void advanceCurriculumLimits() { manager_.advanceCurriculumLimits(); }
  void setCurriculumLimits(double lim_h, double lim_px, double lim_nx, double lim_py, double lim_ny) {
    manager_.setCurriculumLimits(lim_h, lim_px, lim_nx, lim_py, lim_ny);
  }

  std::pair<double, double> getJointStats() const { return manager_.getJointStats(); }
  std::vector<double> getPerJointStats() const { return manager_.getPerJointStats(); }
  std::vector<double> getPerJointStatsSigned() const { return manager_.getPerJointStatsSigned(); }
  std::vector<double> getSubstepPerJointStatsSigned() const { return manager_.getSubstepPerJointStatsSigned(); }
  std::vector<double> getBodyState() const { return manager_.getBodyState(); }
  std::vector<double> getJointAngles() const { return manager_.getJointAngles(); }
  std::vector<double> getLastJointAngles() const { return manager_.getLastJointAngles(); }
  double getVzRequired() const { return manager_.getVzRequired(); }
  double getMotorEmf() const { return manager_.getMotorEmf(); }
  void setFixedCommand(double h, double vx, double vy) { manager_.setFixedCommand(h, vx, vy); }
  void setForcedStartPhase(int phase) { manager_.setForcedStartPhase(phase); }
  int getJumpDoneReason() const { return manager_.getJumpDoneReason(); }
  int getJumpPhase() const { return manager_.getJumpPhase(); }
  std::string getContactDebugInfo() const { return manager_.getContactDebugInfo(); }
  std::string getLastTerminalBodyName() const { return manager_.getLastTerminalBodyName(); }

  int getLastJumpPhase() const { return manager_.getLastJumpPhase(); }
  std::pair<double, double> getLastJointStats() const { return manager_.getLastJointStats(); }
  std::vector<double> getLastPerJointStats() const { return manager_.getLastPerJointStats(); }
  std::vector<double> getLastPerJointStatsSigned() const { return manager_.getLastPerJointStatsSigned(); }
  std::vector<double> getLastSubstepPerJointStatsSigned() const { return manager_.getLastSubstepPerJointStatsSigned(); }
  std::vector<double> getLastBodyState() const { return manager_.getLastBodyState(); }
  std::string getLastContactDebugInfo() const { return manager_.getLastContactDebugInfo(); }

  // [TEST] tester.py support — see trainManager::setDisableSuccessTerminal/forceJumpPhase.
  void setDisableSuccessTerminal(bool disable) { manager_.setDisableSuccessTerminal(disable); }
  void setDisableAutoJumpCommand(bool disable) { manager_.setDisableAutoJumpCommand(disable); }
  int getLiveJumpDoneReason() const { return manager_.getLiveJumpDoneReason(); }
  void forceJumpPhase(int phase) {
    manager_.forceJumpPhase(phase);
  }

  // [TEST] tester.py support (07-30) — see trainManager::setCommandLive(). Mirrors reset()'s
  // reset_cmd()+controller_.setCommand() pairing so vx/vy reach the actor immediately; kMaxHeight_
  // (height command) is picked up automatically by the next updateInputs() call, no extra step needed.
  void setCommandLive(double h, double vx, double vy) {
    Eigen::Vector3f command = manager_.setCommandLive(h, vx, vy);
    controller_.setCommand(command);
  }

  void setSeed(int seed) final {
    manager_.setSeed(seed);
    terrainGenerator_.setSeed(seed);
  }

  void setCurriculumFactor(const std::string& name, const double &factor) final {
    curriculums_[name] = factor;
    manager_.curriculumUpdate();
  }

  raibotController* getController() { return &controller_; }

  int getAsymObsDim() final { return manager_.getAsymObsDim(); }

 private:
  // World-fixed height reference for video review (e.g. showing a mentor the actual jump height):
  // a vertical rod at (kRulerX, kRulerY, 0) with tick marks sticking out in +x, every 0.1m up to
  // kRulerMaxHeight_, every 0.5m ("major") drawn longer/red rather than short/gray. No text is
  // possible here — RaisimServer's visual API (addVisualBox/Cylinder/...) has no label/text
  // primitive — so height is read by counting major ticks, same as a real ruler.
  void addHeightRuler() {
    constexpr double kRulerX          = -1.0;
    constexpr double kRulerY          = -1.0;
    constexpr double kRulerMaxHeight_ = 2.0;
    constexpr double kMinorSpacing    = 0.1;
    constexpr int    kMajorEvery      = 5;      // every 5th minor tick (0.5m) is major
    constexpr double kMinorTickLen    = 0.08;
    constexpr double kMajorTickLen    = 0.2;

    auto *rod = server_->addVisualCylinder("height_ruler_rod", 0.01, kRulerMaxHeight_,
                                            0.2, 0.2, 0.2, 1.0);
    rod->setPosition(kRulerX, kRulerY, kRulerMaxHeight_ / 2.0);

    int nTicks = static_cast<int>(kRulerMaxHeight_ / kMinorSpacing + 1e-6);
    for (int i = 0; i <= nTicks; ++i) {
      double h = i * kMinorSpacing;
      bool isMajor = (i % kMajorEvery == 0);
      double tickLen = isMajor ? kMajorTickLen : kMinorTickLen;
      auto *tick = isMajor
          ? server_->addVisualBox("height_ruler_tick_" + std::to_string(i),
                                   tickLen, 0.01, 0.01, 1.0, 0.0, 0.0, 1.0)
          : server_->addVisualBox("height_ruler_tick_" + std::to_string(i),
                                   tickLen, 0.01, 0.01, 0.5, 0.5, 0.5, 1.0);
      tick->setPosition(kRulerX + tickLen / 2.0, kRulerY, h);
    }
  }


  int simulation_per_control_ = 1;
  bool visualizable_ = false;
  bool historyInput_ = false;

  RandomHeightMapGenerator terrainGenerator_;
  raisim::HeightMap *heightMap_;

  raibotController controller_;
  trainManager manager_;
  Curriculum curriculums_;
};

} // namespace raisim

#endif //_RSG_RAIBOT_ENVIRONMENT_HPP
