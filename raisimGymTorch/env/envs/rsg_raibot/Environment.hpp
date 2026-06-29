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
    robot->setControlMode(raisim::ControlMode::PD_PLUS_FEEDFORWARD_TORQUE);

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
    }

    /// create controller and train manager
    controller_.create(world_.get());
    manager_.create(world_.get(), server_.get(),
                    &controller_, &rewards_, &curriculums_, &terrainGenerator_, cfg, control_dt_);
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
    controller_.setJumpPhase(manager_.getJumpPhase());
    controller_.setMaxHeight(manager_.getMaxHeight());
    controller_.setBodyLinVelWorld(manager_.getBodyLinVelWorld());
    controller_.setBodyHeightAboveGround(manager_.getBodyHeightAboveGround());
    controller_.setFootGRF(manager_.getFootGRF());
    controller_.updateObservation(world_.get());
    manager_.updateAsymObservation(heightMap_);
  }

  void observe(Eigen::Ref<EigenVec> ob) final {
    if (historyInput_) {
      controller_.updateHistory(
          manager_.randomizeObservation(controller_.getObservation()).cast<float>());
      ob = controller_.getHistory();
    } else {
      ob = manager_.randomizeObservation(controller_.getObservation()).cast<float>();
    }
  }

  void observe(Eigen::Ref<EigenVec> ob, Eigen::Ref<EigenVec> valueOb) final {
    if (historyInput_) {
      RSFATAL("Not implemented")
    } else {
      ob = manager_.randomizeObservation(controller_.getObservation()).cast<float>();
      valueOb = controller_.getObservation().cast<float>();  // asymObsDim_=0; critic sees actor obs
    }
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
  void setFixedCommand(double h, double vx, double vy) { manager_.setFixedCommand(h, vx, vy); }
  int getJumpDoneReason() const { return manager_.getJumpDoneReason(); }
  std::string getContactDebugInfo() const { return manager_.getContactDebugInfo(); }
  std::string getLastTerminalBodyName() const { return manager_.getLastTerminalBodyName(); }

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
