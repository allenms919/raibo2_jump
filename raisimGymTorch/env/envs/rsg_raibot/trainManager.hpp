// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef RSG_RAIBOT__TRAIN_MANAGER_HPP_
#define RSG_RAIBOT__TRAIN_MANAGER_HPP_

#include <bitset>
#include "util/RandomHeightMapGenerator.hpp"
#include "util/miscellaneousSampler.hpp"
#include "Reward.hpp"
#include "gym/Curriculum.hpp"
#include "gym/Command.hpp"
#include "robot/robotParameter.hpp"
#include "commandCurriculum.hpp"

using namespace robot::raibo2;

namespace raisim
{

class trainManager {

 public:

  trainManager()
  : normDist_(0, 1),
    uniDist_(-1, 1),
    simDtUniDist_(-0.0005, 0.0005),
    actDelayPoiDist_(1) {}

  bool create(raisim::World *world,
              raisim::RaisimServer *server,
              raibotController *const controller,
              raisim::Reward *const reward,
              raisim::Curriculum *const curriculum,
              RandomHeightMapGenerator *const terrainGenerator,
              const Yaml::Node& cfg,
              const double& control_dt) {
    robot_ = reinterpret_cast<raisim::ArticulatedSystem*>(world->getObject("robot"));

    control_dt_ = control_dt;
    simulation_dt_ = world->getTimeStep();
    groundHeight_ = 0.;

    gcDim_ = robot_->getGeneralizedCoordinateDim();
    gvDim_ = robot_->getDOF();
    nJoints_ = gvDim_ - 6;

    controller->getInitState(gc_init_, gv_init_);
    gc_crouch_ = gc_init_;
    gc_crouch_.tail(nJoints_) << 0.0,  0.9599, -1.9199,   // LF: HAA=0, HFE=55°, KFE=-110°
                                  0.0,  0.9599, -1.9199,   // RF
                                  0.0,  0.9599, -1.9199,   // LH
                                  0.0,  0.9599, -1.9199;   // RH
    defaultPGain_.resize(gvDim_);
    defaultDGain_.resize(gvDim_);
    defaultPGain_ = controller->getJointPGain();
    defaultDGain_ = controller->getJointDGain();

    command_.setZero();
    gc_.setZero(gcDim_);
    gv_.setZero(gvDim_);
    gf_.setZero(gvDim_);
    bodyLinearVel_.setZero();
    bodyAngularVel_.setZero();
    jointPGain_.setZero(gvDim_);
    jointDGain_.setZero(gvDim_);
    pTarget_.setZero(gcDim_);
    vTarget_.setZero(gvDim_);
    jointPGain_ = defaultPGain_;
    jointDGain_ = defaultDGain_;

    estDim_ = controller->getEstDim();
    asymObsDim_ = 0;  // all privileged obs moved to actor obs [50:58]; critic sees actor obs only
    estTarget_.setZero(estDim_);
    asymObservation_.setZero(asymObsDim_);

    c_f_ = world->getMaterialPairProperties("default", "default").c_f;
    jointLimit_ = robot_->getJointLimits();
    footIndices_.push_back(robot_->getBodyIdx("LF_SHANK"));
    footIndices_.push_back(robot_->getBodyIdx("RF_SHANK"));
    footIndices_.push_back(robot_->getBodyIdx("LH_SHANK"));
    footIndices_.push_back(robot_->getBodyIdx("RH_SHANK"));
    footFrameIndices_.push_back(robot_->getFrameIdxByName("LF_S2F"));
    footFrameIndices_.push_back(robot_->getFrameIdxByName("RF_S2F"));
    footFrameIndices_.push_back(robot_->getFrameIdxByName("LH_S2F"));
    footFrameIndices_.push_back(robot_->getFrameIdxByName("RH_S2F"));
    footMaterials_ = {"LF_FOOT_MATERIAL", "RF_FOOT_MATERIAL", "LH_FOOT_MATERIAL", "RH_FOOT_MATERIAL"};
    for (int i = 0; i < footIndices_.size(); ++i) {
      footColBodyIndices_.push_back(4 * (i + 1));   // XX_FOOT
    }
    footPosCur_.resize(4);
    footVelCur_.resize(4);
    contactStateCur_.resize(4);

    airTime_.setZero();
    stanceTime_.setZero();
    airTimeScore_ = 0.;
    footGRF_.setZero();

    preJointVel_.setZero(nJoints_);
    nominalJointPosWeight_.setConstant(nJoints_, 1.);

    pTargetSequence_.resize(3);
    for (int i = 0; i < pTargetSequence_.size(); ++i) {
      pTargetSequence_[i] = gc_init_.tail(nJoints_);
    }

    num_accum_ = 0;
    footSlippage_ = 0.;
    footClearance_ = 0.;
    haaJointNominalScore_ = 0.;

    footCollisionOffset_.resize(footIndices_.size());
    footCollisionShape_.resize(footIndices_.size());
    for (int i = 0; i < footIndices_.size(); ++i) {
      footCollisionOffset_[i] = {0., 0., -SHANK_LENGTH};
      footCollisionShape_[i][0] = FOOT_RADIUS;
    }

    jointFriction_.setZero(nJoints_);
    frictionTorques_.setZero(gvDim_);
    saturationFeedForward_.setZero(gvDim_);
    torqueFeedForward_.setZero(gvDim_);

    rewards_ = reward;
    rewards_->setKernelFn(rewardKernelFunction);
    curriculums_ = curriculum;
    for(auto flag = cfg["flags"].Begin(); flag != cfg["flags"].End(); flag++) {
      envFlags_[(*flag).first] = (*flag).second.As<bool>();
    }
    jumpMode_ = envFlags_.count("jump_mode") && envFlags_["jump_mode"];

    commandCurriculum_.init(cfg["command"]);

    terrainGenerator_ = terrainGenerator;
    terrainResetClk_ = 0;
    READ_YAML(int, terrainResetClkMax_, cfg["terrain_reset_n"])
    READ_YAML(double, max_time_, cfg["max_time"])

    if (envFlags_["base_inertia_rand"]) {
      defaultTorso_.mass = robot_->getLink("TORSO").getWeight();
      defaultTorso_.com = robot_->getLink("TORSO").getComPositionInParentFrame();
      defaultTorso_.inertia = robot_->getLink("TORSO").getInertia();
      Eigen::EigenSolver<Eigen::Matrix3d> eigenSolver(defaultTorso_.inertia.e());
      defaultTorso_.principalInertia = eigenSolver.eigenvalues().real();
      defaultTorso_.principalAxis = eigenSolver.eigenvectors().real();
    }

    std::vector<std::pair<double, int>> scanConfig = {{0.05, 6}, {0.1, 8}, {0.15, 10}};
    int numTotalScanDots = 0;
    for (auto &config: scanConfig) { numTotalScanDots += config.second; }
    scanPositions_.setZero(numTotalScanDots, 2);
    int idx = 0;
    for (auto &[scanDistance, numScanDots]: scanConfig) {
      for (int i = 0; i < numScanDots; ++i) {
        scanPositions_.row(idx++) << scanDistance * cos(2. * M_PI * i / numScanDots),
            scanDistance * sin(2. * M_PI * i / numScanDots);
      }
    }
    heightScan_.resize(footIndices_.size());
    for (int i = 0; i < footIndices_.size(); ++i) {
      heightScan_[i].setZero(numTotalScanDots);
    }

    if (envFlags_["visualize_height_scan"] && server) {
      scanDotVisuals_.resize(footIndices_.size());
      for (int i = 0; i < footIndices_.size(); ++i) {
        for (int j = 0; j < numTotalScanDots; ++j) {
          scanDotVisuals_[i].push_back(server->addVisualSphere("scan_" + std::to_string(i) + "_" + std::to_string(j),
                                                               0.01, 1, 0, 0));
        }
      }
    }

    return true;
  }

  bool reset_env(raisim::World *world, raisim::HeightMap* &heightMap) {

    if (jumpDoneReason_ == 0 && episodeTimer_ >= max_time_ - 0.5 * control_dt_)
      jumpDoneReason_ = 3;  // timeout: episode ran full duration without success or fall

    lastJumpDoneReason_    = jumpDoneReason_;    // save before clear — readable by debug.py after auto-reset
    lastTerminalBodyName_  = terminalBodyName_;  // save before clear
    terminalBodyName_      = "";

    if (jumpDoneReason_ != 0)
      commandCurriculum_.recordEpisodeDone(jumpDoneReason_ == 1, maxBodyHeightAchieved_);

    airTime_.setZero();
    stanceTime_.setZero();

    jumpPhase_                   = 1;  // skip prep phase — episode starts directly in push
    phaseTimer_                  = 0.0;
    episodeTimer_                = 0.0;
    prepReadyDuration_           = 0.0;
    flightPersistDuration_       = 0.0;
    maxBodyHeightAchieved_       = 0.0;
    prevBodyLinVelZ_             = 0.0;
    landingStableDuration_       = 0.0;
    successTerminal_             = false;
    jumpDoneReason_              = 0;

    gc_ = gc_crouch_;  // start each episode in crouch pose, not nominal standing
    gv_ = gv_init_;
    pTarget_.tail(nJoints_) = gc_.tail(nJoints_);

    footInContact_.clear();
    suddenSlipOccurrence_.reset();

    if (envFlags_["initial_state_rand"]) {
      /// randomize initial state
      raisim::Mat<3, 3> rotMat;
      raisim::Mat<3, 3> yawRot;
      raisim::Mat<3, 3> pitchRollMat;
      raisim::Vec<4> quaternion;
      raisim::Vec<3> axis = {normDist_(gen_), normDist_(gen_), normDist_(gen_)};
      axis /= axis.norm();
      raisim::angleAxisToRotMat(axis, normDist_(gen_) * 0.2, pitchRollMat);
      raisim::angleAxisToRotMat({0, 0, 1}, uniDist_(gen_) * 2. * M_PI, yawRot);
      rotMat = pitchRollMat * yawRot;
      raisim::rotMatToQuat(rotMat, quaternion);

      gc_.head(2).setZero();
      gc_.segment(3, 4) = quaternion.e();
      for (int i = 0; i < nJoints_; ++i) {
        while (true) {
          gc_[i + 7] = gc_init_[i + 7] + 0.3 * normDist_(gen_);
          if (gc_[i + 7] > jointLimit_[i + 6][0] && gc_[i + 7] < jointLimit_[i + 6][1])
            break;
        }
      }

      /// randomize initial velocity — DISABLED (0330): jump training uses position rand only
      // raisim::Vec<3> bodyLinearVelInWorld;
      // bodyLinearVel_[0] = 0.6 * normDist_(gen_) * curriculums_->operator[]("state");
      // bodyLinearVel_[1] = 0.6 * normDist_(gen_) * curriculums_->operator[]("state");
      // bodyLinearVel_[2] = 0.3 * normDist_(gen_) * curriculums_->operator[]("state");
      // raisim::matvecmul(rotMat, bodyLinearVel_, bodyLinearVelInWorld);

      // raisim::Vec<3> bodyAngularVelInWorld;
      // for (int i = 0; i < 3; ++i) {
      //   bodyAngularVel_[i] = 0.4 * normDist_(gen_) * curriculums_->operator[]("state");
      // }
      // raisim::matvecmul(rotMat, bodyAngularVel_, bodyAngularVelInWorld);

      // gv_.head(3) = bodyLinearVelInWorld.e();
      // gv_.segment(3, 3) = bodyAngularVelInWorld.e();
      // for (int i = 0; i < nJoints_; ++i) {
      //   gv_[i + 6] = 3.0 * normDist_(gen_) * curriculums_->operator[]("state");
      // }

      /// randomize positional target (first observation)
      pTarget_.tail(nJoints_) = gc_.tail(nJoints_);
      for (int i = 0; i < nJoints_; ++i) {
        pTarget_.tail(nJoints_)(i) += 0.01 * normDist_(gen_);
      }
    }

    /// apply initial state
    robot_->setState(gc_, gv_);
    robot_->setPdTarget(pTarget_, vTarget_);
    gf_ = robot_->getGeneralizedForce().e();

    /// terrain friction randomization
    groundMaterial_ = heightMap ? heightMap->getCollisionObject()->material : "default";
    if (envFlags_["terrain_friction_rand"]) {
      c_f_ = uniformSamplerUnderCurriculum(0.8, {0.4, 1.2}, curriculums_->operator[]("near_zero_start"));
      world->setDefaultMaterial(c_f_, 0.0, 0.01);
      for (auto &footMaterial : footMaterials_) {
        world->setMaterialPairProp(footMaterial, groundMaterial_, c_f_, 0.0, 0.01);
      }
    }

    /// terrain randomization with height map
    if (envFlags_["terrain_shape_rand"] && ++terrainResetClk_ > terrainResetClkMax_) {
      if (heightMap) world->removeObject(heightMap);
      auto groundType = RandomHeightMapGenerator::GroundType(static_cast<int>(uniformSampler(0.0, 5.0)));
      Eigen::Vector2d terrainParams;
      if (groundType == RandomHeightMapGenerator::GroundType::HEIGHT_MAP) {
        terrainParams(0) = uniformSampler(0.2, 1.0); /// frequency ~ U(0.2, 1.0)
        terrainParams(1) = 0.2 + 1.2 * curriculums_->operator[]("terrain"); /// amplitude 0.2 -> 1.4
      }
      else if (groundType == RandomHeightMapGenerator::GroundType::HEIGHT_MAP_DISCRETE) {
        terrainParams(0) = 0.2 + 1.0 * curriculums_->operator[]("terrain"); /// amplitude 0.2 -> 1.2
        terrainParams(1) = uniformSampler(0.02, 0.15); /// step size ~ U(0.02, 0.15)
      }
      else if (groundType == RandomHeightMapGenerator::GroundType::STEPS) {
        terrainParams(0) = uniformSampler(0.1, 0.5); /// width ~ U(0.1, 0.5)
        terrainParams(1) = 0.02 + 0.16 * curriculums_->operator[]("terrain"); /// height 0.02 -> 0.18
      }
      else if (groundType == RandomHeightMapGenerator::GroundType::STEPS_INCLINE) {
        terrainParams(0) = 0.02 + 0.16 * curriculums_->operator[]("terrain"); /// roughness ~ 0.02 -> 0.18
        terrainParams(1) = 0.02 + 0.07 * curriculums_->operator[]("terrain"); /// height 0.02 -> 0.09
      }
      else if (groundType == RandomHeightMapGenerator::GroundType::STAIRS) {
        terrainParams(0) = uniformSampler(0.25, 0.35); /// width ~ U(0.25, 0.35)
        terrainParams(1) = 0.02 + 0.16 * curriculums_->operator[]("terrain"); /// height 0.02 -> 0.18
      } else {
        RSFATAL((int)groundType << " is not supported")
      }
      terrainGenerator_->setTerrainParams(groundType, terrainParams);
      heightMap = terrainGenerator_->generateTerrain(world, groundType, gen_, uniDist_);
      terrainResetClk_ = 0;
    }

    /// foot position randomization
    if (envFlags_["foot_collision_position_rand"]) {
      for (int i = 0; i < footIndices_.size(); ++i) {
        footCollisionOffset_[i] = {normDist_(gen_) * 0.01, normDist_(gen_) * 0.01, normDist_(gen_) * 0.02};
        raisim::vecScalarMul(curriculums_->operator[]("random"), footCollisionOffset_[i]);
        footCollisionOffset_[i][2] -= SHANK_LENGTH;
        robot_->setCollisionObjectPositionOffset(footColBodyIndices_[i], footCollisionOffset_[i]);
      }
    }

    /// foot shape randomization
    if (envFlags_["foot_collision_shape_rand"]) {
      for (int i = 0; i < footIndices_.size(); ++i) {
        footCollisionShape_[i][0] = FOOT_RADIUS + uniDist_(gen_) * 0.0055;  // radius [22, 33] mm
        robot_->setCollisionObjectShapeParameters(footColBodyIndices_[i], footCollisionShape_[i]);
      }
    }

    /// adjust robot z position
    placeAboveGround(heightMap);
    groundHeight_ = heightMap ? heightMap->getHeight(gc_[0], gc_[1]) : 0.0;

    /// joint gain randomization
    if (envFlags_["joint_gain_rand"]) {
      Eigen::VectorXd jointPgain12(nJoints_);
      Eigen::VectorXd jointDgain12(nJoints_);
      for (int i = 0; i < jointPgain12.size(); ++i) {
        jointPgain12[i] = defaultPGain_.tail(nJoints_)[i] + 2.0 * curriculums_->operator[]("random") * normDist_(gen_);
        jointDgain12[i] = defaultDGain_.tail(nJoints_)[i] + 0.1 * curriculums_->operator[]("random") * uniDist_(gen_);

        if (jointPgain12[i] < defaultPGain_.tail(nJoints_)[i] - 10.0) {
          jointPgain12[i] = defaultPGain_.tail(nJoints_)[i] - 10.0;
        } else if (jointPgain12[i] > defaultPGain_.tail(nJoints_)[i] + 10.0) {
          jointPgain12[i] = defaultPGain_.tail(nJoints_)[i] + 10.0;
        }
      }
      jointPGain_.tail(nJoints_) = jointPgain12;
      jointDGain_.tail(nJoints_) = jointDgain12;
      robot_->setPdGains(jointPGain_, jointDGain_);
    }

    /// joint friction randomization
    if (envFlags_["joint_friction_rand"]) {
      for (int i = 0; i < nJoints_; ++i) {
        const double fric_curri = curriculums_->operator[]("near_zero_start");
        if (i % 3 == 0 || i % 3 == 1) {
          jointFriction_[i] = uniformSampler(0, 0.3 * fric_curri);
        } else if (i % 3 == 2) {
          jointFriction_[i] = uniformSampler(0, 0.6 * fric_curri);
        }
      }
    }

    if (envFlags_["base_inertia_rand"]) {
      double mass = defaultTorso_.mass + (-0.5 + 1.0 * uniDist_(gen_));
      raisim::Vec<3> com = {defaultTorso_.com[0] + (-0.05 + 0.1 * uniDist_(gen_)),
                            defaultTorso_.com[1] + (-0.05 + 0.1 * uniDist_(gen_)),
                            defaultTorso_.com[2] + (-0.05 + 0.1 * uniDist_(gen_))};
      Eigen::Vector3d principalInertial = {defaultTorso_.principalInertia[0] * (1 + uniDist_(gen_)),
                                           defaultTorso_.principalInertia[1] * (1 + uniDist_(gen_)),
                                           defaultTorso_.principalInertia[2] * (1 + uniDist_(gen_))};
      raisim::Vec<3> principalAxisRPY = {(-5 + uniDist_(gen_) * 10.0) / 360 * M_PI,
                                         (-5 + uniDist_(gen_) * 10.0) / 360 * M_PI,
                                         (-5 + uniDist_(gen_) * 10.0) / 360 * M_PI};
      raisim::Mat<3, 3> tiltRot;
      raisim::rpyToRotMat_extrinsic(principalAxisRPY, tiltRot);
      raisim::Mat<3, 3> principalAxis = tiltRot * defaultTorso_.principalAxis;
      raisim::Mat<3, 3> inertia = principalAxis.e() * principalInertial.asDiagonal() * principalAxis.e().transpose();

      robot_->getLink("TORSO").setWeight(mass);
      robot_->getLink("TORSO").setComPositionInParentFrame(com);
      robot_->getLink("TORSO").setInertia(inertia);
    }

    /// p target sequence initialization
    for (int i = 0; i < pTargetSequence_.size(); ++i) {
      pTargetSequence_[i] = gc_.tail(nJoints_);
    }
    pTargetSequence_[0] = pTarget_.tail(nJoints_);

    /// update robot states
    raisim::Vec<4> quat;
    quat[0] = gc_[3]; quat[1] = gc_[4]; quat[2] = gc_[5]; quat[3] = gc_[6];
    raisim::quatToRotMat(quat, rot_);
    bodyLinearVel_ = rot_.e().transpose() * gv_.segment(0, 3);
    bodyAngularVel_ = rot_.e().transpose() * gv_.segment(3, 3);

    return true;
  }

  void placeAboveGround(raisim::HeightMap *heightMap=nullptr) {

    gc_ = robot_->getGeneralizedCoordinate().e();

    double shift=-100, delta;
    raisim::Mat<3,3> shankOrientation{};
    raisim::Vec<3> shankPosition;

    for (int i = 0; i < footFrameIndices_.size(); ++i) {
      robot_->getBodyPose(footIndices_[i], shankOrientation, shankPosition);
      footPosCur_[i] = shankPosition + shankOrientation * footCollisionOffset_[i];
      double groundLevel = heightMap ? heightMap->getHeight(footPosCur_[i](0), footPosCur_[i](1)) : 0.0;
      delta = groundLevel - footPosCur_[i](2) + footCollisionShape_[i][0];
      shift = shift > delta ? shift : delta;
    }
    gc_[2] += shift;
    robot_->setGeneralizedCoordinate(gc_);
  }

  Eigen::Vector3f reset_cmd() {

    commandCurriculum_.sampleCommand(gen_);
    kMaxHeight_ = commandCurriculum_.getHCmd();
    standingMode_ = false;
    command_ << commandCurriculum_.getVxCmd(),
                commandCurriculum_.getVyCmd(),
                0.0;
//    standingMode_ = normDist_(gen_) > 1.3;
//    if (standingMode_) {
//      command_.setZero();
//    } else {
//      while (true) {
//        if (envFlags_["time_related_commands"]) {
//          Eigen::Vector3d commandDiff;
//          double speedDiff = uniformSamplerUnderCurriculum(0.5, {0.5, 3.0}, curriculums_->operator[]("command"));
//          double angleDiff = uniformSamplerUnderCurriculum(M_PI_2, {M_PI_2, M_PI}, curriculums_->operator[]("command"));
//          commandDiff << speedDiff * cos(angleDiff),
//              speedDiff * sin(angleDiff),
//              uniformSampler(-CommandLimit::YAW_RATE, CommandLimit::YAW_RATE);
//          command_ += commandDiff;
//          command_[0] = std::min(CommandLimit::FORWARD.value, std::max(-CommandLimit::BACKWARD.value, command_[0]));
//          command_[1] = std::min(CommandLimit::LATERAL.value, std::max(-CommandLimit::LATERAL.value, command_[1]));
//          command_[2] = std::min(CommandLimit::YAW_RATE.value, std::max(-CommandLimit::YAW_RATE.value, command_[2]));
//        } else {
//          command_ << uniformSampler(-CommandLimit::BACKWARD, CommandLimit::FORWARD), /// ~ U(-1.5, 6.0)
//              uniformSampler(-CommandLimit::LATERAL, CommandLimit::LATERAL), /// ~ U(-1.0, 1.0)
//              uniformSampler(-CommandLimit::YAW_RATE, CommandLimit::YAW_RATE); /// ~ U(-1.0, 1.0)
//        }
//        if (command_.norm() > 0.3
//        && command_.norm() < 6.05
//        && command_.head(2).norm() * fabs(command_[2]) < 5.)
//          break;
//      }
//    }
    return command_.cast<float>();
  }

  double randomizeSimulationDt() {
    return envFlags_["simulation_dt_rand"] ? simulation_dt_ + curriculums_->operator[]("near_zero_start") * simDtUniDist_(gen_) : simulation_dt_;
  }

  int randomizeActionDelay() {
    return envFlags_["action_delay_rand"] ? actDelayPoiDist_(gen_) : 0;
  }

  void simulate() {
    torqueFeedForward_.setZero();

    if (envFlags_["simulate_motor_specs"]) {
      gf_ = robot_->getGeneralizedForce().e();
      gv_ = robot_->getGeneralizedVelocity().e();

      saturationFeedForward_.setZero();
      for (int i = 0; i < nJoints_; i++) {
        saturationFeedForward_[i+6] =
            motor::getSaturatedTorqueAtMotorSpeed(gf_[i+6], gv_[i+6]) - gf_[i+6];
      }
      torqueFeedForward_ += saturationFeedForward_;
    }

    if (envFlags_["joint_friction_rand"]) {
      torqueFeedForward_ += frictionTorques_;
    }

    robot_->setGeneralizedForce(torqueFeedForward_);
  }

  void beforeStep(raisim::World *world) {
    num_accum_ = 0;
    footSlippage_ = 0.;
    footClearance_ = 0.;
    footGRF_.setZero();
    preJointVel_ = gv_.tail(12);

    if (envFlags_["simulate_sudden_slip"]) {
      for(int i = 0; i < footIndices_.size(); i++) {
        bool footInContact = std::find(footInContact_.begin(), footInContact_.end(), footIndices_[i]) != footInContact_.end();
        if (!standingMode_ && footInContact) {
          if (uniDist_(gen_) < 0.01 * curriculums_->operator[]("near_zero_start") || suddenSlipOccurrence_[i]) {
            double temp_c_f = uniformSampler(0.3, 0.4); /// c_f ~ U(0.3, 0.4)
            world->setMaterialPairProp(footMaterials_[i], groundMaterial_, temp_c_f, 0.0, 0.01);
            suddenSlipOccurrence_.set(i, true);
          }
          else {
            world->setMaterialPairProp(footMaterials_[i], groundMaterial_, c_f_, 0.0, 0.01);
          }
        }
        else {
          suddenSlipOccurrence_.set(i, false);
        }
      }
    }
  }

  void atAction() {
    gf_ = robot_->getGeneralizedForce().e();
    gv_ = robot_->getGeneralizedVelocity().e();

    /// simulate friction
    if (envFlags_["joint_friction_rand"]) {
      frictionTorques_.setZero();
      for (int i = 0; i < nJoints_; i++) {
        frictionTorques_[i + 6] = std::abs(gf_[i + 6]) > jointFriction_[i] ?
                                  std::copysign(jointFriction_[i], -gv_[i + 6]) : -gf_[i + 6];
      }
    }

    robot_->getPdTarget(pTarget_, vTarget_);  // sync with actual policy action set by controller
    std::rotate(pTargetSequence_.rbegin(), pTargetSequence_.rbegin()+1, pTargetSequence_.rend());
    pTargetSequence_[0] = pTarget_.tail(nJoints_);
  }

  void accumulateSim(raisim::World *world, raisim::HeightMap *heightMap=nullptr) {

    ++num_accum_;

    footInContact_.clear();
    contactStateCur_.clear();
    size_t inContact = -1;
    size_t idx = -1;

    /// find local body indices of contacting foot
    for (auto& contact: robot_->getContacts()) {
      if (contact.skip()) continue;
      if (contact.isSelfCollision()) continue;
      if (inContact == contact.getlocalBodyIndex()) continue;
      inContact = contact.getlocalBodyIndex();
      idx = std::find(footIndices_.begin(), footIndices_.end(), inContact) - footIndices_.begin();
      if (idx == footIndices_.size()) continue;
      footInContact_.push_back(inContact);
    }

    for (int i = 0; i < footIndices_.size(); ++i) {

      /// air time calculation
      if (std::find(footInContact_.begin(), footInContact_.end(), footIndices_[i]) == footInContact_.end()) {
        airTime_[i] += world->getTimeStep(); stanceTime_[i] = 0.; contactStateCur_.push_back(false);
      } else {
        stanceTime_[i] += world->getTimeStep(); airTime_[i] = 0.; contactStateCur_.push_back(true);
      }

      /// accumulate foot pos and vel
      robot_->getFramePosition(footFrameIndices_[i], footPosCur_[i]);
      robot_->getFrameVelocity(footFrameIndices_[i], footVelCur_[i]);
      if (heightMap) {
        footPosCur_[i](2) -= heightMap->getHeight(footPosCur_[i](0), footPosCur_[i](1));
      }

      if (contactStateCur_[i]) {
        footSlippage_ += footVelCur_[i].e().head(2).squaredNorm();
      } else {
        footClearance_ += std::pow(footPosCur_[i].e()[2] - 0.125, 2) * footVelCur_[i].e().head(2).norm();
      }

    }

    /// per-foot 3D GRF (world frame): sum all contact points per foot, convert impulse→force via sim dt
    for (auto& contact : robot_->getContacts()) {
      if (contact.skip()) continue;
      if (contact.isSelfCollision()) continue;
      size_t grf_idx = std::find(footIndices_.begin(), footIndices_.end(),
                                 contact.getlocalBodyIndex()) - footIndices_.begin();
      if (grf_idx >= footIndices_.size()) continue;
      raisim::Vec<3> force_world;
      raisim::matvecmul(contact.getContactFrame(), contact.getImpulse(), force_world);
      footGRF_.col(grf_idx) += Eigen::Vector3d(force_world[0], force_world[1], force_world[2]) / world->getTimeStep();
    }
  }

  void afterStep(raisim::World *world, raisim::HeightMap *heightMap=nullptr) {

    /// airtime specification
    airTimeScore_ = 0.;
    double stride = 0.5;
    double desiredStanceTime = 0.25;
    desiredStanceTime = 0.5 / (command_.norm() + 1e-8);
    if (desiredStanceTime > 0.4) desiredStanceTime = 0.4;
    else if (desiredStanceTime < 0.1) desiredStanceTime = 0.1;

    /// airtime score
    for (int i = 0; i < 4; ++i) {
      if (standingMode_)
        airTimeScore_ += std::min(std::max(stanceTime_[i] - airTime_[i], -0.25), 0.25);
      else {
        if (airTime_[i] < 0.25)
          airTimeScore_ += std::min(airTime_[i], 0.25);
        else if (stanceTime_[i] < desiredStanceTime + 0.05)
          airTimeScore_ += std::min(stanceTime_[i], desiredStanceTime);
      }
    }

    /// foot-variables accumulator
    footSlippage_ /= num_accum_;
    footClearance_ /= num_accum_;

    /// update robot states
    robot_->getState(gc_, gv_);
    raisim::Vec<4> quat;
    quat[0] = gc_[3]; quat[1] = gc_[4]; quat[2] = gc_[5]; quat[3] = gc_[6];
    raisim::quatToRotMat(quat, rot_);
    bodyLinearVel_ = rot_.e().transpose() * gv_.segment(0, 3);
    bodyAngularVel_ = rot_.e().transpose() * gv_.segment(3, 3);

    /// average GRF and rotate world → body frame (rot_ must be updated first)
    footGRF_ = rot_.e().transpose() * (footGRF_ / (double)num_accum_);

    /// ground height
    groundHeight_ = heightMap ? heightMap->getHeight(gc_[0], gc_[1]) : 0.0;

    /// HAA penalty: no dead zone; f(θ) = 2^(|θ|/10°) − 1; inward weighted 2×; mean over 4 legs
    /// outward 10°→1.0, 20°→3.0, 30°→7.0 | inward 10°→2.0, 20°→6.0, 30°→14.0
    { haaJointNominalScore_ = 0.0;
      constexpr double deg10_rad = 10.0 * M_PI / 180.0;
      for (int i = 0; i < 4; ++i) {
        double q_raw = gc_.tail(nJoints_)(3 * i);
        bool is_left = (i == 0 || i == 2);
        double q_out = is_left ? -q_raw : q_raw;  // positive = outward
        double w = (q_out >= 0.0) ? 1.0 : 20.0;    // inward weighted 2×
        haaJointNominalScore_ += w * (std::pow(2.0, std::abs(q_out) / deg10_rad) - 1.0);
      }
      haaJointNominalScore_ /= 4.0; }

    episodeTimer_ += control_dt_;

    /// jump mode phase update
    if (jumpMode_) updateJumpPhase();
    prevBodyLinVelZ_ = bodyLinearVel_[2];
  }

  void updateReward() {
    if (jumpMode_) {
      /// velocity tracking rewards (keep robot from yawing / drifting)
      // rewards_->record("cmd_linear",  std::exp(-1.0 * (command_.head(2) - bodyLinearVel_.head(2)).squaredNorm()));  // commented out
      rewards_->record("cmd_angular", std::exp(-1.5 * std::pow(command_(2) - bodyAngularVel_(2), 2)));
      /// locomotion rewards not recorded in jump mode (start at 0; never set nonzero)
      // rewards_->record("air_time",          0.f);
      // rewards_->record("foot_clearance",    0.f);
      // rewards_->record("nominal_joint_pos", 0.f);
      // rewards_->record("base_motion",       0.f);
      /// universal regularizers
      { // Exponential torque risk: max over 12 joints; raw=1.0 at 60 Nm, raw=0.5 at 50 Nm; clipped at 10 (~87 Nm)
        constexpr double torque_scale = 45.0, torque_alpha = 0.2034;
        double tau_max = robot_->getGeneralizedForce().e().tail(nJoints_).cwiseAbs().maxCoeff();
        rewards_->record("basic_joint_torque", std::min(10.0, torque_alpha * (std::exp((tau_max * tau_max) / (torque_scale * torque_scale)) - 1.0))); }
      { // Exponential velocity risk: max over 12 joints; raw=1.0 at 20 rad/s, raw=0.336 at 16 rad/s; clipped at 15 (~28.5 rad/s)
        constexpr double vel_scale = 12.2, vel_alpha = 0.0730;
        double qd_max = gv_.tail(nJoints_).cwiseAbs().maxCoeff();
        rewards_->record("basic_joint_speed", std::min(15.0, vel_alpha * (std::exp((qd_max * qd_max) / (vel_scale * vel_scale)) - 1.0)));
      }
      rewards_->record("basic_smoothness",  std::min(15.0, (pTargetSequence_[0] - pTargetSequence_[1]).squaredNorm()));
      rewards_->record("basic_smoothness2", std::min(15.0, (pTargetSequence_[0] - 2.*pTargetSequence_[1] + pTargetSequence_[2]).squaredNorm()));
      // rewards_->record("basic_joint_accel",   (gv_.tail(12) - preJointVel_).squaredNorm());  // commented out
      // rewards_->record("basic_foot_slip",     footSlippage_);  // commented out
      rewards_->record("basic_haa_joint_pos", haaJointNominalScore_);
      { // HFE dead-zone [20°, 60°]: quadratic outside; raw = 1.0 at 0° (below) and 90° (above); mean over 4 legs
        double hfeScore = 0.0;
        constexpr double hfe_lo      = 20.0 * M_PI / 180.0;  // lower dead-zone edge
        constexpr double hfe_hi      = 60.0 * M_PI / 180.0;  // upper dead-zone edge
        constexpr double hfe_lo_inv2 = 1.0 / ((20.0 * M_PI / 180.0) * (20.0 * M_PI / 180.0));  // raw=1 at 0°
        constexpr double hfe_hi_inv2 = 1.0 / ((30.0 * M_PI / 180.0) * (30.0 * M_PI / 180.0));  // raw=1 at 90°
        for (int i = 0; i < 4; ++i) {
          double q = gc_.tail(nJoints_)(3 * i + 1);
          if (q < hfe_lo) { double d = hfe_lo - q; hfeScore += d * d * hfe_lo_inv2; }
          else if (q > hfe_hi) { double d = q - hfe_hi; hfeScore += d * d * hfe_hi_inv2; }
        }
        rewards_->record("basic_hfe_joint_pos", hfeScore / 4.0); }
      { // KFE dead-zone [-100°, -47°]: quadratic outside; raw=1.0 at -140° (below, 40° from edge) and -30° (above, 17° from edge); mean over 4 legs
        double kfeScore = 0.0;
        constexpr double kfe_lo      = -100.0 * M_PI / 180.0;  // lower dead-zone edge
        constexpr double kfe_hi      =  -47.0 * M_PI / 180.0;  // upper dead-zone edge
        constexpr double kfe_lo_inv2 = 1.0 / ((40.0 * M_PI / 180.0) * (40.0 * M_PI / 180.0));  // raw=1 at -140°
        constexpr double kfe_hi_inv2 = 1.0 / ((17.0 * M_PI / 180.0) * (17.0 * M_PI / 180.0));  // raw=1 at -30°
        for (int i = 0; i < 4; ++i) {
          double q = gc_.tail(nJoints_)(3 * i + 2);
          if (q < kfe_lo) { double d = kfe_lo - q; kfeScore += d * d * kfe_lo_inv2; }
          else if (q > kfe_hi) { double d = q - kfe_hi; kfeScore += d * d * kfe_hi_inv2; }
        }
        rewards_->record("basic_kfe_joint_pos", kfeScore / 4.0); }
      { // Self-collision penalty: count unique intra-robot contact pairs per step (skip() avoids double-counting)
        double selfColScore = 0.0;
        for (auto& contact : robot_->getContacts()) {
          if (contact.skip()) continue;
          if (contact.getPairObjectIndex() == robot_->getIndexInWorld()) selfColScore += 1.0;
        }
        rewards_->record("basic_self_collision", selfColScore); }
      /// phase-specific jump rewards
      updateJumpReward();
      return;
    }

    Eigen::Vector3d command = command_;
    if (standingMode_) command.setZero();

    double hsPromotion = command.head(2).norm() > 1.5 ? 1.0 + 0.5 * std::pow(command.head(2).norm() - 1.5, 2) : 1.0;

    // rewards_->record("cmd_linear", hsPromotion * std::exp(-1. * (command.head(2) - bodyLinearVel_.head(2)).squaredNorm()));  // locomotion only
    // rewards_->record("cmd_angular", std::exp(-1.5 * pow(command(2) - bodyAngularVel_(2), 2)));  // locomotion only
    // rewards_->record("air_time", airTimeScore_);  // locomotion only
    rewards_->record("basic_joint_torque", robot_->getGeneralizedForce().e().tail(nJoints_).squaredNorm());
    rewards_->record("basic_joint_speed", gv_.tail(12).squaredNorm());
    // rewards_->record("foot_slip", footSlippage_);  // locomotion only
    // rewards_->record("foot_clearance", footClearance_ * (standingMode_ ? 0.0 : 1.0));  // locomotion only
    rewards_->record("basic_smoothness", (pTargetSequence_[0] - pTargetSequence_[1]).squaredNorm());
    rewards_->record("basic_smoothness2", (pTargetSequence_[0] - 2. * pTargetSequence_[1] + pTargetSequence_[2]).squaredNorm());
    // rewards_->record("nominal_joint_pos", (gc_.tail(12) - gc_init_.tail(12)).cwiseProduct(nominalJointPosWeight_).squaredNorm() * (standingMode_ ? 10.0 : 1.0));  // locomotion only
    // rewards_->record("haa_joint_pos", haaJointNominalScore_);  // locomotion only
    rewards_->record("basic_joint_accel", (gv_.tail(12) - preJointVel_).squaredNorm());
    // rewards_->record("base_motion", 1.0 * std::pow(bodyLinearVel_[2], 2) + 0.02 * bodyAngularVel_.head(2).cwiseAbs().sum());  // locomotion only
  }

  static float rewardKernelFunction(const std::map<std::string, raisim::RewardElement> &rw) {
    float sum = 0.f;
    for (auto const &[name, rwe]: rw)
      sum += rwe.reward;
    return sum;
  }

  double getReward() {
    return rewards_->sum();
  }

  Eigen::VectorXd randomizeObservation(Eigen::VectorXd obs) {
    /// randomize observation
    if (envFlags_["observation_rand"]) {
      for (int i = 0; i < obs.size(); ++i) {
        // obs layout: max_height[0], cmd[1:4], phase[4:8], orientation[8:11], ang_vel[11:14],
        //             joints[14:26], jvel[26:38], prev_action[38:50], lin_vel[50:53], height[53], grf[54:66]
        if (i < 8)  continue;                                                                              // command + phase (no noise)
        if (i < 11) { obs[i] += 0.03 * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // orientation
        if (i < 14) { obs[i] += 0.2  * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // angular vel
        if (i < 26) { obs[i] += 0.05 * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // joint angles
        if (i < 38) { obs[i] += 0.5  * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // joint velocities
      }
      obs.segment(8, 3) /= obs.segment(8, 3).norm();
    }
    return obs;
  }

  void updateEstTarget() {
    Eigen::Vector4d footHeight;
    for (int i = 0; i < footPosCur_.size(); ++i)
      footHeight[i] = footPosCur_[i].e()[2];

    Eigen::Vector4d contactStateDouble;
    for (int i = 0; i < contactStateCur_.size(); ++i)
      contactStateDouble[i] = (double) contactStateCur_[i];

    /// estimation
    estTarget_ << gc_[2] - groundHeight_, /// body height 1
        bodyLinearVel_, /// body linear velocity 3
        footHeight; /// foot clearance 4
  }

  void updateAsymObservation(raisim::HeightMap *heightMap=nullptr) {

    /// update height scan
    raisim::Vec<3> projBodyXAxis;
    raisim::Vec<3> projBodyYAxis;
    projBodyXAxis = {rot_[0], rot_[1], 0.};
    projBodyXAxis /= projBodyXAxis.norm();
    raisim::Vec<3> worldZAxis = {0., 0., 1.};
    raisim::cross(worldZAxis, projBodyXAxis, projBodyYAxis);
    for (int i = 0; i < footIndices_.size(); ++i) {
      for (int j = 0; j < scanPositions_.rows(); ++j) {
        double height = heightMap ? heightMap->getHeight(
            footPosCur_[i][0] + scanPositions_(j, 0) * projBodyXAxis[0] + scanPositions_(j, 1) * projBodyYAxis[0],
            footPosCur_[i][1] + scanPositions_(j, 0) * projBodyXAxis[1] + scanPositions_(j, 1) * projBodyYAxis[1]) : 0.0;
        heightScan_[i][j] = footPosCur_[i][2] - height;
        if (envFlags_["visualize_height_scan"] && !scanDotVisuals_.empty()) {
          scanDotVisuals_[i][j]->setPosition(
              footPosCur_[i][0] + scanPositions_(j, 0) * projBodyXAxis[0] + scanPositions_(j, 1) * projBodyYAxis[0],
              footPosCur_[i][1] + scanPositions_(j, 0) * projBodyXAxis[1] + scanPositions_(j, 1) * projBodyYAxis[1],
              height);
        }
      }
    }

    /// asymObservation_ assignment removed — all privileged obs moved to actor obs [50:58].
    // bodyLinearVel_:         now actor obs [50:53]
    // gc_[2] - groundHeight_: now actor obs [53]
    // footGRFVertical_:       now actor obs [54:58]
    // airTime_, stanceTime_:  locomotion only, removed
    // heightScan_:            flat terrain — redundant with body height, removed
  }

  bool isTerminalState(float &terminalReward, raisim::HeightMap *heightMap=nullptr) {

    terminalReward = 0.f;

    // Success terminal: stable all-feet contact in Phase 3 (land) for 1.0 s (set by updateJumpPhase)
    if (jumpMode_ && successTerminal_) {
      terminalReward  = static_cast<float>(kSuccessTerminalReward);
      jumpDoneReason_ = 1;
      return true;
    }

    for(auto& contact: robot_->getContacts()){
      if (contact.getPairObjectIndex() == robot_->getIndexInWorld()) continue;  // true self-collision: penalty only
      if(std::find(footIndices_.begin(), footIndices_.end(), contact.getlocalBodyIndex()) == footIndices_.end()) {
        size_t idx = contact.getlocalBodyIndex();
        auto it = getContactDebugInfo_nameMap().find(idx);
        terminalBodyName_ = (it != getContactDebugInfo_nameMap().end())
                            ? it->second : "body_" + std::to_string(idx);
        double coeff = terminalRewardCoeff_;
        terminalReward  = static_cast<float>(coeff);
        jumpDoneReason_ = 2;
        return true;
      }
    }

    // Terminate if body is flipped more than 90° in roll or pitch
    if (rot_.e()(2, 2) < 0.0) {
      terminalReward  = static_cast<float>(terminalRewardCoeff_);
      jumpDoneReason_ = 4;
      return true;
    }

    if (heightMap) {
      if (std::abs(gc_[0]) > (heightMap->getXSize() / 2) - 1.0 ||
      std::abs(gc_[1]) > (heightMap->getYSize() / 2) - 1.0) {
        return true;
      }
    }

    // Timeout: needed so evaluate() (which has no Python-side env.reset()) terminates episodes.
    if (episodeTimer_ >= max_time_) {
      jumpDoneReason_ = 3;
      return true;
    }

    return false;
  }

  const Eigen::VectorXd& getEstTarget() { return estTarget_; }

  const Eigen::VectorXd& getAsymObservation() { return asymObservation_; }

  int getEstDim() const { return estDim_; }

  int getAsymObsDim() const { return asymObsDim_; }

  int getJumpPhase() const { return jumpPhase_; }

  double getMaxHeight() const { return kMaxHeight_; }

  Eigen::Vector3d getBodyLinVelWorld() const { return gv_.head(3); }

  double getBodyHeightAboveGround() const { return gc_[2] - groundHeight_; }

  const Eigen::Matrix<double, 3, 4>& getFootGRF() const { return footGRF_; }

  void setSeed(int seed) { gen_.seed(seed); }

  double uniformSampler(const double &min, const double &max) {
    return (max + min) / 2. + (max - min) / 2. * uniDist_(gen_);
  };

  double uniformSamplerUnderCurriculum(const double &defaultVal,
                                       const std::vector<double> &lim,
                                       const double &curriculumFactor) {
    return defaultVal + curriculumFactor * (
        (lim[1] - lim[0]) / 2. * uniDist_(gen_) + (lim[0] + lim[1]) / 2. - defaultVal);
  };

  // [DEBUG] Forwards CommandCurriculum stats for wandb logging. See command_curriculum.hpp getStats().
  std::map<std::string, double> getCurriculumStats() const { return commandCurriculum_.getStats(); }
  // [/DEBUG]

  void clearCurriculumBuffers()  { commandCurriculum_.clearBuffers(); }
  void advanceCurriculumLimits() { commandCurriculum_.advanceLimits(); }
  void setCurriculumLimits(double lim_h, double lim_px, double lim_nx, double lim_py, double lim_ny) {
    commandCurriculum_.setLimits(lim_h, lim_px, lim_nx, lim_py, lim_ny);
  }

  // Returns the done reason from the most recently completed episode.
  // jumpDoneReason_ itself is cleared by reset_env(), so this reads lastJumpDoneReason_
  // which is saved just before the clear — survives the auto-reset in VectorizedEnvironment.
  int getJumpDoneReason() const { return lastJumpDoneReason_; }

  // Shared body-index→name map (lazy-initialized).
  const std::map<size_t, std::string>& getContactDebugInfo_nameMap() const {
    static std::map<size_t, std::string> nameMap;
    if (nameMap.empty()) {
      static const std::vector<std::string> kBodyNames = {
          "TORSO",
          "LF_HIP", "LF_THIGH", "LF_SHANK",
          "RF_HIP", "RF_THIGH", "RF_SHANK",
          "LH_HIP", "LH_THIGH", "LH_SHANK",
          "RH_HIP", "RH_THIGH", "RH_SHANK"
      };  // FOOT links omitted — fixed joints consumed by parent shank in RaiSim
      for (auto& n : kBodyNames)
        nameMap[robot_->getBodyIdx(n)] = n;
    }
    return nameMap;
  }

  // Returns all current (non-skip) contacts as a formatted string for debug.py.
  std::string getContactDebugInfo() const {
    auto& nameMap = getContactDebugInfo_nameMap();
    std::string s;
    for (auto& contact : robot_->getContacts()) {
      if (contact.skip()) continue;
      size_t idx = contact.getlocalBodyIndex();
      auto it = nameMap.find(idx);
      std::string name = (it != nameMap.end()) ? it->second : "body_" + std::to_string(idx);
      bool isSelf = (contact.getPairObjectIndex() == robot_->getIndexInWorld());
      s += name + (isSelf ? "[self]" : "[ext]") + " ";
    }
    return s;
  }

  std::string getLastTerminalBodyName() const { return lastTerminalBodyName_; }

  // Returns (max |torque| Nm, max |speed| rad/s) over 12 joints from the last completed step.
  // Called from debug.py after env.step() for TensorBoard logging.
  std::pair<double, double> getJointStats() const {
    double max_torque = gf_.tail(nJoints_).cwiseAbs().maxCoeff();
    double max_speed  = gv_.tail(nJoints_).cwiseAbs().maxCoeff();
    return {max_torque, max_speed};
  }

  void setFixedCommand(double h, double vx, double vy) {
    commandCurriculum_.setFixedCommand(h, vx, vy);
  }

  void curriculumUpdate() {
    rewards_->applyCurriculum("basic_joint_torque",   curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_joint_speed",    curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_smoothness",     curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_smoothness2",    curriculums_->operator[]("near_zero_start"));
    // rewards_->applyCurriculum("basic_joint_accel",    curriculums_->operator[]("correction"));  // commented out
    // rewards_->applyCurriculum("basic_foot_slip",      curriculums_->operator[]("correction"));  // commented out
    rewards_->applyCurriculum("basic_haa_joint_pos",  curriculums_->operator[]("correction"));
    rewards_->applyCurriculum("basic_hfe_joint_pos",  curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_kfe_joint_pos",  curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_self_collision",  curriculums_->operator[]("correction"));

    if (jumpMode_) {
      double cf = curriculums_->operator[]("correction");
      /// Drift / yaw suppression — commented out
      // rewards_->applyCurriculum("cmd_linear",                   cf);  // commented out
      rewards_->applyCurriculum("cmd_angular",                  cf);
      /// Phase 0 — Preparation
      rewards_->applyCurriculum("ph0_prep_orientation",         cf);
      rewards_->applyCurriculum("ph0_prep_foot_contact",        cf);
      rewards_->applyCurriculum("ph0_prep_crouch_pose",         curriculums_->operator[]("stand"));
      /// Phase 1 — Push-off
      rewards_->applyCurriculum("ph1_push_vert_vel_aligned",    curriculums_->operator[]("correction"));
      rewards_->applyCurriculum("ph1_push_orientation",         cf);
      /// Phase 2 — Flight
      rewards_->applyCurriculum("ph2_flight_orientation",       cf);
      rewards_->applyCurriculum("ph2_flight_nominal_pose",      curriculums_->operator[]("correction"));
      rewards_->applyCurriculum("ph2_flight_vel",               cf);
      /// Phase 3 — Land
      rewards_->applyCurriculum("ph3_land_orientation",         cf);
      rewards_->applyCurriculum("ph3_land_foot_contact",        cf);
      rewards_->applyCurriculum("ph3_land_nominal_pose",        cf);
    }

    static auto adjustCmdLimit = [](Command &cmd, const double &factor){
      cmd.value = factor * (cmd.finalValue - cmd.startValue) + cmd.startValue;
    };
    adjustCmdLimit(CommandLimit::FORWARD, curriculums_->operator[]("command"));
    adjustCmdLimit(CommandLimit::BACKWARD, curriculums_->operator[]("command"));
    adjustCmdLimit(CommandLimit::LATERAL, curriculums_->operator[]("command"));
    adjustCmdLimit(CommandLimit::YAW_RATE, curriculums_->operator[]("command"));
  }

  thread_local static std::mt19937 gen_;
  std::normal_distribution<double> normDist_;
  std::uniform_real_distribution<double> uniDist_;
  std::uniform_real_distribution<double> simDtUniDist_;
  std::poisson_distribution<> actDelayPoiDist_;

 private:
  /// env
  int num_accum_;
  double c_f_;
  double groundHeight_;
  double control_dt_;
  double simulation_dt_;
  raisim::ArticulatedSystem *robot_;

  /// robot config
  int gcDim_;
  int gvDim_;
  int nJoints_;
  Eigen::VectorXd gv_init_;
  Eigen::VectorXd gc_init_;
  Eigen::VectorXd gc_crouch_;
  Eigen::VectorXd jointPGain_;
  Eigen::VectorXd jointDGain_;
  Eigen::VectorXd defaultPGain_;
  Eigen::VectorXd defaultDGain_;
  Eigen::VectorXd pTarget_;
  Eigen::VectorXd vTarget_;

  /// robot states
  Eigen::VectorXd gc_;
  Eigen::VectorXd gv_;
  Eigen::VectorXd gf_;
  raisim::Mat<3,3> rot_;
  Eigen::Vector3d bodyLinearVel_;
  Eigen::Vector3d bodyAngularVel_;

  /// control
  bool standingMode_;
  Eigen::Vector3d command_;

  /// training
  int estDim_;
  int asymObsDim_;
  Eigen::VectorXd estTarget_;
  Eigen::VectorXd asymObservation_;
  Eigen::VectorXd jointFriction_;
  Eigen::VectorXd frictionTorques_;
  Eigen::VectorXd saturationFeedForward_;
  Eigen::VectorXd torqueFeedForward_;
  std::map<std::string, bool> envFlags_;

  /// randomization
  robot::InertialParameter defaultTorso_;
  std::bitset<4> suddenSlipOccurrence_;
  std::vector<std::string> footMaterials_;
  std::string groundMaterial_;

  /// observation
  std::vector<raisim::VecDyn> heightScan_;
  Eigen::MatrixXd scanPositions_;
  std::vector<std::vector<raisim::Visuals *>> scanDotVisuals_;

  /// core ptr
  raisim::Reward* rewards_;
  raisim::Curriculum* curriculums_;
  RandomHeightMapGenerator* terrainGenerator_;
  int terrainResetClk_;
  int terrainResetClkMax_;

  /// contact detection
  std::vector<raisim::Vec<2>> jointLimit_;
  std::vector<size_t> footIndices_;
  std::vector<size_t> footColBodyIndices_;
  std::vector<size_t> footFrameIndices_;
  std::vector<size_t> footInContact_;
  std::vector<raisim::Vec<3>> footPosCur_;
  std::vector<raisim::Vec<3>> footVelCur_;
  std::vector<raisim::Vec<3>> footCollisionOffset_;
  std::vector<raisim::Vec<4>> footCollisionShape_;
  std::vector<bool> contactStateCur_;

  /// reward specifics
  Eigen::Vector4d airTime_;
  Eigen::Vector4d stanceTime_;
  double airTimeScore_;

  double footSlippage_;
  double footClearance_;
  double haaJointNominalScore_;
  Eigen::Matrix<double, 3, 4> footGRF_;
  Eigen::VectorXd preJointVel_;
  Eigen::VectorXd nominalJointPosWeight_;
  std::vector<raisim::Vec<12>> pTargetSequence_;

  double terminalRewardCoeff_ = -15.;
  double max_time_            = 6.0;
  double episodeTimer_        = 0.0;

  /// jump mode state (0=prep, 1=push, 2=flight, 3=land)
  bool   jumpMode_                   = false;
  double kMaxHeight_                 = 0.8;   // target peak CoM height (m); set per episode by CommandCurriculum
  CommandCurriculum commandCurriculum_;
  int    jumpPhase_                  = 0;
  double phaseTimer_                 = 0.0;
  double prepReadyDuration_          = 0.0;
  double flightPersistDuration_      = 0.0;
  double maxBodyHeightAchieved_      = 0.0;
  double prevBodyLinVelZ_            = 0.0;
  double landingStableDuration_      = 0.0;  // all-feet stable contact duration in Phase 3
  bool   successTerminal_            = false; // set when landing stable enough → success
  int    jumpDoneReason_             = 0;    // 0=ongoing, 1=success, 2=fall, 4=flip
  int    lastJumpDoneReason_         = 0;    // saved at reset_env() before clear; survives auto-reset
  std::string terminalBodyName_      = "";   // body that triggered contact-loop terminal this episode
  std::string lastTerminalBodyName_  = "";   // saved at reset_env(); survives auto-reset
  static constexpr double kSuccessTerminalReward = 5.0;

  // ── Jump mode helpers ──────────────────────────────

  void getRollPitch(double &roll, double &pitch) const {
    roll  = std::atan2( rot_.e()(2,1),  rot_.e()(2,2));
    pitch = std::atan2(-rot_.e()(2,0),
                       std::sqrt(rot_.e()(2,1)*rot_.e()(2,1)
                               + rot_.e()(2,2)*rot_.e()(2,2)));
  }

  double getLeftRightAsymmetry() const {
    // gc_.tail(12): [LF_HAA, LF_HFE, LF_KFE, RF_HAA, RF_HFE, RF_KFE,
    //               LH_HAA, LH_HFE, LH_KFE, RH_HAA, RH_HFE, RH_KFE]
    double asym = 0.0;
    auto j = gc_.tail(12);
    asym += std::pow(j(0) + j(3), 2);   // LF_HAA + RF_HAA ~ 0
    asym += std::pow(j(6) + j(9), 2);   // LH_HAA + RH_HAA ~ 0
    asym += std::pow(j(1) - j(4), 2);   // LF_HFE ~ RF_HFE
    asym += std::pow(j(2) - j(5), 2);   // LF_KFE ~ RF_KFE
    asym += std::pow(j(7) - j(10), 2);  // LH_HFE ~ RH_HFE
    asym += std::pow(j(8) - j(11), 2);  // LH_KFE ~ RH_KFE
    return asym;
  }

  bool allFeetInContact() const {
    return contactStateCur_.size() == 4
        && contactStateCur_[0] && contactStateCur_[1]
        && contactStateCur_[2] && contactStateCur_[3];
  }

  bool allFeetAirborne() const {
    return footInContact_.empty();
  }

  bool anyFootInContact() const {
    return !footInContact_.empty();
  }

  double computeJointLimitPenalty() const {
    double penalty = 0.0;
    const double margin = 0.1;
    for (int i = 0; i < nJoints_; ++i) {
      double q    = gc_(7 + i);
      double qMin = jointLimit_[i + 6][0];
      double qMax = jointLimit_[i + 6][1];
      double dMin = q - qMin;
      double dMax = qMax - q;
      if (dMin < margin) penalty += std::pow(margin - dMin, 2);
      if (dMax < margin) penalty += std::pow(margin - dMax, 2);
    }
    return penalty;
  }

  // Forward-only phase transition helper.
  // Enforces monotonic invariant: nextPhase must be strictly greater than current jumpPhase_.
  // All phase-entry side effects (timer resets, state captures) are centralised here.
  // Phases: 0=prep, 1=push, 2=flight, 3=land
  void enterPhase(int nextPhase) {
    RSFATAL_IF(nextPhase <= jumpPhase_,
               "jump phase regression attempted: " << jumpPhase_ << " -> " << nextPhase)

    if (nextPhase == 2)
      maxBodyHeightAchieved_ = gc_(2);

    jumpPhase_             = nextPhase;
    phaseTimer_            = 0.0;
    flightPersistDuration_ = 0.0;
    prepReadyDuration_     = 0.0;
  }

  void updateJumpPhase() {
    phaseTimer_ += control_dt_;

    // Forward-only FSM: each block only evaluates whether to advance to the NEXT phase.
    // jumpPhase_ is never decremented; enterPhase() enforces this with a runtime check.
    // Phases: 0=prep, 1=push, 2=flight, 3=land

    if (jumpPhase_ == 0) {
      // 0 → 1 (prep → push): phase lasted ≥ 1.0 s AND all 4 feet in contact for ≥ 0.5 s
      prepReadyDuration_ = allFeetInContact() ? prepReadyDuration_ + control_dt_ : 0.0;
      if (phaseTimer_ >= 0.5 && prepReadyDuration_ >= 0.1)
        enterPhase(1);
    }
    else if (jumpPhase_ == 1) {
      // 1 → 2 (push → flight): all feet airborne for 0.02 s
      bool almostAirborne = allFeetAirborne();
      flightPersistDuration_ = almostAirborne
                             ? flightPersistDuration_ + control_dt_ : 0.0;
      if (flightPersistDuration_ > 0.02)
        enterPhase(2);
    }
    else if (jumpPhase_ == 2) {
      commandCurriculum_.accumulateFlightVel(gv_[0], gv_[1]);
      flightPersistDuration_ = anyFootInContact()
                             ? flightPersistDuration_ + control_dt_ : 0.0;
      if (flightPersistDuration_ > 0.02)
        enterPhase(3);
    }
    else if (jumpPhase_ == 3 && !successTerminal_) {
      // Success: all 4 feet stably in contact for 1.0 s
      landingStableDuration_ = allFeetInContact() ? landingStableDuration_ + control_dt_ : 0.0;
      if (landingStableDuration_ >= 1.0) { successTerminal_ = true; jumpDoneReason_ = 1; }
    }
  }

  void updateJumpReward() {
    // ── Phase presence indicators (1.0 while in phase, 0 otherwise; used for debug) ──
    rewards_->record("ph0_active", jumpPhase_ == 0 ? 1.0 : 0.0);
    rewards_->record("ph1_active", jumpPhase_ == 1 ? 1.0 : 0.0);
    rewards_->record("ph2_active", jumpPhase_ == 2 ? 1.0 : 0.0);
    rewards_->record("ph3_active", jumpPhase_ == 3 ? 1.0 : 0.0);

    // Episode termination diagnostics (coefficient 1e-4 → visible in wandb, negligible signal)
    rewards_->record("done_success", jumpDoneReason_ == 1 ? 1.0 : 0.0);
    rewards_->record("done_fall",    jumpDoneReason_ == 2 ? 1.0 : 0.0);

    // ── Phase 0: Preparation ──────────────────────────────────────────────────
    if (jumpPhase_ == 0) {
      double base_z_world = rot_.e()(2, 2);
      rewards_->record("ph0_prep_orientation",   std::exp(-46.0 * (1.0 - base_z_world)));
      rewards_->record("ph0_prep_foot_contact",  allFeetInContact() ? 1.0 : 0.0);
      rewards_->record("ph0_prep_crouch_pose", std::exp(-5.0 * (gc_.tail(nJoints_) - gc_crouch_.tail(nJoints_)).squaredNorm() / nJoints_));
    } else {
      rewards_->record("ph0_prep_orientation",  0.f);
      rewards_->record("ph0_prep_foot_contact", 0.f);
      rewards_->record("ph0_prep_crouch_pose",  0.f);
    }

    // ── Phase 1: Push-off ─────────────────────────────────────────────────────
    if (jumpPhase_ == 1) {
      double base_z_world = rot_.e()(2, 2);
      rewards_->record("ph1_push_orientation", std::exp(-46.0 * (1.0 - base_z_world)));
      double vz_clipped = std::min(std::max(0.0, gv_[2]), 1.5);
      rewards_->record("ph1_push_vert_vel_aligned", vz_clipped * std::exp(-8.20 * (1.0 - base_z_world)));
    } else {
      rewards_->record("ph1_push_orientation",      0.f);
      rewards_->record("ph1_push_vert_vel_aligned", 0.f);
    }

    // ── Phase 2: Flight ───────────────────────────────────────────────────────
    if (jumpPhase_ == 2) {
      maxBodyHeightAchieved_ = std::max(maxBodyHeightAchieved_, gc_[2]);
      double base_z_world = rot_.e()(2, 2);
      rewards_->record("ph2_flight_orientation", std::exp(-46.0 * (1.0 - base_z_world)));
      rewards_->record("ph2_flight_nominal_pose",
          std::exp(-5.0 * (gc_.tail(nJoints_) - gc_init_.tail(nJoints_)).squaredNorm() / nJoints_));
      { // ph2_flight_pose (ext_norm × sim_factor) and ph2_flight_area (f_area); vz<0 only
        double vz = gv_[2];
        if (vz < 0.0) {
          double body_z = gc_[2] - groundHeight_;
          double sum_fz = 0.0, sum_fz2 = 0.0;
          for (int i = 0; i < 4; ++i) {
            double fz = footPosCur_[i].e()[2];
            sum_fz += fz; sum_fz2 += fz * fz;
          }
          double mean_fz = sum_fz / 4.0;
          double ext_norm = std::max(0.0, std::min(1.0, (body_z - mean_fz - 0.11) / (0.54 - 0.11)));
          double var_fz = sum_fz2 / 4.0 - mean_fz * mean_fz;
          double sim_factor = std::exp(-100.0 * var_fz);
          // shoelace area: LF(0)→RF(1)→RH(3)→LH(2)
          double x0=footPosCur_[0].e()[0], y0=footPosCur_[0].e()[1];
          double x1=footPosCur_[1].e()[0], y1=footPosCur_[1].e()[1];
          double x2=footPosCur_[3].e()[0], y2=footPosCur_[3].e()[1];
          double x3=footPosCur_[2].e()[0], y3=footPosCur_[2].e()[1];
          double sp_area = 0.5 * std::abs((x0*y1-x1*y0)+(x1*y2-x2*y1)+(x2*y3-x3*y2)+(x3*y0-x0*y3));
          double f_area = std::exp(-100.0 * std::max(0.0, 0.27 - sp_area))
                        * std::exp(-10.0  * std::pow(std::max(0.0, sp_area - 0.40), 2.0));
          rewards_->record("ph2_flight_pose", ext_norm * sim_factor);
          rewards_->record("ph2_flight_area", f_area);
        } else {
          rewards_->record("ph2_flight_pose", 0.0);
          rewards_->record("ph2_flight_area", 0.0);
        }
      }
      { // Ballistic velocity tracking (world frame); ascending only (vz >= 0).
        // vz_req = sqrt(2g*(h_cmd-z)): the ideal ascending velocity at height z
        // for a trajectory that peaks at exactly h_cmd with vz=0.
        constexpr double kG = 9.81;
        double vz = gv_[2];
        if (vz >= 0.0) {
          double vz_req = std::sqrt(std::max(0.0, 2.0 * kG * (kMaxHeight_ - gc_[2])));
          double vx_err = gv_[0] - command_[0];
          double vy_err = gv_[1] - command_[1];
          double vz_err = vz - vz_req;
          double vel_err = vx_err*vx_err + vy_err*vy_err + vz_err*vz_err;
          double orient_gate = std::exp(-17.2 * (1.0 - base_z_world));  // 0.1 at 30deg tilt
          rewards_->record("ph2_flight_vel", std::exp(-4.0 * vel_err) * orient_gate);
        } else {
          rewards_->record("ph2_flight_vel", 0.0);
        }
      }
    } else {
      rewards_->record("ph2_flight_orientation",   0.f);
      rewards_->record("ph2_flight_nominal_pose",  0.f);
      rewards_->record("ph2_flight_pose",          0.f);
      rewards_->record("ph2_flight_area",          0.f);
      rewards_->record("ph2_flight_vel",           0.f);
    }

    // ── Phase 3: Land ─────────────────────────────────────────────────────────
    if (jumpPhase_ == 3) {
      double base_z_world = rot_.e()(2, 2);
      rewards_->record("ph3_land_orientation",   std::exp(-46.0 * (1.0 - base_z_world)));
      rewards_->record("ph3_land_foot_contact",  allFeetInContact() ? 1.0 : 0.0);
      rewards_->record("ph3_land_nominal_pose",  std::exp(-5.0 * (gc_.tail(nJoints_) - gc_init_.tail(nJoints_)).squaredNorm() / nJoints_));
    } else {
      rewards_->record("ph3_land_orientation",  0.f);
      rewards_->record("ph3_land_foot_contact", 0.f);
      rewards_->record("ph3_land_nominal_pose", 0.f);
    }
  }
};

thread_local std::mt19937 raisim::trainManager::gen_;

} // namespace raisim

#endif    // RSG_RAIBOT__TRAIN_MANAGER_HPP_
