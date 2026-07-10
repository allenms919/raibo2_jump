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
    gc_push_ = gc_init_;
    gc_push_.tail(nJoints_) <<  0.122173, 0.9599, -1.9199,   // LF: HAA=+7°, HFE=55°, KFE=-110°
                                -0.122173, 0.9599, -1.9199,   // RF: HAA=-7°, HFE=55°, KFE=-110°
                                 0.122173, 0.9599, -1.9199,   // LH: HAA=+7°, HFE=55°, KFE=-110°
                                -0.122173, 0.9599, -1.9199;   // RH: HAA=-7°, HFE=55°, KFE=-110°
    // RSI start pose for Flight-start episodes: just-left-the-ground configuration — legs still
    // extended from the push, not yet tucked into the gc_flight_ cruise pose. HAA flared outward 7°
    // (same convention as gc_push_/gc_flight_); HFE/KFE uniform across all four legs.
    gc_takeoff_ = gc_init_;
    gc_takeoff_.tail(nJoints_) <<  0.122173, 0.261799, -0.523599,   // LF: HAA=+7°, HFE=15°, KFE=-30°
                                  -0.122173, 0.261799, -0.523599,   // RF: HAA=-7°, HFE=15°, KFE=-30°
                                   0.122173, 0.261799, -0.523599,   // LH: HAA=+7°, HFE=15°, KFE=-30°
                                  -0.122173, 0.261799, -0.523599;   // RH: HAA=-7°, HFE=15°, KFE=-30°
    // RSI pose for Flight-start episodes. HAA flared outward (test pose): LF/LH +7°, RF/RH -7°.
    // HFE: LF/RF +25°, LH/RH +40°. KFE left at nominal (gc_init_'s -1.119672 rad, i.e. unchanged).
    gc_flight_ = gc_init_;
    gc_flight_.tail(nJoints_) <<  0.122173, 0.436332, -1.119672,   // LF: HAA=+7°, HFE=+25°, KFE unchanged
                                 -0.122173, 0.436332, -1.119672,   // RF: HAA=-7°, HFE=+25°, KFE unchanged
                                  0.122173, 0.698132, -1.119672,   // LH: HAA=+7°, HFE=+40°, KFE unchanged
                                 -0.122173, 0.698132, -1.119672;   // RH: HAA=-7°, HFE=+40°, KFE unchanged
    // RSI pose for Land-start episodes — same as flight pose for this test.
    gc_land_ = gc_flight_;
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
    asymObsDim_ = 16;  // critic-only privileged obs: body lin vel(3) + body height(1) + foot GRF(12); actor never sees these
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

    pTargetSequence_.resize(3);
    for (int i = 0; i < pTargetSequence_.size(); ++i) {
      pTargetSequence_[i] = gc_init_.tail(nJoints_);
    }

    num_accum_ = 0;
    footSlippage_ = 0.;
    footClearance_ = 0.;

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
    READ_YAML(double, jumpCommandDelayMin_, cfg["jump_command"]["delay_min"])
    READ_YAML(double, jumpCommandDelayMax_, cfg["jump_command"]["delay_max"])
    READ_YAML(double, noJumpProb_, cfg["jump_command"]["no_jump_prob"])

    // RSI start-phase ratio: [stand, push, flight, land] — normalized defensively in case it
    // doesn't sum to exactly 1 in cfg. Read as a string + stringYamlToVector (same pattern as
    // Curriculum.hpp), not native Yaml::Node sequence indexing — operator[](size_t) isn't actually
    // available in this build's linked Yaml library despite compiling (undefined symbol at runtime).
    std::vector<double> phaseRatioVec = stringYamlToVector(cfg["rsi"]["phase_ratio"].As<std::string>());
    RSFATAL_IF(phaseRatioVec.size() != 4, "rsi.phase_ratio must have exactly 4 entries [stand,push,flight,land]")
    for (int p = 0; p < 4; ++p)
      phaseRatio_[p] = phaseRatioVec[p];
    phaseRatio_ /= phaseRatio_.sum();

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

    // Snapshot phase/joint-stats/contact-info of the step that just ended, before RSI overwrites
    // jumpPhase_/gc_/gv_/gf_ below. VectorizedEnvironment::perAgentStep() calls reset() synchronously
    // inside env.step() whenever the episode terminates, so the live getters (getJumpPhase(),
    // getJointStats(), getPerJointStats(), getContactDebugInfo()) would otherwise return the freshly
    // RSI-sampled NEXT episode's state instead of this (terminal) step's — same class of bug that
    // lastJumpDoneReason_/lastTerminalBodyName_ above already guard against.
    lastJumpPhase_         = jumpPhase_;
    const auto jointStats  = getJointStats();
    lastMaxTorque_         = jointStats.first;
    lastMaxSpeed_          = jointStats.second;
    lastPerJointStats_     = getPerJointStats();
    lastContactDebugInfo_  = getContactDebugInfo();

    // Only Stand-start (startPhase_==0) episodes exercise the full Stand->Push->Flight->Land cycle
    // under the policy's own control end-to-end; Push/Flight/Land-start RSI episodes get a free
    // head start (injected crouch/takeoff velocity/already-airborne pose) that would inflate the
    // apparent success/quality rate without the policy having actually produced that height itself.
    // startPhase_ here still holds the value for the episode that just ended — it isn't reassigned
    // for the next episode until further down.
    if (jumpDoneReason_ != 0 && !noJumpEpisode_ && startPhase_ == 0)
      commandCurriculum_.recordEpisodeDone(jumpDoneReason_ == 1, maxBodyHeightAchieved_);

    airTime_.setZero();
    stanceTime_.setZero();

    // Sample this episode's command here (rather than in reset_cmd(), which now just reads it back)
    // so kMaxHeight_ is already known below when Flight-start RSI needs it to set takeoff velocity.
    commandCurriculum_.sampleCommand(gen_);
    kMaxHeight_ = commandCurriculum_.getHCmd();

    // RSI: sample which phase this episode starts in, from the configured ratio
    // [stand, push, flight, land] (phaseRatio_). jumpPhase_ is set directly here, bypassing
    // enterPhase() — so any phase-entry side effect enterPhase() would normally apply (jump
    // command delay, maxBodyHeightAchieved_, landStartPos_) is replicated below instead.
    {
      double u = uniformSampler(0.0, 1.0);
      double cum = 0.0;
      startPhase_ = 3;
      for (int p = 0; p < 4; ++p) {
        cum += phaseRatio_[p];
        if (u < cum) { startPhase_ = p; break; }
      }
    }
    jumpPhase_                   = startPhase_;  // determines this episode's success milestone (see isTerminalState)
    phaseTimer_                  = 0.0;
    episodeTimer_                = 0.0;
    flightPersistDuration_       = 0.0;
    maxBodyHeightAchieved_       = 0.0;
    prevBodyLinVelZ_             = 0.0;
    landingStableDuration_       = 0.0;
    episodeSucceeded_            = false;
    flightTooShortFail_          = false;
    jumpDoneReason_              = 0;

    // Stand is reached in exactly two ways: startPhase_==0 (RSI-Stand-start, sets jumpCommandDelay_ below)
    // and startPhase_==3 (Land-start, whose success milestone IS the eventual Stand->Push jump command,
    // set later in enterPhase() when the Land->Stand transition fires). Sample once here so both paths
    // share the same per-episode draw — otherwise the policy can always predict a jump follows every
    // Stand entry and starts pre-loading a crouch while nominally standing.
    noJumpEpisode_ = (startPhase_ == 0 || startPhase_ == 3) && (uniformSampler(0.0, 1.0) < noJumpProb_);

    gv_ = gv_init_;  // default: at rest — overridden below for Flight/Land RSI starts
    if (startPhase_ == 0) {          // Stand
      gc_ = gc_init_;
      jumpCommandDelay_ = noJumpEpisode_ ? (max_time_ + 1.0)   // never reached within the episode
                                         : uniformSampler(jumpCommandDelayMin_, jumpCommandDelayMax_);  // enterPhase(0) side effect
    } else if (startPhase_ == 1) {   // Push
      // Full crouch pose for every Push-start RSI episode (gc_push_'s fixed crouch: HFE 55deg,
      // KFE -2*HFE, HAA +-7deg flare) — reverted from the continuous 70/30 crouch-depth sampling.
      gc_ = gc_push_;
      pushMinHeight_ = 10.0;
    } else if (startPhase_ == 2) {   // Flight
      gc_ = gc_takeoff_;
      // Takeoff velocity (m/s) sampled uniformly between 1.5 and the ballistic velocity that would
      // exactly reach kMaxHeight_: v_max = sqrt(2g(h_cmd - 0.57)), 0.57m being the assumed body height
      // at the moment of takeoff. Upper bound guarantees at most kMaxHeight_ is reached; the lower
      // bound exposes shorter, gentler landings too instead of always coasting all the way up.
      gv_[2] = uniformSampler(1.5, std::sqrt(std::max(0.0, (kMaxHeight_ - 0.57) * 2.0 * 9.81)));
    } else {                         // Land
      gc_ = gc_flight_;
      // gv_ left at gv_init_ (zero) — Land-start episodes are meant to teach land->stand recovery
      // specifically, not impact absorption; the actual falling/impact behavior is learned through
      // Flight-start episodes falling under real gravity into their own Flight->Land transition.
    }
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
        // Noise around whichever RSI pose was just selected above, not always gc_init_ — otherwise
        // this would silently discard the crouch/flight/land pose and collapse back to nominal.
        double basePose = gc_[i + 7];
        while (true) {
          gc_[i + 7] = basePose + 0.3 * normDist_(gen_);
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

    // RSI phase-entry bookkeeping that enterPhase() would normally set — done here (post-placement)
    // rather than above, since it must reflect the final placed height/position, not the pre-shift pose.
    if (startPhase_ == 2) maxBodyHeightAchieved_ = gc_(2);  // Flight: track from the injected height
    if (startPhase_ == 3) landStartPos_          = gc_.head(2);  // Land: drift measured from here
    prevBodyHeight_ = gc_[2];  // must be post-placement too — placeAboveGround() shifts gc_[2] by an
                                // arbitrary foot-penetration offset; capturing it before that shift
                                // made ph1_push_crouch see a large, spurious first-step height delta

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

    // Command is sampled in reset_env() now (Flight-start RSI needs kMaxHeight_ for takeoff velocity
    // before reset_cmd() would otherwise run) — just read back what was already sampled.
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

    episodeTimer_ += control_dt_;

    /// jump mode phase update
    if (jumpMode_) updateJumpPhase();
    prevBodyLinVelZ_ = bodyLinearVel_[2];
  }

  void updateReward() {
    if (jumpMode_) {
      /// velocity tracking rewards (keep robot from yawing / drifting)
      // Positive quadratic error (was exp(-1.5*diff^2)) — sign now carried by the negative cfg
      // coefficient (-1.5 >> -1.5) instead of the raw value.
      rewards_->record("cmd_angular", std::pow(command_(2) - bodyAngularVel_(2), 2));
      /// locomotion rewards not recorded in jump mode (start at 0; never set nonzero)
      // rewards_->record("air_time",          0.f);
      /// universal regularizers
      { // Exponential torque risk: max over 12 joints; raw=1.0 at 60 Nm, raw=10.0 at 80 Nm; clipped at 15 (~83 Nm)
        constexpr double torque_scale = 35.265, torque_alpha = 0.05855;
        double tau_max = robot_->getGeneralizedForce().e().tail(nJoints_).cwiseAbs().maxCoeff();
        rewards_->record("basic_joint_torque", std::min(15.0, torque_alpha * (std::exp((tau_max * tau_max) / (torque_scale * torque_scale)) - 1.0))); }
      { // Exponential velocity risk: max over 12 joints; raw=1.0 at 20 rad/s, raw=0.336 at 16 rad/s; clipped at 15 (~28.5 rad/s)
        constexpr double vel_scale = 12.2, vel_alpha = 0.0730;
        double qd_max = gv_.tail(nJoints_).cwiseAbs().maxCoeff();
        rewards_->record("basic_joint_speed", std::min(15.0, vel_alpha * (std::exp((qd_max * qd_max) / (vel_scale * vel_scale)) - 1.0)));
      }
      rewards_->record("basic_smoothness",  std::min(15.0, (pTargetSequence_[0] - pTargetSequence_[1]).squaredNorm()));
      { // basic_haa_pos / basic_hfe_pos / basic_kfe_pos: per-joint-type deviation from the phase's target
        // pose (stand->gc_init_, push->gc_push_, flight->gc_flight_, land->gc_land_), mean over 4 legs,
        // measured against the phase target in every phase including Push (the old Push-phase dead
        // zone — zero inside [20°,60°] HFE / [-100°,-47°] KFE, quadratic outside — has been removed).
        // Stand phase gets a 10x weight on top of the coefficient in cfg.yaml: without it the policy was
        // learning to slowly crouch/pre-load a jump during Stand, since it can predict the jump command is
        // coming soon — the strict-standing requirement needs a much tighter tolerance in Stand specifically.
        // Flight phase gets a 5x weight to more strongly discourage bad-posture ascents (e.g. HAA tucking).
        const Eigen::VectorXd& gc_target = (jumpPhase_ == 0) ? gc_init_
                                          : (jumpPhase_ == 1) ? gc_push_
                                          : (jumpPhase_ == 2) ? gc_flight_
                                          : gc_land_;
        const double phaseWeight = (jumpPhase_ == 0) ? 10.0 : (jumpPhase_ == 2) ? 5.0 : 1.0;

        double haaScore = 0.0, hfeScore = 0.0, kfeScore = 0.0;
        for (int i = 0; i < 4; ++i) {
          double dHaa = gc_.tail(nJoints_)(3 * i)     - gc_target.tail(nJoints_)(3 * i);
          double dHfe = gc_.tail(nJoints_)(3 * i + 1) - gc_target.tail(nJoints_)(3 * i + 1);
          double dKfe = gc_.tail(nJoints_)(3 * i + 2) - gc_target.tail(nJoints_)(3 * i + 2);
          haaScore += dHaa * dHaa;
          hfeScore += dHfe * dHfe;
          kfeScore += dKfe * dKfe;
        }
        rewards_->record("basic_haa_pos", phaseWeight * haaScore / 4.0);
        rewards_->record("basic_hfe_pos", phaseWeight * hfeScore / 4.0);
        rewards_->record("basic_kfe_pos", phaseWeight * kfeScore / 4.0);
      }
      // Unified orientation reward — replaces the old per-phase ph0_stand/ph1_push/ph2_flight/
      // ph3_land _orientation terms; active every step, not phase-gated.
      rewards_->record("basic_orientation", std::exp(-46.0 * (1.0 - rot_.e()(2, 2))));
      // Linear (not quadratic) penalty on body roll/pitch angular velocity, active every phase.
      // bodyAngularVel_ is body-frame (same rotation as raibotController's obs angular-velocity
      // block): [0]=roll rate, [1]=pitch rate, [2]=yaw rate. raw = |roll_rate| + |pitch_rate|, so
      // 1 rad/s of roll alone (or pitch alone) gives raw=1.0.
      rewards_->record("basic_roll_pitch", std::abs(bodyAngularVel_[0]) + std::abs(bodyAngularVel_[1]));
      /// phase-specific jump rewards
      updateJumpReward();
      return;
    }

    Eigen::Vector3d command = command_;
    if (standingMode_) command.setZero();

    double hsPromotion = command.head(2).norm() > 1.5 ? 1.0 + 0.5 * std::pow(command.head(2).norm() - 1.5, 2) : 1.0;

    // rewards_->record("cmd_angular", std::exp(-1.5 * pow(command(2) - bodyAngularVel_(2), 2)));  // locomotion only
    // rewards_->record("air_time", airTimeScore_);  // locomotion only
    rewards_->record("basic_joint_torque", robot_->getGeneralizedForce().e().tail(nJoints_).squaredNorm());
    rewards_->record("basic_joint_speed", gv_.tail(12).squaredNorm());
    // rewards_->record("foot_slip", footSlippage_);  // locomotion only
    rewards_->record("basic_smoothness", (pTargetSequence_[0] - pTargetSequence_[1]).squaredNorm());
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

  // state: 44-dim [phase(2), orientation(3), ang_vel(3), joints(12), jvel(12), prev_action(12)]
  // (this is the per-step snapshot pushed into raibotController's history ring buffer — noise is
  // applied once here, at acquisition time, so every later replay of this frame sees the same value.)
  Eigen::VectorXd randomizeState(Eigen::VectorXd state) {
    if (envFlags_["observation_rand"]) {
      for (int i = 0; i < state.size(); ++i) {
        if (i < 2)  continue;                                                                                // phase (no noise)
        if (i < 5)  { state[i] += 0.03 * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // orientation
        if (i < 8)  { state[i] += 0.2  * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // angular vel
        if (i < 20) { state[i] += 0.05 * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // joint angles
        if (i < 32) { state[i] += 0.5  * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // joint velocities
        // i >= 32: previous action (no noise)
      }
      state.segment(2, 3) /= state.segment(2, 3).norm();
    }
    return state;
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

    /// privileged obs (critic-only, non-stacked, current frame): body lin vel, world frame (3) — gv_(0:3)
    /// directly, matching ph2_flight_vel's vx_err/vy_err (command_ vs gv_[0]/gv_[1] in world frame) and
    /// ph1_push_vert_vel_aligned/ph2_flight_vel's vz (gv_[2]), rather than bodyLinearVel_'s rotated frame
    /// + body height above ground (1) + foot GRF body frame 3D×4 feet (12) = 16
    asymObservation_ << gv_(0), gv_(1), gv_(2),
        gc_[2] - groundHeight_,
        footGRF_.col(0), footGRF_.col(1), footGRF_.col(2), footGRF_.col(3);
  }

  bool isTerminalState(float &terminalReward, raisim::HeightMap *heightMap=nullptr) {

    terminalReward = 0.f;

    // Success terminal: phase-dependent milestone reached (set by enterPhase(); see version2.md section 4)
    if (jumpMode_ && episodeSucceeded_ && !disableSuccessTerminal_) {
      terminalReward  = static_cast<float>(kSuccessTerminalReward);
      jumpDoneReason_ = 1;
      return true;
    }

    // Flight-too-short fail (set by enterPhase() at the Flight->Land transition; see there for why).
    if (jumpMode_ && flightTooShortFail_) {
      terminalReward  = static_cast<float>(terminalRewardCoeff_);
      jumpDoneReason_ = 7;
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

    // Body-height floor: crouching this low risks shank/body ground contact on real hardware —
    // targets the ~2cm-crouch exploit. Applies in every phase, not just Push: a landing impact that
    // compresses this low is just as unsafe as an exploited deep crouch. 0.2m is calibrated against
    // this project's own prior finding that 0.22m is where the shank stops touching the ground; the
    // nominal Push RSI pose (gc_push_) sits around 0.3m, comfortably above this floor.
    if (jumpMode_ && (gc_[2] - groundHeight_) < kCrouchHeightFloor_) {
      terminalReward  = static_cast<float>(terminalRewardCoeff_);
      jumpDoneReason_ = 5;
      return true;
    }

    // Push-phase timeout: closes off the "stand still in Push forever" local optimum — a real push
    // completes well under this (e.g. a 1.8m jump's Push phase lasted ~0.6s).
    if (jumpMode_ && jumpPhase_ == 1 && phaseTimer_ > kPushPhaseTimeout_) {
      terminalReward  = static_cast<float>(terminalRewardCoeff_);
      jumpDoneReason_ = 6;
      return true;
    }

    if (heightMap) {
      if (std::abs(gc_[0]) > (heightMap->getXSize() / 2) - 1.0 ||
      std::abs(gc_[1]) > (heightMap->getYSize() / 2) - 1.0) {
        return true;
      }
    }

    // Timeout: needed so evaluate() (which has no Python-side env.reset()) terminates episodes.
    // Tolerance matches reset_env()'s safety-net check — episodeTimer_ is a float sum of control_dt_
    // increments and lands a hair under max_time_ at the nominal last step (e.g. 5.9999999999999165
    // vs 6.0), so a strict >= never fires within n_steps and the auto-reset gets skipped by one step.
    if (episodeTimer_ >= max_time_ - 0.5 * control_dt_) {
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

  // "Last" snapshots of phase/joint-stats/contact-info — taken in reset_env() before the RSI
  // overwrite, so callers get the terminal step's real values even when this step also triggered
  // the VectorizedEnvironment auto-reset (see reset_env() comment for why the live getters can't).
  int getLastJumpPhase() const { return lastJumpPhase_; }
  std::pair<double, double> getLastJointStats() const { return {lastMaxTorque_, lastMaxSpeed_}; }
  std::vector<double> getLastPerJointStats() const { return lastPerJointStats_; }
  std::string getLastContactDebugInfo() const { return lastContactDebugInfo_; }

  // Returns (max |torque| Nm, max |speed| rad/s) over 12 joints from the last completed step.
  // Called from debug.py after env.step() for TensorBoard logging.
  std::pair<double, double> getJointStats() const {
    double max_torque = gf_.tail(nJoints_).cwiseAbs().maxCoeff();
    double max_speed  = gv_.tail(nJoints_).cwiseAbs().maxCoeff();
    return {max_torque, max_speed};
  }

  std::vector<double> getPerJointStats() const {
    std::vector<double> out(2 * nJoints_);
    auto tau = gf_.tail(nJoints_).cwiseAbs();
    auto vel = gv_.tail(nJoints_).cwiseAbs();
    for (int i = 0; i < nJoints_; ++i) {
      out[i]           = tau[i];
      out[nJoints_ + i] = vel[i];
    }
    return out;
  }

  void setFixedCommand(double h, double vx, double vy) {
    commandCurriculum_.setFixedCommand(h, vx, vy);
  }

  // [TEST] tester.py support — free-running policy playback outside the train/eval loop.
  // Reaching the phase-dependent success milestone shouldn't end a long free-run episode;
  // the operator wants to watch many jump cycles back-to-back in one continuous episode.
  void setDisableSuccessTerminal(bool disable) { disableSuccessTerminal_ = disable; }

  // Suppresses the automatic Stand->Push transition (the randomly-timed jump_command countdown)
  // so Stand persists until the operator explicitly forces Push via forceJumpPhase(1) — the whole
  // point of tester.py's phase controls is deciding *when* the jump happens, not having it fire on
  // a random timer. Push->Flight->Land->Stand stay physics-driven and are unaffected.
  void setDisableAutoJumpCommand(bool disable) { disableAutoJumpCommand_ = disable; }

  // Live jumpDoneReason_ (not the lastJumpDoneReason_ snapshot returned by getJumpDoneReason()).
  // lastJumpDoneReason_ is only refreshed inside reset_env(), which tester.py deliberately never
  // triggers automatically (see VectorizedEnvironment::setAutoReset) — so the snapshot would stay
  // stale at whatever it was for a previous episode. Read this instead once autoReset is disabled.
  int getLiveJumpDoneReason() const { return jumpDoneReason_; }

  // Force jumpPhase_ directly, bypassing enterPhase()'s cyclic-adjacency legality check — lets a
  // human operator jump straight to any phase mid-episode to probe it in isolation. Mirrors the
  // phase-entry side effects enterPhase() applies for phases that need them (maxBodyHeightAchieved_
  // for Flight, landStartPos_ for Land, a fresh jumpCommandDelay_ for Stand); episodeSucceeded_ /
  // jumpDoneReason_ bookkeeping is intentionally skipped since the success terminal is disabled
  // whenever this is used.
  void forceJumpPhase(int phase) {
    jumpPhase_             = phase;
    phaseTimer_            = 0.0;
    flightPersistDuration_ = 0.0;
    landingStableDuration_ = 0.0;
    if (phase == 0) jumpCommandDelay_      = uniformSampler(jumpCommandDelayMin_, jumpCommandDelayMax_);
    if (phase == 1) pushMinHeight_ = 10.0;
    if (phase == 2) maxBodyHeightAchieved_ = gc_(2);
    if (phase == 3) landStartPos_          = gc_.head(2);
  }

  void curriculumUpdate() {
    rewards_->applyCurriculum("basic_joint_torque",   curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_joint_speed",    curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_smoothness",     curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_haa_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_hfe_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_kfe_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_orientation",     curriculums_->operator[]("correction"));
    rewards_->applyCurriculum("basic_roll_pitch",      curriculums_->operator[]("near_zero_start"));

    if (jumpMode_) {
      double cf = curriculums_->operator[]("correction");
      rewards_->applyCurriculum("cmd_angular",                  cf);
      /// Phase 0 — Stand
      rewards_->applyCurriculum("ph0_stand_foot_contact",        cf);
      /// Phase 1 — Push-off
      rewards_->applyCurriculum("ph1_push_vert_vel_aligned",    curriculums_->operator[]("correction"));
      rewards_->applyCurriculum("ph1_push_crouch",               curriculums_->operator[]("correction"));
      /// Phase 2 — Flight
      // rewards_->applyCurriculum("ph2_flight_increment",         cf);  // commented out, see updateJumpReward()
      rewards_->applyCurriculum("ph2_flight_vel",               cf);
      /// Phase 3 — Land
      rewards_->applyCurriculum("ph3_land_foot_contact",        cf);
      rewards_->applyCurriculum("ph3_land_position",            cf);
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
  Eigen::VectorXd gc_push_;
  Eigen::VectorXd gc_takeoff_; // RSI start pose for Flight-start episodes (just-left-the-ground configuration)
  Eigen::VectorXd gc_flight_;  // Flight-phase reward target pose; also the RSI start pose for Land-start episodes
  Eigen::VectorXd gc_land_;    // Land-phase reward target pose (currently == gc_flight_)
  Eigen::Vector4d phaseRatio_ = {0.0, 1.0, 0.0, 0.0};  // RSI start-phase ratio [stand,push,flight,land]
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
  Eigen::Matrix<double, 3, 4> footGRF_;
  std::vector<raisim::Vec<12>> pTargetSequence_;

  double terminalRewardCoeff_ = -15.;
  double max_time_            = 6.0;
  double episodeTimer_        = 0.0;

  /// jump mode state (0=stand, 1=push, 2=flight, 3=land) — cyclic FSM: 0->1->2->3->0->...
  bool   jumpMode_                   = false;
  double kMaxHeight_                 = 0.8;   // target peak CoM height (m); set per episode by CommandCurriculum
  CommandCurriculum commandCurriculum_;
  int    jumpPhase_                  = 0;
  static constexpr int kNextPhase_[4] = {1, 2, 3, 0};  // cyclic adjacency: legal successor of each phase
  double phaseTimer_                 = 0.0;
  double jumpCommandDelay_           = 0.0;  // sampled on entering Stand: seconds until jump command fires
  double jumpCommandDelayMin_        = 1.0;
  double jumpCommandDelayMax_        = 4.0;
  double noJumpProb_                 = 0.0;  // fraction of Stand-reaching episodes (startPhase_ 0 or 3) that never get a jump command
  bool   noJumpEpisode_              = false; // sampled once per episode when startPhase_ is 0 or 3; forces jumpCommandDelay_ past max_time_
  double pushMinHeight_              = 10.0;  // running min body height so far this Push visit (10.0 = "not yet observed" sentinel); latches ph1_push_crouch off / ph1_push_vert_vel_aligned on once it drops below 0.33
  double flightPersistDuration_      = 0.0;
  double maxBodyHeightAchieved_      = 0.0;
  double prevBodyLinVelZ_            = 0.0;
  double prevBodyHeight_             = 0.0;  // gc_[2] as of the last updateReward() call — for ph2_flight_increment
  double landingStableDuration_      = 0.0;  // all-feet stable contact duration in Phase 3
  Eigen::Vector2d landStartPos_      = Eigen::Vector2d::Zero();  // body XY at Ph3 entry
  // RSI is not yet implemented: startPhase_ is always 1 (Push) for now, matching the old crouch-reset
  // behavior. Once RSI samples a random starting phase, this generalizes with no further changes here.
  int    startPhase_                 = 1;    // phase this episode began in — determines the success milestone
  bool   episodeSucceeded_           = false; // set once this episode's phase-dependent success milestone is reached
  bool   disableSuccessTerminal_     = false; // [TEST] tester.py: see setDisableSuccessTerminal()
  bool   disableAutoJumpCommand_     = false; // [TEST] tester.py: see setDisableAutoJumpCommand()
  int    jumpDoneReason_             = 0;    // 0=ongoing, 1=success, 2=fall, 3=timeout, 4=flip, 5=crouch-too-low, 6=push-timeout, 7=flight-too-short
  int    lastJumpDoneReason_         = 0;    // saved at reset_env() before clear; survives auto-reset
  std::string terminalBodyName_      = "";   // body that triggered contact-loop terminal this episode
  std::string lastTerminalBodyName_  = "";   // saved at reset_env(); survives auto-reset
  int    lastJumpPhase_              = 0;    // phase of the step that just ended; saved at reset_env(), survives auto-reset
  double lastMaxTorque_              = 0.0;  // ditto, for getJointStats()
  double lastMaxSpeed_               = 0.0;
  std::vector<double> lastPerJointStats_;    // ditto, for getPerJointStats()
  std::string lastContactDebugInfo_  = "";   // ditto, for getContactDebugInfo()
  static constexpr double kSuccessTerminalReward = 5.0;
  static constexpr double kCrouchHeightFloor_    = 0.2;  // m — see isTerminalState()
  static constexpr double kPushPhaseTimeout_     = 1.25; // s — see isTerminalState()
  static constexpr double kPushPhaseMinDuration_ = 0.08; // s (8 steps @ control_dt_=0.01) — see updateJumpPhase(); floor on Push before Push->Flight can fire
  static constexpr double kPushRewardHeightFull_ = 0.3;  // m — see updateJumpReward(); min-height <= this gives full (1.0) scale on ph1_push_vert_vel_aligned
  static constexpr double kMinFlightDuration_    = 0.28; // s (28 steps @ control_dt_=0.01) — see enterPhase()/isTerminalState(); floor on Flight before Flight->Land is allowed to succeed
  bool   flightTooShortFail_         = false; // set by enterPhase() when Flight->Land fires before kMinFlightDuration_; consumed and cleared by isTerminalState()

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

  // Cyclic phase transition helper: 0(Stand) -> 1(Push) -> 2(Flight) -> 3(Land) -> 0(Stand) -> ...
  // Enforces the fixed-cycle invariant via kNextPhase_: nextPhase must be the one legal successor
  // of jumpPhase_, nothing else (no skips, no reversals — same spirit as V1's monotonic guard, but
  // generalized to a cycle instead of a line since 3->0 is now a required transition, not a regression).
  // All phase-entry side effects (timer resets, state captures) are centralised here.
  void enterPhase(int nextPhase) {
    RSFATAL_IF(nextPhase != kNextPhase_[jumpPhase_],
               "illegal jump phase transition attempted: " << jumpPhase_ << " -> " << nextPhase)

    if (nextPhase == 1)
      pushMinHeight_ = 10.0;
    if (nextPhase == 2)
      maxBodyHeightAchieved_ = gc_(2);
    if (nextPhase == 3) {
      landStartPos_          = gc_.head(2);
      // Flight-too-short fail: enterPhase(3) is only ever reached from jumpPhase_==2 (kNextPhase_
      // enforces this), so phaseTimer_ here is exactly the just-completed Flight visit's duration.
      // Closes an exploit where the policy skips through Flight almost immediately (near-zero apex)
      // just to reach Land's high per-step reward without earning a real jump. Land-start (RSI)
      // episodes never call enterPhase() to reach phase 3, so they're unaffected — the check only
      // fires for a Land actually reached by way of a genuine Flight visit.
      if (phaseTimer_ < kMinFlightDuration_)
        flightTooShortFail_ = true;
    }
    if (nextPhase == 0)
      // noJumpEpisode_ is sampled once at reset_env() for startPhase_ 0 or 3; this transition (Land->Stand)
      // is only reachable mid-episode by a Land-start (startPhase_==3) episode, since non-Land-start
      // episodes terminate on success at the moment they reach this same 3->0 transition.
      jumpCommandDelay_      = noJumpEpisode_ ? (max_time_ + 1.0)
                                              : uniformSampler(jumpCommandDelayMin_, jumpCommandDelayMax_);

    // Phase-dependent episode success (RSI success redesign, see version2.md section 4):
    // an episode that started in Land (startPhase_==3) succeeds when it gets through the *next*
    // jump command (0->1); an episode that started anywhere else succeeds on its *next* landing (3->0).
    if (!episodeSucceeded_ &&
        ((startPhase_ == 3 && jumpPhase_ == 0 && nextPhase == 1) ||
         (startPhase_ != 3 && jumpPhase_ == 3 && nextPhase == 0))) {
      episodeSucceeded_ = true;
      jumpDoneReason_   = 1;
    }

    jumpPhase_             = nextPhase;
    phaseTimer_            = 0.0;
    flightPersistDuration_ = 0.0;
    landingStableDuration_ = 0.0;
  }

  void updateJumpPhase() {
    phaseTimer_ += control_dt_;

    // Cyclic FSM: each block only evaluates whether to advance to the one legal next phase.
    // enterPhase() enforces the cycle order; this function only decides *when* to call it.

    if (jumpPhase_ == 0) {
      // 0 → 1 (Stand → Push): jump command fires after a bounded random delay, sampled on entry to
      // Stand — unless tester.py has disabled this, in which case Stand only ends via forceJumpPhase().
      if (!disableAutoJumpCommand_ && phaseTimer_ >= jumpCommandDelay_)
        enterPhase(1);
    }
    else if (jumpPhase_ == 1) {
      // 1 → 2 (Push → Flight): all feet airborne for 0.02 s, but never before phaseTimer_ reaches
      // kPushPhaseMinDuration_ (8 steps / 0.08s) — closes an exploit where the policy skipped a
      // genuine push by going airborne almost immediately (2-4 steps in). Even the earliest jumps
      // found during training took >=10 steps of Push, so this floor doesn't block real discovery;
      // it also sits within the 8-frame history window the actor already sees, so the state should
      // be well-observed at every point this gate could matter.
      bool almostAirborne = allFeetAirborne();
      flightPersistDuration_ = almostAirborne
                             ? flightPersistDuration_ + control_dt_ : 0.0;
      if (flightPersistDuration_ > 0.02 && phaseTimer_ >= kPushPhaseMinDuration_)
        enterPhase(2);
    }
    else if (jumpPhase_ == 2) {
      commandCurriculum_.accumulateFlightVel(gv_[0], gv_[1]);
      flightPersistDuration_ = anyFootInContact()
                             ? flightPersistDuration_ + control_dt_ : 0.0;
      if (flightPersistDuration_ > 0.02)
        enterPhase(3);
    }
    else if (jumpPhase_ == 3) {
      // 3 → 0 (Land → Stand): all 4 feet stably in contact for 0.5 s. Lowered from 1.0s — Land's
      // per-step reward (mean > 4) made a long Land phase an easy, low-risk ~400-reward payout,
      // which could outcompete the higher-variance, higher-risk Push/Flight route to the same
      // terminal — cutting Land's duration in half directly shrinks that payout.
      landingStableDuration_ = allFeetInContact() ? landingStableDuration_ + control_dt_ : 0.0;
      if (landingStableDuration_ >= 0.5)
        enterPhase(0);
    }
  }

  void updateJumpReward() {

    // ── Phase 0: Stand ────────────────────────────────────────────────────────
    if (jumpPhase_ == 0) {
      rewards_->record("ph0_stand_foot_contact",  allFeetInContact() ? 1.0 : 0.0);
    } else {
      rewards_->record("ph0_stand_foot_contact", 0.f);
    }

    // ── Phase 1: Push-off ─────────────────────────────────────────────────────
    if (jumpPhase_ == 1) {
      // Shared crouch-threshold latch: pushMinHeight_ (reset to the 10.0 sentinel on every entry to
      // Push) tracks the running minimum height so far this visit. Checking it before updating below
      // reflects "ever reached below 0.33 before this step" — the step that first crosses the
      // threshold still counts as "not yet crossed" for gating purposes below.
      bool everBelowCrouchThresh = pushMinHeight_ < 0.33;

      // Squared vz (07-08-21-54-33 form), but without that version's crouch-height scaling. Gated to
      // only activate once the body has ever gone below 0.33m this Push visit — rewards the push-off
      // itself, not any vertical velocity picked up before a genuine crouch is reached.
      double base_z_world = rot_.e()(2, 2);
      double vz_clipped = std::min(std::max(0.0, gv_[2]), 2.0);   // clip under 2.0 m/s vertical
      double vertVelReward = everBelowCrouchThresh
                            ? vz_clipped * vz_clipped * std::exp(-17.2 * (1.0 - base_z_world)) : 0.0;
      rewards_->record("ph1_push_vert_vel_aligned", vertVelReward);

      // Descent-to-crouch shaping: rewards height loss each step while descending (vz < 0), but
      // only until the body has ever gone below 0.33m this Push visit — a latch, not a per-step
      // threshold check, so it doesn't reactivate if the body rises back above 0.33m before Push
      // ends.
      double heightDecrement = std::max(0.0, prevBodyHeight_ - gc_[2]);
      double crouchReward = (!everBelowCrouchThresh && gv_[2] < 0.0) ? heightDecrement : 0.0;
      rewards_->record("ph1_push_crouch", crouchReward);
      pushMinHeight_ = std::min(pushMinHeight_, gc_[2]);
    } else {
      rewards_->record("ph1_push_vert_vel_aligned", 0.f);
      rewards_->record("ph1_push_crouch", 0.f);
    }

    // ── Phase 2: Flight ───────────────────────────────────────────────────────
    if (jumpPhase_ == 2) {
      maxBodyHeightAchieved_ = std::max(maxBodyHeightAchieved_, gc_[2]);
      // { // Reward proportional to height gained this step, only while ascending and below the fixed
      //   // target height — commented out (switched back to ph2_flight_vel): unlike flight_vel, this
      //   // term isn't gated on orientation, so it kept paying out during the high-vz start of Flight
      //   // even while the robot tucked HAA inward — basic_haa_pos's penalty couldn't outweigh it.
      //   constexpr double kFlightTargetHeight = 2.5;
      //   double height_increment = (gc_[2] < kFlightTargetHeight) ? std::max(0.0, gc_[2] - prevBodyHeight_) : 0.0;
      //   rewards_->record("ph2_flight_increment", height_increment);
      // }
      { // Ballistic velocity tracking (world frame); ascending only (vz >= 0); orientation-gated so
        // bad-posture ascents (e.g. HAA tucked inward) don't collect this reward.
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
          double orient_gate = std::exp(-17.2 * (1.0 - rot_.e()(2, 2)));  // 0.1 at 30deg tilt
          rewards_->record("ph2_flight_vel", std::exp(-4.0 * vel_err) * orient_gate);
        } else {
          rewards_->record("ph2_flight_vel", 0.0);
        }
      }
    } else {
      // rewards_->record("ph2_flight_increment",     0.f);  // commented out, see above
      rewards_->record("ph2_flight_vel",           0.f);
    }
    prevBodyHeight_ = gc_[2];

    // ── Phase 3: Land ─────────────────────────────────────────────────────────
    if (jumpPhase_ == 3) {
      rewards_->record("ph3_land_foot_contact",  allFeetInContact() ? 1.0 : 0.0);
      { // Horizontal drift from landing point: quadratic penalty on distance squared
        double dx = gc_[0] - landStartPos_[0];
        double dy = gc_[1] - landStartPos_[1];
        rewards_->record("ph3_land_position", dx*dx + dy*dy);
      }
    } else {
      rewards_->record("ph3_land_foot_contact", 0.f);
      rewards_->record("ph3_land_position",     0.f);
    }
  }
};

thread_local std::mt19937 raisim::trainManager::gen_;

} // namespace raisim

#endif    // RSG_RAIBOT__TRAIN_MANAGER_HPP_
