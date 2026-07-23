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
    simulationPerControl_ = static_cast<int>(control_dt_ / simulation_dt_ + 1e-10);
    realizedControlDt_ = control_dt_;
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
    // HFE: nominal standing value (gc_init_'s 0.559836 rad, uniform across all 4 legs — 07-17,
    // was 25°/40° front/hind asymmetric; user's hypothesis was that front/hind HFE asymmetry in
    // this pose itself was contributing to the Land-collapse/single-leg-buckle pattern, not just a
    // reward-shaping issue). KFE left at nominal (gc_init_'s -1.119672 rad, i.e. unchanged).
    gc_flight_ = gc_init_;
    gc_flight_.tail(nJoints_) <<  0.122173, 0.559836, -1.119672,   // LF: HAA=+7°, HFE=nominal, KFE unchanged
                                 -0.122173, 0.559836, -1.119672,   // RF: HAA=-7°, HFE=nominal, KFE unchanged
                                  0.122173, 0.559836, -1.119672,   // LH: HAA=+7°, HFE=nominal, KFE unchanged
                                 -0.122173, 0.559836, -1.119672;   // RH: HAA=-7°, HFE=nominal, KFE unchanged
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
    asymObsDim_ = 18;  // critic-only privileged obs: body lin vel(3) + body height(1) + foot GRF(12) + jump phase 2-bit Gray code(2); actor never sees these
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

    // Bug 4, second attempt (07-21): getGeneralizedForce() unconditionally clamps to RaiSim's own
    // URDF actuation limit (±90.86 Nm) before returning, with no way to ever read an unclamped
    // value — so no scheme built on reading it back (subtracting out a previous correction, or even
    // temporarily zeroing tauFF_ and reading "pure" PD) can be trusted once the true PD demand
    // exceeds that limit, which happens routinely during aggressive push-off (confirmed via the
    // per-joint signed CSV: driving-quadrant readings pinned exactly at 90.8558 across multiple
    // joints/steps even after the zero-and-read fix). Real fix: stop relying on getGeneralizedForce()
    // being trustworthy near the limit at all — raise RaiSim's own clamp to something no realistic
    // PD demand will ever reach, so simulate_motor_specs's own motor::getSaturatedTorqueAtMotorSpeed()
    // correction (flat 80 Nm / taper to 30 rad/s) is the sole real enforcement, exactly as intended.
    //
    // Decoupled from simulate_motor_specs (07-24): always applied now, value read from cfg, instead
    // of hardcoded 1000 and gated on the MOR flag. This lets simulate_motor_specs be turned off (no
    // MOR clip at all) while independently raising this limit — e.g. to 200 or 1000 — specifically to
    // observe how far the *true*, unclipped PD demand actually exceeds the assumed ~90 Nm real
    // hardware limit, without RaiSim's own default URDF clamp masking the true peak. Defaults to
    // 1000.0 (this project's prior hardcoded value) if the key is missing, so old checkpoint
    // cfg.yaml copies (debug.py/tester.py reload) don't RSFATAL on it.
    double urdfActuationLimitNm = cfg["urdf_actuation_limit"].template As<double>(1000.0);
    Eigen::VectorXd actuationLimit = Eigen::VectorXd::Constant(gvDim_, urdfActuationLimitNm);
    robot_->setActuationLimits(actuationLimit, -actuationLimit);

    commandCurriculum_.init(cfg["command"]);

    terrainGenerator_ = terrainGenerator;
    terrainResetClk_ = 0;
    READ_YAML(int, terrainResetClkMax_, cfg["terrain_reset_n"])
    READ_YAML(double, max_time_, cfg["max_time"])
    READ_YAML(double, jumpCommandDelayMin_, cfg["jump_command"]["delay_min"])
    READ_YAML(double, jumpCommandDelayMax_, cfg["jump_command"]["delay_max"])
    READ_YAML(double, noJumpProb_, cfg["jump_command"]["no_jump_prob"])

    // RSI start-phase ratio: [push, flight, land] — normalized defensively in case it doesn't sum to
    // exactly 1 in cfg. Stand is no longer an RSI start phase (07-15): on real hardware there is no
    // contact sensing, so the deployed system can't detect Flight->Land or run a Land->Stand recovery
    // itself — the actual deployment plan is default-controller -> switch to jump policy -> immediate
    // Push -> Flight -> Land -> switch back to default controller, then repeat from scratch for the
    // next jump. There is never a Land->Stand transition executed by this policy in that plan, so
    // training no longer needs to sample a Stand-start RSI episode at all. Read as a string +
    // stringYamlToVector (same pattern as Curriculum.hpp), not native Yaml::Node sequence indexing —
    // operator[](size_t) isn't actually available in this build's linked Yaml library despite
    // compiling (undefined symbol at runtime).
    std::vector<double> phaseRatioVec = stringYamlToVector(cfg["rsi"]["phase_ratio"].As<std::string>());
    RSFATAL_IF(phaseRatioVec.size() != 3, "rsi.phase_ratio must have exactly 3 entries [push,flight,land] — stand is no longer an RSI start phase")
    for (int p = 0; p < 3; ++p)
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

    // Only Push-start episodes that began from the standing pose (gc_init_, not gc_push_) exercise
    // the full Push->Flight->Land cycle under the policy's own control end-to-end, starting from a
    // pose the policy had to crouch out of itself; Push-from-crouch/Flight/Land-start RSI episodes
    // get a free head start (already crouched / injected takeoff velocity / already-airborne pose)
    // that would inflate the apparent success/quality rate without the policy having actually
    // produced that height itself. (07-15: there is no Stand-start RSI anymore, so this gate moved
    // from startPhase_==0 to this narrower Push-from-stand-pose condition — see create()'s RSI
    // comment for why Stand-start was dropped.) startPhase_/pushStartFromStandPose_ here still hold
    // the values for the episode that just ended — they aren't reassigned for the next episode until
    // further down.
    if (jumpDoneReason_ != 0 && !noJumpEpisode_ && startPhase_ == 1 && pushStartFromStandPose_)
      commandCurriculum_.recordEpisodeDone(jumpDoneReason_ == 1, maxBodyHeightAchieved_);
    // Land-discovery curriculum (07-20): tracked against Flight-start episodes specifically, a
    // separate population from the push-height gate above — see commandCurriculum.hpp's
    // recordFlightEpisodeDone()/advanceTakeoffVz().
    if (jumpDoneReason_ != 0 && startPhase_ == 2)
      commandCurriculum_.recordFlightEpisodeDone(jumpDoneReason_ == 1);

    airTime_.setZero();
    stanceTime_.setZero();

    // Sample this episode's command here (rather than in reset_cmd(), which now just reads it back)
    // so kMaxHeight_ is already known below when Flight-start RSI needs it to set takeoff velocity.
    commandCurriculum_.sampleCommand(gen_);
    kMaxHeight_ = commandCurriculum_.getHCmd();

    // RSI: sample which phase this episode starts in, from the configured ratio [push, flight, land]
    // (phaseRatio_) — never Stand (07-15; see create()'s RSI comment for why). jumpPhase_ is set
    // directly here, bypassing enterPhase() — so any phase-entry side effect enterPhase() would
    // normally apply (jump command delay, maxBodyHeightAchieved_) is replicated below
    // instead.
    //
    // Once CommandCurriculum's lim_h has advanced past 0 at least once, RSI is fixed to Push-from-
    // standing-pose only (mentor feedback, 07-10, adapted 07-15 for the no-Stand-start redesign):
    // lim_h only advances from a passing eval that specifically requires a genuine Push-from-stand-
    // pose cycle (see recordEpisodeDone()'s startPhase_==1 && pushStartFromStandPose_ gate), so the
    // other RSI starts (Push-from-crouch, Flight, Land) have already done their job of bootstrapping
    // discovery by that point. lim_h_ is inline static (shared across envs) and monotonically
    // non-decreasing, so this is a one-way switch, not a per-step check.
    bool forcePushFromStand = commandCurriculum_.getLimH() > 0.0;
    if (forcePushFromStand) {
      startPhase_ = 1;
    } else {
      double u = uniformSampler(0.0, 1.0);
      double cum = 0.0;
      startPhase_ = 3;
      for (int p = 1; p < 4; ++p) {
        cum += phaseRatio_[p - 1];
        if (u < cum) { startPhase_ = p; break; }
      }
    }
    jumpPhase_                   = startPhase_;  // determines this episode's success milestone (see isTerminalState)
    phaseTimer_                  = 0.0;
    episodeTimer_                = 0.0;
    flightPersistDuration_       = 0.0;
    maxBodyHeightAchieved_       = 0.0;
    prevWorldVz_                 = 0.0;
    landingStableDuration_       = 0.0;
    episodeSucceeded_            = false;
    flightTooShortFail_          = false;
    jumpDoneReason_              = 0;
    pushStartFromStandPose_      = false;  // only meaningful when startPhase_==1; set below in that branch
    descendingFlightStart_       = false;  // retired 07-20 — never set true anymore, see its declaration comment

    // Land-start (startPhase_==3) episodes' success milestone is simply reaching Stand (07-15 — see
    // create()'s RSI comment: there is no Land->Stand->Push cycle in the deployment plan, so no
    // subsequent jump command is needed for success anymore, just the landing itself). jumpCommandDelay_
    // is still sampled here as an enterPhase(0)-equivalent side effect for consistency, even though the
    // episode terminates on success before it could ever elapse.
    noJumpEpisode_ = (startPhase_ == 3) && (uniformSampler(0.0, 1.0) < noJumpProb_);

    gv_ = gv_init_;  // default: at rest — overridden below for Flight/Land RSI starts
    if (startPhase_ == 1) {   // Push
      // Push-start RSI pose mix: kPushStandFrac_ begin from standing (gc_init_) — so the policy must
      // initiate its own crouch — and the rest from the full crouch (gc_push_'s fixed pose: HFE 55deg,
      // KFE -2*HFE, HAA +-7deg flare) to directly practice the push-off itself. Standing-start was
      // reintroduced 07-14 — crouch discovery wasn't happening because it could only be learned after
      // standing had already been mastered; mixing in standing-start Push episodes lets crouch-initiation
      // be practiced without waiting on that. pushStartFromStandPose_ records whether this episode got
      // the standing pose specifically — CommandCurriculum recording above keys off it. Once
      // forcePushFromStand kicks in (lim_h has advanced), standing pose is unconditional — no more
      // crouch-pose Push starts at that point, matching the earlier Push-from-crouch/Flight/Land RSI
      // having already served its bootstrapping purpose. (The gc_pushShallow_ partial-crouch option
      // was retired 07-15 — no longer needed once the gv_[2]>0 Push->Flight condition removal fixed
      // the free-fall exploit it was meant to help avoid.)
      pushStartFromStandPose_ = forcePushFromStand || (uniformSampler(0.0, 1.0) < kPushStandFrac_);
      gc_ = pushStartFromStandPose_ ? gc_init_ : gc_push_;
      pushMinHeight_ = 10.0;
    } else if (startPhase_ == 2) {   // Flight
      // Land-discovery curriculum (07-20), replacing the old 07-17 50/50 ascending-takeoff/
      // descending-mid-flight split: every Flight-start episode now begins at takeoff, with the
      // vertical launch speed itself under curriculum (CommandCurriculum::takeoffVz_) instead of
      // being tied to kMaxHeight_. Starts at v_takeoff_start_ (barely-leaves-the-ground jumps, easy
      // landings) and advances by advance_vz_ once land_rate — the success rate of Flight-start
      // episodes specifically, see recordFlightEpisodeDone() above — clears quality_rate_. Only
      // active before lim_h_ starts advancing; forcePushFromStand above means startPhase_ is never
      // 2 again once it does, so the curriculum is naturally frozen from that point on.
      gc_ = gc_takeoff_;
      gv_[2] = commandCurriculum_.getTakeoffVz();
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
    placeAboveGround(heightMap, !descendingFlightStart_);
    groundHeight_ = heightMap ? heightMap->getHeight(gc_[0], gc_[1]) : 0.0;

    // RSI phase-entry bookkeeping that enterPhase() would normally set — done here (post-placement)
    // rather than above, since it must reflect the final placed height/position, not the pre-shift pose.
    if (startPhase_ == 2) maxBodyHeightAchieved_ = gc_(2);  // Flight: track from the injected height
    prevBodyHeight_ = gc_[2];  // must be post-placement too — placeAboveGround() shifts gc_[2] by an
                                // arbitrary foot-penetration offset; capturing it before that shift
                                // made ph1_push_crouch see a large, spurious first-step height delta
    phaseStartPos_  = gc_.head(2);  // basic_drift's reference point for this episode's starting phase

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
      // mass/com/axis-tilt ranges are symmetric about the nominal (uniDist_ ~ U(-1,1), so
      // `a * uniDist_(gen_)` alone already spans U(-a,+a)) — previously written as
      // `-a + 2a*uniDist_(gen_)`, an idiom for mapping a U(0,1) source onto U(-a,+a), which against
      // this project's actual U(-1,1) uniDist_ instead produced a skewed U(-3a,+a).
      double mass = defaultTorso_.mass + 0.5 * uniDist_(gen_);
      raisim::Vec<3> com = {defaultTorso_.com[0] + 0.05 * uniDist_(gen_),
                            defaultTorso_.com[1] + 0.05 * uniDist_(gen_),
                            defaultTorso_.com[2] + 0.05 * uniDist_(gen_)};
      Eigen::Vector3d principalInertial = {defaultTorso_.principalInertia[0] * (1 + uniDist_(gen_)),
                                           defaultTorso_.principalInertia[1] * (1 + uniDist_(gen_)),
                                           defaultTorso_.principalInertia[2] * (1 + uniDist_(gen_))};
      raisim::Vec<3> principalAxisRPY = {5.0 * uniDist_(gen_) / 360 * M_PI,
                                         5.0 * uniDist_(gen_) / 360 * M_PI,
                                         5.0 * uniDist_(gen_) / 360 * M_PI};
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

  // adjustHeight=false still refreshes footPosCur_ (used elsewhere) but leaves gc_[2] alone — for RSI
  // poses that are deliberately airborne (e.g. the descending mid-flight start), where snapping the
  // body down to rest the nearest foot on the ground would silently discard the requested height.
  void placeAboveGround(raisim::HeightMap *heightMap=nullptr, bool adjustHeight=true) {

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
    if (adjustHeight) {
      gc_[2] += shift;
      robot_->setGeneralizedCoordinate(gc_);
    }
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
    double dt = envFlags_["simulation_dt_rand"]
        ? simulation_dt_ + curriculums_->operator[]("near_zero_start") * simDtUniDist_(gen_)
        : simulation_dt_;
    // Substep count is fixed (simulationPerControl_), so this dt determines how much real sim
    // time the upcoming control step actually covers — cache it for finite-difference rewards
    // that need true elapsed time rather than the fixed nominal control_dt_ (see realizedControlDt_).
    realizedControlDt_ = dt * simulationPerControl_;
    return dt;
  }

  int randomizeActionDelay() {
    return envFlags_["action_delay_rand"] ? actDelayPoiDist_(gen_) : 0;
  }

  void simulate() {
    torqueFeedForward_.setZero();

    if (envFlags_["simulate_motor_specs"]) {
      // Bug 4's first fix (manually reconstructing pdOnly = Kp*posErr - Kd*gv + Kd*uref from our own
      // tracked state) turned out to still be wrong — re-verified against the per-joint CSV on a
      // fresh run: violations persisted, now growing smoothly with speed (~2 Nm at 9.8 rad/s to
      // ~5.5 Nm at 20.0 rad/s, still within the flat ceiling the whole time). RaiSim's own doc calls
      // this PD controller "implicit" (continuous, linear model) — almost certainly using something
      // more sophisticated than a naive explicit -Kd*gv damping term (e.g. solved against an
      // implicit next-step velocity, standard for stability at these gains), which a hand-reconstruction
      // doesn't replicate, especially once velocity is changing fast — exactly the push-off regime
      // where this was failing.
      //
      // More robust fix: don't reconstruct RaiSim's PD term at all — ask it directly, by temporarily
      // zeroing the feedforward and reading back exactly what its own (possibly-implicit) formula
      // produces. This is correct by construction regardless of the internal formula, and even the
      // one edge case where this read could itself hit the URDF clamp (pure PD demand somehow
      // exceeding ±90.86 Nm) is harmless here: our own ceiling never exceeds 80 Nm, so a reading
      // saturated at 90.86 still correctly resolves to our intended target either way.
      robot_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));
      Eigen::VectorXd pdOnlyVec = robot_->getGeneralizedForce().e();  // = 0 + PD(state), RaiSim's own
      gv_ = robot_->getGeneralizedVelocity().e();

      saturationFeedForward_.setZero();
      for (int i = 0; i < nJoints_; i++) {
        double pdOnly = pdOnlyVec[i+6];
        double target = motor::getSaturatedTorqueAtMotorSpeed(pdOnly, gv_[i+6]);
        saturationFeedForward_[i+6] = target - pdOnly;
      }
      torqueFeedForward_ += saturationFeedForward_;
    }

    if (envFlags_["joint_friction_rand"]) {
      torqueFeedForward_ += frictionTorques_;
    }

    robot_->setGeneralizedForce(torqueFeedForward_);
    // Re-read immediately: posErr_/gv_ inside RaiSim's implicit PD haven't moved since tauFF_ was
    // just set above, so this is the one point where getGeneralizedForce() exactly equals what
    // integrate() is about to apply. Stored in gf_ for downstream torque reporting/reward reads
    // (getJointStats(), basic_joint_torqueSpeed, ph1_push_torque_imbalance_*) to consume instead of
    // calling getGeneralizedForce() again later — by then integrate() has moved posErr_/gv_ forward
    // while tauFF_ stays fixed, so a fresh call reflects a stale correction against a new state and
    // can read above the ceiling that was actually enforced (07-20 diagnosis).
    gf_ = robot_->getGeneralizedForce().e();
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
      // basic_joint_torque / basic_joint_speed superseded back to basic_joint_torqueSpeed (07-23,
      // re-reverting the brief 07-23 rollback). Commented out, not deleted — kept as a simpler
      // reference to restore/compare against.
      // { // Exponential torque risk: max over 12 joints; raw=1.0 at 60 Nm, raw=10.0 at 80 Nm; clipped at 15 (~83 Nm)
      //   constexpr double torque_scale = 35.265, torque_alpha = 0.05855;
      //   double tau_max = gf_.tail(nJoints_).cwiseAbs().maxCoeff();
      //   rewards_->record("basic_joint_torque", std::min(15.0, torque_alpha * (std::exp((tau_max * tau_max) / (torque_scale * torque_scale)) - 1.0))); }
      // { // Exponential velocity risk: max over 12 joints; raw=1.0 at 20 rad/s, raw=0.336 at 16 rad/s; clipped at 15 (~28.5 rad/s)
      //   constexpr double vel_scale = 12.2, vel_alpha = 0.0730;
      //   double qd_max = gv_.tail(nJoints_).cwiseAbs().maxCoeff();
      //   rewards_->record("basic_joint_speed", std::min(15.0, vel_alpha * (std::exp((qd_max * qd_max) / (vel_scale * vel_scale)) - 1.0)));
      // }
      { // Combined torque+speed hardware-limit risk (07-20; braking/regen quadrants widened 07-23
        // to match robotParameter.hpp's motor::getUpperTorqueBoundAtSpeed() — the exact same curve
        // the physics clip in simulate() uses, so the reward and the actually-applied torque limit
        // always agree, including in quadrants II/IV (previously left completely unclipped there).
        //
        // Driving direction (torque and speed share a sign, or speed is ~0): unchanged from 07-20 —
        // the achievable ceiling shrinks from the full 80 Nm down to 0 as |speed| goes 20->30 rad/s;
        // torque is rescaled by 80/ceiling, so e.g. 40 Nm at 25 rad/s (half the headroom left) scores
        // the same as 80 Nm at low speed (raw=10).
        //
        // Braking direction (opposite signs): a deadband — the torque magnitude already forced by
        // the widened MOR, i.e. max(0, -getUpperTorqueBoundAtSpeed(|speed|)) — grows from 0 to 80 Nm
        // as |speed| goes 30->40 rad/s. Only torque *beyond* that deadband counts as effort, rescaled
        // the same way onto the 0-80 effective scale. Two direct consequences, both by construction:
        // torque sitting exactly at the deadband (the least effort achievable at that speed, e.g.
        // -40 Nm at 35 rad/s) scores raw=0; the absolute peak (e.g. -80 Nm at any speed where braking
        // is still possible at all) always scores raw=10, since the deadband cancels out of the ratio
        // identically regardless of its value. Once the deadband reaches 80 (|speed|>=40 rad/s, where
        // the MOR forces torque to exactly ±80 with no remaining choice), raw is fixed at 10 directly
        // rather than dividing by a headroom of 0 — the same risk level as reaching the peak the
        // ordinary way, not a worse-than-normal violation.
        //
        // Same exponential shape/scale/alpha as before (raw=1.0 at effective 60 Nm, raw=10.0 at
        // effective 80 Nm); max over 12 joints, clipped at 15.
        constexpr double torque_scale = 35.265, torque_alpha = 0.05855, kPeakTorque = 80.0;
        // gf_/gv_ signed (not cwiseAbs()) — need the sign to tell driving from braking per joint.
        const Eigen::VectorXd& torque = gf_.tail(nJoints_);
        const Eigen::VectorXd& speed  = gv_.tail(nJoints_);
        double raw_ts = 0.0;
        for (int i = 0; i < nJoints_; ++i) {
          double tau = torque[i];
          double spd = speed[i];
          double tauAbs = std::abs(tau);
          bool driving = (tau * spd) >= 0.0;
          double raw_i;
          if (driving) {
            double ceiling = std::max(0.0, motor::getUpperTorqueBoundAtSpeed(std::abs(spd)));
            if (ceiling < 1e-3) {
              raw_i = tauAbs > 1e-6 ? 15.0 : 0.0;
            } else {
              double tauEff = tauAbs * kPeakTorque / ceiling;
              raw_i = torque_alpha * (std::exp((tauEff * tauEff) / (torque_scale * torque_scale)) - 1.0);
            }
          } else {
            double deadband = std::max(0.0, -motor::getUpperTorqueBoundAtSpeed(std::abs(spd)));
            double headroom = kPeakTorque - deadband;
            if (headroom < 1e-3) {
              raw_i = 10.0;
            } else {
              double tauEff = std::max(0.0, tauAbs - deadband) * kPeakTorque / headroom;
              raw_i = torque_alpha * (std::exp((tauEff * tauEff) / (torque_scale * torque_scale)) - 1.0);
            }
          }
          raw_ts = std::max(raw_ts, raw_i);
        }
        rewards_->record("basic_joint_torqueSpeed", std::min(15.0, raw_ts));
      }
      rewards_->record("basic_smoothness",  std::min(10.0, (pTargetSequence_[0] - pTargetSequence_[1]).squaredNorm()));
      { // basic_haa_pos / basic_hfe_pos / basic_kfe_pos: per-joint-type deviation from the phase's target
        // pose (stand->gc_init_, push->gc_push_, flight->gc_flight_, land->gc_land_), mean over 4 legs,
        // measured against the phase target in every phase including Push (the old Push-phase dead
        // zone — zero inside [20°,60°] HFE / [-100°,-47°] KFE, quadratic outside — has been removed).
        // Stand phase gets a 10x weight on top of the coefficient in cfg.yaml: without it the policy was
        // learning to slowly crouch/pre-load a jump during Stand, since it can predict the jump command is
        // coming soon — the strict-standing requirement needs a much tighter tolerance in Stand specifically.
        // Flight phase gets a 5x weight to more strongly discourage bad-posture ascents (e.g. HAA tucking).
        // Land phase weight reverted 3x->1x (07-16): the 07-15 3x bump coincided with a run (6-frame
        // history window) that never discovered Land within 15000 iters, with basic_kfe_pos showing high
        // std and a much-larger-than-expected mean (-2.4) in Land — suspected the tighter penalty was
        // punishing the brief, noisy touchdown-then-fall transition too harshly before the policy had a
        // stable landing posture to converge toward. Reverting to isolate whether this weight was the cause.
        const Eigen::VectorXd& gc_target = (jumpPhase_ == 0) ? gc_init_
                                          : (jumpPhase_ == 1) ? gc_push_
                                          : (jumpPhase_ == 2) ? gc_flight_
                                          : gc_land_;
        const double phaseWeight = (jumpPhase_ == 0) ? 10.0
                                  : (jumpPhase_ == 2) ? 5.0
                                  : 1.0;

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
      // Horizontal drift from the position at entry into the current phase — phase-generic
      // successor to the old Land-only ph3_land_position (removed 07-16), active every phase via
      // phaseStartPos_ (set in enterPhase()/forceJumpPhase()/reset_env()'s RSI bookkeeping).
      // Quadratic, unbounded: raw = dx^2+dy^2 (m^2).
      double driftDx = gc_[0] - phaseStartPos_[0];
      double driftDy = gc_[1] - phaseStartPos_[1];
      rewards_->record("basic_drift", driftDx*driftDx + driftDy*driftDy);
      // Foot slip: mean squared horizontal foot velocity, summed over currently-contacting feet,
      // averaged across this control step's substeps (footSlippage_ already accumulated in
      // accumulateSim()/afterStep() — was tracked but never fed a reward term in jump mode).
      // Active every phase; directly targets sliding/skidding contact (e.g. HAA-flare-and-slide
      // exploits at Push/Land touchdown), rather than relying on posture-deviation proxies for it.
      rewards_->record("basic_foot_slip", footSlippage_);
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

  // state: 42-dim [orientation(3), ang_vel(3), joints(12), jvel(12), prev_action(12)] — jump phase
  // removed from this vector (07-14; it's now critic-only, see updateAsymObservation()).
  // (this is the per-step snapshot pushed into raibotController's history ring buffer — noise is
  // applied once here, at acquisition time, so every later replay of this frame sees the same value.)
  Eigen::VectorXd randomizeState(Eigen::VectorXd state) {
    if (envFlags_["observation_rand"]) {
      for (int i = 0; i < state.size(); ++i) {
        if (i < 3)  { state[i] += 0.03 * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // orientation
        if (i < 6)  { state[i] += 0.2  * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // angular vel
        if (i < 18) { state[i] += 0.05 * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // joint angles
        if (i < 30) { state[i] += 0.5  * curriculums_->operator[]("noise") * normDist_(gen_); continue; }  // joint velocities
        // i >= 30: previous action (no noise)
      }
      state.segment(0, 3) /= state.segment(0, 3).norm();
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
    /// + body height above ground (1) + foot GRF body frame 3D×4 feet (12) + jump phase, 2-bit Gray
    /// code (2) = 18. Jump phase moved here from the actor's stacked history (07-14, per mentor
    /// feedback 07-10) — real hardware has no ground-truth phase signal, so the actor shouldn't
    /// condition on one, but the critic (value function only, not deployed) can still use it as a
    /// privileged shaping signal. Both bits live here now (07-15, reverted from the brief attempt to
    /// give the actor a "jump command active" bit derived from Push/Flight — Raibo2 has no contact
    /// sensing, so that bit's 1->0 transition at Flight->Land would have required detecting touchdown,
    /// which is exactly the kind of phase-inference problem we're trying to avoid handing the actor).
    /// 00=Stand, 01=Push, 11=Flight, 10=Land.
    double phaseBit1 = (jumpPhase_ == 2 || jumpPhase_ == 3) ? 1.0 : 0.0;  // 0=pre-takeoff, 1=post-takeoff
    double phaseBit0 = (jumpPhase_ == 1 || jumpPhase_ == 2) ? 1.0 : 0.0;  // 0=steady state, 1=active transition
    asymObservation_ << gv_(0), gv_(1), gv_(2),
        gc_[2] - groundHeight_,
        footGRF_.col(0), footGRF_.col(1), footGRF_.col(2), footGRF_.col(3),
        phaseBit1, phaseBit0;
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
    // compresses this low is just as unsafe as an exploited deep crouch. 0.2m is an arbitrary round
    // number, not a derived or fixed physical criterion — it was picked to sit just under the ~0.22m
    // minimum crouch height observed in one past run (see claude/summary.md), which is itself a
    // one-off result, not a validated shank-contact boundary. The nominal Push RSI pose (gc_push_)
    // sits around 0.3m, above this floor. (Restored 07-13 — was briefly replaced by the continuous
    // `basic_body_height` penalty to test whether the hard cutoff itself was the problem; restoring
    // here to isolate whether the torque-imbalance penalties, zeroed this run, were the real cause.)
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

    // Land-phase timeout: closes off a land-phase oscillation local optimum — the robot bounces up
    // and down in Land without ever accumulating landingStableDuration_'s 0.5s of continuous all-feet
    // contact, but also never trips the fall/flip/crouch-floor terminals, so the episode just ran out
    // the full episode timeout (max_time_) instead of ending promptly. A real stable landing settles
    // well under this (the 0.5s stabilization requirement itself is a third of it).
    if (jumpMode_ && jumpPhase_ == 3 && phaseTimer_ > kLandPhaseTimeout_) {
      terminalReward  = static_cast<float>(terminalRewardCoeff_);
      jumpDoneReason_ = 8;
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

  // [DEBUG 07-21] Signed variant of getPerJointStats() — needed to tell the driving quadrant
  // (torque/speed same sign, clipped by motor::getSaturatedTorqueAtMotorSpeed to 80/taper) apart
  // from the braking/regen quadrant (opposite sign, unclipped in this simplified motor model, only
  // bounded by the separate URDF hard limit ~90.86 Nm) — the abs()-only getPerJointStats() above
  // can't distinguish these, which is exactly the question behind the torque clustering investigation.
  std::vector<double> getPerJointStatsSigned() const {
    std::vector<double> out(2 * nJoints_);
    for (int i = 0; i < nJoints_; ++i) {
      out[i]           = gf_[i + 6];
      out[nJoints_ + i] = gv_[i + 6];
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
  // for Flight, a fresh jumpCommandDelay_ for Stand); episodeSucceeded_ /
  // jumpDoneReason_ bookkeeping is intentionally skipped since the success terminal is disabled
  // whenever this is used.
  void forceJumpPhase(int phase) {
    jumpPhase_             = phase;
    phaseTimer_            = 0.0;
    flightPersistDuration_ = 0.0;
    landingStableDuration_ = 0.0;
    phaseStartPos_         = gc_.head(2);
    if (phase == 0) jumpCommandDelay_      = uniformSampler(jumpCommandDelayMin_, jumpCommandDelayMax_);
    if (phase == 1) pushMinHeight_ = 10.0;
    if (phase == 2) maxBodyHeightAchieved_ = gc_(2);
  }

  void curriculumUpdate() {
    // rewards_->applyCurriculum("basic_joint_torque",   curriculums_->operator[]("near_zero_start"));  // superseded by basic_joint_torqueSpeed (07-20, restored 07-23)
    // rewards_->applyCurriculum("basic_joint_speed",    curriculums_->operator[]("near_zero_start"));  // superseded by basic_joint_torqueSpeed (07-20, restored 07-23)
    rewards_->applyCurriculum("basic_joint_torqueSpeed", curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_smoothness",     curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_haa_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_hfe_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_kfe_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_orientation",     curriculums_->operator[]("correction"));
    rewards_->applyCurriculum("basic_roll_pitch",      curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_drift",           curriculums_->operator[]("correction"));
    rewards_->applyCurriculum("basic_foot_slip",       curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("ph1_push_torque_imbalance_leg",  curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("ph1_push_torque_imbalance_type", curriculums_->operator[]("near_zero_start"));

    if (jumpMode_) {
      double cf = curriculums_->operator[]("correction");
      rewards_->applyCurriculum("cmd_angular",                  cf);
      /// Phase 0 — Stand
      rewards_->applyCurriculum("ph0_stand_foot_contact",        cf);
      /// Phase 1 — Push-off
      rewards_->applyCurriculum("ph1_push_vert_vel_aligned",    curriculums_->operator[]("correction"));
      rewards_->applyCurriculum("ph1_push_vert_accel_aligned",  curriculums_->operator[]("correction"));
      rewards_->applyCurriculum("ph1_push_crouch",               curriculums_->operator[]("correction"));
      /// Phase 2 — Flight
      rewards_->applyCurriculum("ph2_flight_vel",               cf);
      /// Phase 3 — Land
      rewards_->applyCurriculum("ph3_land_foot_contact",        cf);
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
  int simulationPerControl_;
  // Actual elapsed sim time for the most recent control step (simulationPerControl_ *
  // randomized substep dt) — equals control_dt_ exactly when simulation_dt_rand is off, and
  // diverges from it by up to ~20% when on, since the substep count is fixed while dt varies.
  // See randomizeSimulationDt(); consumed by ph1_push_vert_accel_aligned's finite difference.
  double realizedControlDt_;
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
  Eigen::Vector3d phaseRatio_ = {1.0, 0.0, 0.0};  // RSI start-phase ratio [push,flight,land] — no Stand-start (see create())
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

  double terminalRewardCoeff_ = -30.;  // -15->-30 (07-15), alongside down-scaled Push/Flight per-step rewards (ph1_push_vert_vel_aligned/vert_accel_aligned) so the larger flat penalty doesn't land disproportionately harder on Land's lower per-step scale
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
  bool   noJumpEpisode_              = false; // sampled once per episode when startPhase_ is 3; forces jumpCommandDelay_ past max_time_ (vestigial post-07-15: episode always terminates on success before this could matter)
  bool   pushStartFromStandPose_     = false; // set in reset_env() only when startPhase_==1; true iff this Push-start RSI episode began from gc_init_ (not gc_push_) — CommandCurriculum recording gates on this
  bool   descendingFlightStart_      = false; // retired 07-20 alongside the descending-mid-flight RSI branch it flagged (see reset_env()'s Flight-start case) — never set true anymore, kept (not deleted) since placeAboveGround() still reads it at !descendingFlightStart_, which is now just always true
  double pushMinHeight_              = 10.0;  // running min body height so far this Push visit (10.0 = "not yet observed" sentinel); latches ph1_push_crouch off / ph1_push_vert_vel_aligned+accel_aligned on once it drops below kCrouchLatchHeight_
  double flightPersistDuration_      = 0.0;
  double maxBodyHeightAchieved_      = 0.0;
  double prevWorldVz_                = 0.0;  // gv_[2] (world frame) as of the last updateJumpReward() call — for ph1_push_vert_accel_aligned
  double prevBodyHeight_             = 0.0;  // gc_[2] as of the last updateReward() call — for ph1_push_crouch
  double landingStableDuration_      = 0.0;  // all-feet stable contact duration in Phase 3
  // Horizontal (x,y) position as of entry into the current phase — set in enterPhase()/
  // forceJumpPhase() (every phase, not just Land) and reset_env()'s RSI bookkeeping (episode start).
  // Feeds basic_drift, the phase-generic successor to the old Land-only ph3_land_position.
  Eigen::Vector2d phaseStartPos_     = Eigen::Vector2d::Zero();
  // RSI is not yet implemented: startPhase_ is always 1 (Push) for now, matching the old crouch-reset
  // behavior. Once RSI samples a random starting phase, this generalizes with no further changes here.
  int    startPhase_                 = 1;    // phase this episode began in — determines the success milestone
  bool   episodeSucceeded_           = false; // set once this episode's phase-dependent success milestone is reached
  bool   disableSuccessTerminal_     = false; // [TEST] tester.py: see setDisableSuccessTerminal()
  bool   disableAutoJumpCommand_     = false; // [TEST] tester.py: see setDisableAutoJumpCommand()
  int    jumpDoneReason_             = 0;    // 0=ongoing, 1=success, 2=fall, 3=timeout, 4=flip, 5=crouch-too-low, 6=push-timeout, 7=flight-too-short, 8=land-timeout
  int    lastJumpDoneReason_         = 0;    // saved at reset_env() before clear; survives auto-reset
  std::string terminalBodyName_      = "";   // body that triggered contact-loop terminal this episode
  std::string lastTerminalBodyName_  = "";   // saved at reset_env(); survives auto-reset
  int    lastJumpPhase_              = 0;    // phase of the step that just ended; saved at reset_env(), survives auto-reset
  double lastMaxTorque_              = 0.0;  // ditto, for getJointStats()
  double lastMaxSpeed_               = 0.0;
  std::vector<double> lastPerJointStats_;    // ditto, for getPerJointStats()
  std::string lastContactDebugInfo_  = "";   // ditto, for getContactDebugInfo()
  static constexpr double kSuccessTerminalReward = 70.0;
  static constexpr double kCrouchHeightFloor_    = 0.2;  // m — see isTerminalState()
  static constexpr double kPushPhaseTimeout_     = 1.25; // s — see isTerminalState()
  static constexpr double kLandPhaseTimeout_     = 1.0;  // s — see isTerminalState()
  static constexpr double kPushPhaseMinDuration_ = 0.08; // s (8 steps @ control_dt_=0.01) — see updateJumpPhase(); floor on Push before Push->Flight can fire
  static constexpr double kCrouchLatchHeight_    = 0.40; // m — see updateJumpReward(); pushMinHeight_ crossing this latches ph1_push_crouch off / ph1_push_vert_vel_aligned+accel_aligned on
  static constexpr double kMinFlightDuration_    = 0.28; // s (28 steps @ control_dt_=0.01) — see enterPhase()/isTerminalState(); floor on Flight before Flight->Land is allowed to succeed
  static constexpr double kPushStandFrac_        = 0.5;  // see reset_env(); of Push-start episodes, the fraction beginning from gc_init_ (standing) rather than gc_push_ (full crouch) — reintroduced 07-14 so crouch-initiation can be practiced without first fully mastering standing; 0.4->0.5 (07-15). With rsi.phase_ratio's 70% Push-start slice, this is 35%/35% of all episodes stand/crouch (gc_pushShallow_ partial-crouch pose retired 07-15, judged unnecessary after the gv_[2]>0 Push->Flight fix closed the free-fall exploit it was meant to help avoid)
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
      // Flight-too-short fail: enterPhase(3) is only ever reached from jumpPhase_==2 (kNextPhase_
      // enforces this), so phaseTimer_ here is exactly the just-completed Flight visit's duration.
      // Closes an exploit where the policy skips through Flight almost immediately (near-zero apex)
      // just to reach Land's high per-step reward without earning a real jump. Land-start (RSI)
      // episodes never call enterPhase() to reach phase 3, so they're unaffected — the check only
      // fires for a Land actually reached by way of a genuine Flight visit.
      // Flight-start (startPhase_==2) episodes are exempted too (07-17, generalized 07-20 for the
      // land-discovery curriculum): they're RSI-injected by design, and at the curriculum's low end
      // (takeoffVz_ starting at v_takeoff_start_, e.g. 1.0 m/s) a genuinely short flight is exactly
      // the intended easy end of that curriculum, not a policy discovering the same skip-through-
      // Flight exploit this guards against. Safe to leave set for the rest of the episode: this
      // project's FSM only ever visits Flight once per episode (episodes terminate at the first
      // Land->Stand success), so there's no later, genuine Flight visit in the same episode this
      // could incorrectly exempt.
      if (phaseTimer_ < kMinFlightDuration_ && startPhase_ != 2)
        flightTooShortFail_ = true;
    }
    if (nextPhase == 0)
      // noJumpEpisode_ is sampled once at reset_env() for startPhase_ 0 or 3; this transition (Land->Stand)
      // is only reachable mid-episode by a Land-start (startPhase_==3) episode, since non-Land-start
      // episodes terminate on success at the moment they reach this same 3->0 transition.
      jumpCommandDelay_      = noJumpEpisode_ ? (max_time_ + 1.0)
                                              : uniformSampler(jumpCommandDelayMin_, jumpCommandDelayMax_);

    // Episode success (simplified 07-15): reaching a stable Land->Stand transition, regardless of
    // startPhase_. Previously a Land-start episode's milestone was the *next* jump command (0->1) —
    // that distinction is gone now that there's no Land->Stand->Push cycle in the deployment plan
    // (real hardware hands off to a default controller at/after touchdown and re-triggers the jump
    // policy fresh for the next attempt, rather than this policy itself running through a stand and
    // waiting for a new command). So every episode — Push-start, Flight-start, or Land-start — now
    // succeeds the moment it completes one full landing+stabilization, and terminates right there;
    // no episode attempts a second jump.
    if (!episodeSucceeded_ && jumpPhase_ == 3 && nextPhase == 0) {
      episodeSucceeded_ = true;
      jumpDoneReason_   = 1;
    }

    jumpPhase_             = nextPhase;
    phaseTimer_            = 0.0;
    flightPersistDuration_ = 0.0;
    landingStableDuration_ = 0.0;
    phaseStartPos_         = gc_.head(2);  // basic_drift's reference point resets on every phase entry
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
      // found during training took >=10 steps of Push, so this floor doesn't block real discovery.
      // This is a ground-truth environment gate, not something the actor needs to perceive via its
      // own history window to comply with — it fires the same regardless of what the actor's
      // (07-15: 6-frame/0.05s) history can see.
      //
      // gv_[2]>0 re-added (07-18, re-test): this same condition was added 07-14 and removed 07-15
      // after it produced a free-fall-during-crouch local optimum that was unescapable for many
      // iterations (policy free-falls through crouch since a genuine vz<=0 descent can't trigger
      // Push->Flight, landing on either a thigh-contact FALL or CROUCH_TOO_LOW). Without the
      // condition, that free-fall pattern was replaced by a different one (user-observed, 07-18):
      // the policy now keeps one or two feet in light/partial contact while dropping quickly through
      // crouch, specifically to avoid ever satisfying allFeetAirborne() and thus avoid triggering
      // FLIGHT_TOO_SHORT — i.e. it's gaming the *other* side of the same guard. This re-test predates
      // any confirmation; the hypothesis is that the 07-15/16 history-window shortening (sparse
      // 7-frame {0,1,2,4,8,16,30} -> contiguous 6-frame {0,1,2,3,4,5}) may have separately fixed the
      // original free-fall local-optimum's escapability, in which case the condition can be restored
      // to close the two-feet-drop gaming pattern without reintroducing the old unescapable trap.
      bool almostAirborne = allFeetAirborne() && gv_[2] > 0.0;
      flightPersistDuration_ = almostAirborne
                             ? flightPersistDuration_ + control_dt_ : 0.0;
      if (flightPersistDuration_ > 0.02 && phaseTimer_ >= kPushPhaseMinDuration_)
        enterPhase(2);
    }
    else if (jumpPhase_ == 2) {
      commandCurriculum_.accumulateFlightVel(gv_[0], gv_[1]);
      // Flight -> Land requires descending (vz < 0, world frame) in addition to foot contact —
      // foot contact alone can be momentarily true from a bounce still on the way up (e.g. a toe
      // graze during ascent), which shouldn't count as touchdown.
      bool descendingContact = anyFootInContact() && (gv_[2] < 0.0);
      flightPersistDuration_ = descendingContact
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
      // reflects "ever reached below kCrouchLatchHeight_ before this step" — the step that first
      // crosses the threshold still counts as "not yet crossed" for gating purposes below.
      bool everBelowCrouchThresh = pushMinHeight_ < kCrouchLatchHeight_;

      // Linear in vz (07-18; was squared, 07-08-21-54-33 form) — the squared form rewarded velocity
      // near the 2.0 m/s clip disproportionately more than lower velocities, which was suspected of
      // motivating excessive torque usage to chase the top of that curve; linear removes that
      // superlinear incentive while still rewarding more push. No crouch-height scaling. Gated to
      // only activate once the body has ever gone below kCrouchLatchHeight_ this Push visit — rewards
      // the push-off itself, not any vertical velocity picked up before a genuine crouch is reached.
      double base_z_world = rot_.e()(2, 2);
      double vz_clipped = std::min(std::max(0.0, gv_[2]), 2.0);   // clip under 2.0 m/s vertical
      double vertVelReward = everBelowCrouchThresh
                            ? vz_clipped * std::exp(-17.2 * (1.0 - base_z_world)) : 0.0;
      rewards_->record("ph1_push_vert_vel_aligned", vertVelReward);

      // Vertical acceleration, world frame (finite difference of gv_[2] against prevWorldVz_, the
      // previous control step's value — see prevWorldVz_ update below). Rewards only positive
      // (upward) acceleration, clipped at 15 m/s^2; negative acceleration gets zero, not a penalty
      // (the penalty side is already basic_joint_torque's job). Same orientation gate and same
      // everBelowCrouchThresh latch as ph1_push_vert_vel_aligned — this is meant to give the deep-
      // crouch moment (vz~0, torque near its peak) a positive counterweight to basic_joint_torque /
      // ph1_push_torque_imbalance_*, which previously had nothing to compete against right at the
      // bottom of the crouch (vert_vel_aligned is ~0 there by construction, since vz=0 is the
      // turning point) — see claude/summary.md 07-12/13 CROUCH_TOO_LOW regression.
      // Divides by realizedControlDt_ (true elapsed sim time this step), not the fixed nominal
      // control_dt_ — with simulation_dt_rand on, the two can differ by up to ~20%, which would
      // otherwise bias this finite difference every time the randomized dt strayed from nominal.
      double accel_z = (gv_[2] - prevWorldVz_) / realizedControlDt_;
      double accel_clipped = std::min(15.0, std::max(0.0, accel_z));
      double accelReward = everBelowCrouchThresh
                          ? accel_clipped * std::exp(-17.2 * (1.0 - base_z_world)) : 0.0;
      rewards_->record("ph1_push_vert_accel_aligned", accelReward);

      // Descent-to-crouch shaping: rewards height loss each step while descending (vz < 0), but
      // only until the body has ever gone below kCrouchLatchHeight_ this Push visit — a latch, not a
      // per-step threshold check, so it doesn't reactivate if the body rises back above
      // kCrouchLatchHeight_ before Push ends.
      double heightDecrement = std::max(0.0, prevBodyHeight_ - gc_[2]);
      double crouchReward = (!everBelowCrouchThresh && gv_[2] < 0.0) ? heightDecrement : 0.0;
      rewards_->record("ph1_push_crouch", crouchReward);
      pushMinHeight_ = std::min(pushMinHeight_, gc_[2]);

      { // Torque-imbalance shaping (mentor feedback, 07-12): penalize uneven |torque| usage across
        // the 4 legs of the same joint type (_leg) and across HAA/HFE/KFE means (_type), Push-phase
        // only — calibrated from push-window telemetry (debug.py's episode_torque_*.csv). Convex
        // power law raw(x) = (x/100)^p with p = log(5)/log(2), so raw(100)=1, raw(200)=5 exactly;
        // clipped at 5 to bound a single spike step the way basic_joint_torque/basic_joint_speed do.
        // gf_, not a fresh getGeneralizedForce() call — see simulate()'s comment (07-20): avoids
        // reading a stale-correction-vs-fresh-state reconstruction that can overshoot the true
        // applied torque.
        auto tau = gf_.tail(nJoints_).cwiseAbs();
        auto typeVar = [](double a, double b, double c, double d) {
          double m = (a + b + c + d) / 4.0;
          return ((a - m) * (a - m) + (b - m) * (b - m) + (c - m) * (c - m) + (d - m) * (d - m)) / 4.0;
        };
        double haaVar  = typeVar(tau[0], tau[3], tau[6], tau[9]);
        double hfeVar  = typeVar(tau[1], tau[4], tau[7], tau[10]);
        double kfeVar  = typeVar(tau[2], tau[5], tau[8], tau[11]);
        double haaMean = (tau[0] + tau[3] + tau[6] + tau[9]) / 4.0;
        double hfeMean = (tau[1] + tau[4] + tau[7] + tau[10]) / 4.0;
        double kfeMean = (tau[2] + tau[5] + tau[8] + tau[11]) / 4.0;
        double typeMean = (haaMean + hfeMean + kfeMean) / 3.0;

        double varLeg  = (haaVar + hfeVar + kfeVar) / 3.0;
        double varType = ((haaMean - typeMean) * (haaMean - typeMean)
                         + (hfeMean - typeMean) * (hfeMean - typeMean)
                         + (kfeMean - typeMean) * (kfeMean - typeMean)) / 3.0;

        constexpr double imbalancePow = 2.32193;  // log(5)/log(2): raw(100)=1, raw(200)=5
        rewards_->record("ph1_push_torque_imbalance_leg",
                          std::min(5.0, std::pow(varLeg / 100.0, imbalancePow)));
        rewards_->record("ph1_push_torque_imbalance_type",
                          std::min(5.0, std::pow(varType / 100.0, imbalancePow)));
      }
    } else {
      rewards_->record("ph1_push_vert_vel_aligned", 0.f);
      rewards_->record("ph1_push_vert_accel_aligned", 0.f);
      rewards_->record("ph1_push_crouch", 0.f);
      rewards_->record("ph1_push_torque_imbalance_leg", 0.f);
      rewards_->record("ph1_push_torque_imbalance_type", 0.f);
    }

    // ── Phase 2: Flight ───────────────────────────────────────────────────────
    if (jumpPhase_ == 2) {
      maxBodyHeightAchieved_ = std::max(maxBodyHeightAchieved_, gc_[2]);
      { // Ballistic height-predicted tracking (07-23; replaces velocity tracking against a moving
        // vz_req target). Ascending only (vz >= 0); orientation-gated so bad-posture ascents (e.g.
        // HAA tucked inward) don't collect this reward — unchanged from the previous version.
        //
        // h_predicted = z + vz^2/(2g) is a ballistic invariant: once airborne, internal joint
        // torques can't change the CoM's trajectory (only gravity acts on it), so this quantity
        // stays constant — equal to the trajectory's actual eventual peak height — for the entire
        // ascent, not just at takeoff. Reward is therefore an immediate, time-invariant verdict on
        // push quality available from the very first Flight step, rather than the old vz-tracking
        // formula's signal, which only sharpened gradually near the apex — better credit assignment
        // back to the Push actions that actually determined the outcome (see session discussion).
        //
        // Height term uses a relative (ratio) error, not absolute — h_ratio_err = h_predicted/h_cmd
        // - 1 — so a fixed-size miss is penalized less at higher commanded heights than at lower
        // ones (a deliberate property of the ratio form, not an oversight). Horizontal velocity
        // tracking (vx/vy) is unchanged from the previous version, added separately inside the same
        // exponential at its original weight (4.0).
        //
        // k=155.5 for the height-ratio term calibrated to match the old formula's total accumulated
        // reward on two reference trajectories (h_cmd=1.2m: takeoff 3.516 m/s reaching exactly 1.2m
        // vs. takeoff 3.225 m/s reaching 1.1m) — see session discussion for the derivation.
        constexpr double kG = 9.81;
        double vz = gv_[2];
        if (vz >= 0.0) {
          double h_predicted  = gc_[2] + (vz * vz) / (2.0 * kG);
          double h_ratio_err  = h_predicted / kMaxHeight_ - 1.0;
          double vx_err = gv_[0] - command_[0];
          double vy_err = gv_[1] - command_[1];
          double horiz_err = vx_err*vx_err + vy_err*vy_err;
          double orient_gate = std::exp(-17.2 * (1.0 - rot_.e()(2, 2)));  // 0.1 at 30deg tilt
          rewards_->record("ph2_flight_vel",
              std::exp(-155.5 * h_ratio_err * h_ratio_err - 4.0 * horiz_err) * orient_gate);
        } else {
          rewards_->record("ph2_flight_vel", 0.0);
        }
      }
    } else {
      rewards_->record("ph2_flight_vel",           0.f);
    }
    prevBodyHeight_ = gc_[2];
    prevWorldVz_    = gv_[2];

    // ── Phase 3: Land ─────────────────────────────────────────────────────────
    if (jumpPhase_ == 3) {
      rewards_->record("ph3_land_foot_contact",  allFeetInContact() ? 1.0 : 0.0);
    } else {
      rewards_->record("ph3_land_foot_contact", 0.f);
    }
  }
};

thread_local std::mt19937 raisim::trainManager::gen_;

} // namespace raisim

#endif    // RSG_RAIBOT__TRAIN_MANAGER_HPP_
