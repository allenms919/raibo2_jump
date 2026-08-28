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
#include "robot/Raibo_MOR.hpp"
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

    // Stored (2026-08-06, alongside the other one-time controller->get*() reads just below) so
    // updateReward()'s basic_MOR can pull the raw (pre-clip) demand torque every control step —
    // see that block's comment for why pdOnlyTorque_ stopped being usable for this.
    controller_ = controller;

    controller->getInitState(gc_init_, gv_init_);
    gc_push_ = gc_init_;
    gc_push_.tail(nJoints_) <<  0.174533, 1.2217, -1.9199,   // LF: HAA=+10°, HFE=70°, KFE=-110°
                                -0.174533, 1.2217, -1.9199,   // RF: HAA=-10°, HFE=70°, KFE=-110°
                                 0.174533, 1.2217, -1.9199,   // LH: HAA=+10°, HFE=70°, KFE=-110°
                                -0.174533, 1.2217, -1.9199;   // RH: HAA=-10°, HFE=70°, KFE=-110°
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
    asymObsDim_ = 22;  // critic-only privileged obs: body lin vel(3) + body height(1) + foot GRF(12) + jump phase sinusoidal embedding(2, 07-29) + foot contact bool×4 feet(4); actor never sees these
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
    pdOnlyTorque_.setZero(gvDim_);
    prevJointVel_.setZero(nJoints_);  // basic_joint_accel finite-difference base — see its own comment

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

    // Joint velocity limit override (08-01) — same discovery/pattern as urdf_actuation_limit above,
    // for speed instead of torque: probed via a temporary getJointVelocityLimits() print before this
    // code existed and confirmed RaiSim silently auto-loads and enforces the URDF's per-joint
    // velocity="31.5" attribute (raibo2.urdf) by default, with no call anywhere in this project ever
    // having set it explicitly — the exact same class of hidden hard clamp Bug 4 found for torque
    // (±90.86 Nm from the URDF's effort attribute), just never noticed for speed until now. Every
    // joint's angular speed has therefore always been physically capped at 31.5 rad/s during
    // simulation/training, regardless of what the true PD-driven speed would otherwise reach.
    //
    // Decoupled override, same shape as urdf_actuation_limit: defaults to 31.5 (the URDF's own value)
    // if the cfg key is missing, so this is a no-op for training and for old checkpoint cfg.yaml
    // copies. Raise it in a checkpoint's saved cfg.yaml (e.g. to 10000) before running debug.py to see
    // the *true* unclipped joint speed the policy would reach without RaiSim's own hard cap — same
    // motivation and workflow as urdf_actuation_limit's debug use.
    //
    // getJointVelocityLimits() is indexed by joint count + 1 ([0]=floating-base placeholder, unused;
    // [1..nJoints_]=the actual per-joint limits), NOT gvDim_ (18) — confirmed empirically, since
    // VecDyn has no documented indexing convention in the raisim headers. Read the existing vector
    // back (preserves index 0 exactly as RaiSim set it) and only overwrite the joint entries.
    double urdfVelocityLimitRadS = cfg["urdf_velocity_limit"].template As<double>(31.5);
    raisim::VecDyn velocityLimit = robot_->getJointVelocityLimits();
    for (int i = 0; i < nJoints_; ++i) velocityLimit[i + 1] = urdfVelocityLimitRadS;
    robot_->setJointVelocityLimits(velocityLimit);

    commandCurriculum_.init(cfg["command"]);

    // Physics-based motor + battery MOR (2026-08-10) — see robot/Raibo_MOR.hpp, ported from
    // ~/Downloads/Raibo2 MOR_20260806/Raibo_MOR.hpp. configure() reads the actuation limits
    // robot_->setActuationLimits() already set above (order matters: must run after that call) as
    // its own jointTorqueMax_/jointTorqueMin_ ceiling — this project's already-generously-raised
    // urdf_actuation_limit means that ceiling is a redundant safety net, not the real constraint;
    // the real constraint is this model's own current/voltage physics, applied substep-resolution
    // in simulate() below, gated on flags.simulate_motor_specs.
    mor::ActuatorParameters motorParams;
    motorParams.name = "raibo2_leg";
    READ_YAML(double, motorParams.reductionRatio, cfg["motor"]["reduction_ratio"])
    READ_YAML(double, motorParams.phaseResistance, cfg["motor"]["phase_resistance"])
    READ_YAML(double, motorParams.phaseInductance, cfg["motor"]["phase_inductance"])
    READ_YAML(double, motorParams.polePairs, cfg["motor"]["pole_pairs"])
    READ_YAML(double, motorParams.torqueConstant, cfg["motor"]["torque_constant"])
    READ_YAML(double, motorParams.ratedCurrent, cfg["motor"]["rated_current"])
    READ_YAML(double, motorParams.driverCurrentLimit, cfg["motor"]["driver_current_limit"])
    READ_YAML(double, motorParams.saturation.c0, cfg["motor"]["saturation_c0"])
    READ_YAML(double, motorParams.saturation.c1, cfg["motor"]["saturation_c1"])
    READ_YAML(double, motorParams.saturation.c2, cfg["motor"]["saturation_c2"])
    READ_YAML(double, batteryVoltageMin_, cfg["motor"]["battery_voltage_min"])
    READ_YAML(double, batteryVoltageMax_, cfg["motor"]["battery_voltage_max"])
    READ_YAML(double, batteryVoltageStart_, cfg["motor"]["battery_voltage_start"])
    READ_YAML(double, batteryResistance_.cells, cfg["motor"]["battery_resistance_cells"])
    READ_YAML(double, batteryResistance_.fuse, cfg["motor"]["battery_resistance_fuse"])
    READ_YAML(double, batteryCurrentMin_, cfg["motor"]["battery_current_min"])
    READ_YAML(double, batteryCurrentMax_, cfg["motor"]["battery_current_max"])
    motor_ = std::make_unique<mor::MotorModel>(robot_, nJoints_);
    motor_->setActuatorsUniform(motorParams);
    motor_->configure();
    // Real per-episode EMF is sampled in reset_env() (via the correction curriculum); this call
    // just satisfies MotorModel::requireConfigured()'s precondition before the first reset_env().
    // voltageMax (batteryVoltageMax_) is the pack's real fixed ceiling, separate from emf — see
    // Raibo_MOR.hpp's PowerSource::voltageMax comment.
    motor_->setPowerSource(mor::PowerSource{batteryVoltageStart_, batteryResistance_,
                                            batteryCurrentMin_, batteryCurrentMax_, batteryVoltageMax_});

    terrainGenerator_ = terrainGenerator;
    terrainResetClk_ = 0;
    READ_YAML(int, terrainResetClkMax_, cfg["terrain_reset_n"])
    READ_YAML(double, max_time_, cfg["max_time"])
    READ_YAML(double, jumpCommandDelayMin_, cfg["jump_command"]["delay_min"])
    READ_YAML(double, jumpCommandDelayMax_, cfg["jump_command"]["delay_max"])
    READ_YAML(double, jumpCommandDelayMinLate_, cfg["jump_command"]["delay_min_late"])
    READ_YAML(double, jumpCommandDelayMaxLate_, cfg["jump_command"]["delay_max_late"])
    READ_YAML(double, noJumpProb_, cfg["jump_command"]["no_jump_prob"])

    // RSI start-phase ratio: [stand, push, flight, land] — normalized defensively in case it doesn't
    // sum to exactly 1 in cfg. Stand is a real RSI start phase again as of 07-29 (reversing 07-15's
    // removal): that removal was motivated by the actor having no ground-truth phase signal on real
    // hardware, but the jump-toggle mechanism (jumpToggle_/updateJumpToggle(), see below) now gives the
    // actor a genuinely deployable "am I mid-jump" signal without relying on ground-truth phase or
    // contact sensing — so training a full, self-initiated Stand->Push->Flight->Land->Stand cycle is
    // meaningful again. This ratio is only used before CommandCurriculum's lim_h first advances; once
    // it has, reset_env() switches to a hardcoded kLateStandFrac_ stand/land split instead (Push/Flight
    // RSI has already done its bootstrapping job by that point). Read as a string + stringYamlToVector
    // (same pattern as Curriculum.hpp), not native Yaml::Node sequence indexing — operator[](size_t)
    // isn't actually available in this build's linked Yaml library despite compiling (undefined symbol
    // at runtime).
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
    lastPerJointStats_       = getPerJointStats();
    lastPerJointStatsSigned_ = getPerJointStatsSigned();
    lastContactDebugInfo_    = getContactDebugInfo();
    lastBodyState_           = getBodyState();
    lastJointAngles_         = getJointAngles();
    lastSubstepTorque_       = substepTorque_;  // same reset-boundary hazard as the snapshots above —
    lastSubstepSpeed_        = substepSpeed_;   // beforeStep() only clears these at the START of a step

    // Stand-start and Land-start episodes both count toward success_rate/h_rate/h_rate_below_ceiling,
    // in both regimes (before and after lim_h has advanced, 07-29) — Push/Flight-start RSI never do,
    // in either regime, since they get a free head start (already crouched / injected takeoff velocity)
    // that would inflate the apparent rate without the policy having actually produced that height
    // itself. No-jump episodes never count either.
    //
    // Land-start's success condition (07-29, corrected same session) requires actually completing a
    // full second cycle — push, flight, land, and a stable Land->Stand, not merely firing the second
    // command (see toggleCycleEarnsSuccess_/updateJumpToggle()) — so by the time it succeeds,
    // maxBodyHeightAchieved_ has been genuinely populated by a real Flight visit, same as any other
    // episode type; its height-quality check is no longer skipped.
    bool countsForCurriculum = (startPhase_ == 0 || startPhase_ == 3);
    if (jumpDoneReason_ != 0 && !noJumpEpisode_ && countsForCurriculum)
      commandCurriculum_.recordEpisodeDone(jumpDoneReason_ == 1, maxBodyHeightAchieved_, startPhase_ == 3);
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

    // Battery EMF (2026-08-10): resampled every episode, starting exactly at batteryVoltageStart_
    // (77.5V) at curriculum factor 0 and widening toward the full [batteryVoltageMin_,
    // batteryVoltageMax_] range as the correction curriculum advances — same idiom this project
    // already uses for terrain friction (c_f_, below). setPowerSource() also resets MotorModel's
    // internal power_.terminalVoltage back to this fresh EMF (a "rested battery" at episode start,
    // per Raibo_MOR.hpp's own comment) rather than carrying over the previous episode's voltage sag.
    double emf = uniformSamplerUnderCurriculum(batteryVoltageStart_,
                                               {batteryVoltageMin_, batteryVoltageMax_},
                                               curriculums_->operator[]("correction"));
    // voltageMax (batteryVoltageMax_) is the pack's real fixed ceiling, separate from this
    // episode's sampled emf — see Raibo_MOR.hpp's PowerSource::voltageMax comment.
    motor_->setPowerSource(mor::PowerSource{emf, batteryResistance_,
                                            batteryCurrentMin_, batteryCurrentMax_, batteryVoltageMax_});

    // RSI: sample which phase this episode starts in. [stand, push, flight, land] ratio (phaseRatio_)
    // until CommandCurriculum's lim_h first advances; a fixed kLateStandFrac_ stand/land split
    // afterward (07-29 jump-toggle redesign — Stand is a real RSI start phase again, reversing 07-15's
    // removal, now that the jump-toggle mechanism gives the actor a deployable "am I mid-jump" signal
    // instead of relying on ground-truth phase; see create()'s RSI comment). jumpPhase_ is set directly
    // here, bypassing enterPhase() — so any phase-entry side effect enterPhase() would normally apply
    // is replicated below instead.
    //
    // Once lim_h has advanced past 0 at least once, Push/Flight-start RSI has already done its
    // bootstrapping job — the curriculum gate above only credits genuine Stand/Land-start cycles, so
    // continuing to sample Push/Flight starts wouldn't earn further curriculum progress. lim_h_ is
    // inline static (shared across envs) and monotonically non-decreasing, so this is a one-way switch,
    // not a per-step check.
    // [DEBUG] forcedStartPhase_ (07-29): debug.py override — see setForcedStartPhase(). Persistent
    // until changed again (same pattern as setFixedCommand()'s height/vx/vy override), bypasses both
    // the phaseRatio_ draw and the lateRegime split entirely. Sentinel -1 (default) = no override.
    bool lateRegime = commandCurriculum_.getLimH() > 0.0;
    if (forcedStartPhase_ >= 0) {
      startPhase_ = forcedStartPhase_;
    } else if (lateRegime) {
      startPhase_ = (uniformSampler(0.0, 1.0) < kLateStandFrac_) ? 0 : 3;
    } else {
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
    prevWorldVz_                 = 0.0;
    prevJointVel_.setZero(nJoints_);
    landingStableDuration_       = 0.0;
    episodeSucceeded_            = false;
    flightTooShortFail_          = false;
    notStableInToggle_           = false;
    jumpDoneReason_              = 0;
    pushStartFromStandPose_      = false;  // only meaningful when startPhase_==1; set below in that branch
    descendingFlightStart_       = false;  // retired 07-20 — never set true anymore, see its declaration comment

    // Jump-toggle defaults (overridden per-branch below): jumpToggle_ is 1 throughout Push/Flight/Land
    // and 0 throughout Stand — an invariant maintained everywhere the phase can change (07-29 fix; see
    // updateJumpToggle()). Stand-start begins with no active jump yet — jumpToggle_ only becomes true
    // once a real command fires (see updateJumpPhase()'s phase==0 branch). Push/Flight/Land-start RSI
    // inject directly into an already-active jump, so jumpToggle_ starts true with jumpToggleTimer_
    // pre-seeded to approximate how much of the kJumpToggleDuration_ window a real jump would already
    // have used by that RSI point (set per-branch below).
    jumpToggle_               = (startPhase_ != 0);
    jumpToggleTimer_          = 0.0;
    toggleCycleEarnsSuccess_  = true;  // Land branch below overrides this to false

    // No-jump episodes: a fraction of Stand/Land-reaching episodes never receive a jump command at all
    // — only meaningful once lim_h has advanced (noJumpProb_ is otherwise moot pre-advance, matching
    // cfg's no_jump_prob:0.05 being intended for the post-advance regime only). jumpCommandDelay_ is
    // pushed past max_time_ so Stand->Push structurally can't fire; excluded from CommandCurriculum
    // bookkeeping via the recordEpisodeDone() gate above.
    noJumpEpisode_ = (startPhase_ == 0 || startPhase_ == 3)
                    && (uniformSampler(0.0, 1.0) < (lateRegime ? noJumpProb_ : 0.0));

    gv_ = gv_init_;  // default: at rest — overridden below for Flight RSI starts
    if (startPhase_ == 0) {          // Stand
      gc_ = gc_init_;
      // jumpCommandDelay_ must be sampled explicitly here (rather than relying on enterPhase(0), which
      // this RSI branch bypasses) — this is the one RSI start phase with no later organic phase
      // transition to sample it for us.
      jumpCommandDelay_ = noJumpEpisode_ ? (max_time_ + 1.0) : sampleJumpCommandDelay();
    } else if (startPhase_ == 1) {   // Push
      // Push-start RSI pose mix (07-29, kept from the pre-toggle design): kPushStandFrac_ (50%) begin
      // from standing (gc_init_) — "push-from-stand" — and the rest from the full crouch (gc_push_).
      // push-from-stand is NOT the same thing as a genuine Stand-start episode: it skips the
      // jump-command-delay wait entirely (jumpPhase_ is set directly to Push here, bypassing
      // updateJumpPhase()'s phase==0 branch), so its only purpose is extra volume of
      // crouch-from-standing practice during the pre-lim_h-advance bootstrap window. Toggle
      // timer reflects this: push-from-stand counts from 0 elapsed (as if the jump command was *just*
      // given, matching a genuine Stand-start's post-command state), push-from-crouch counts from 0.35s
      // (time a real command-to-crouch-reached interval would already have used). Curriculum credit
      // (recordEpisodeDone() above) still only counts genuine Stand/Land-start episodes either way —
      // push-from-stand's easier RSI head start (no wait) means it shouldn't earn curriculum progress
      // any more than push-from-crouch does.
      pushStartFromStandPose_ = uniformSampler(0.0, 1.0) < kPushStandFrac_;
      gc_ = pushStartFromStandPose_ ? gc_init_ : gc_push_;
      pushMinHeight_ = 10.0;
      pushAccelStreak_ = 0;
      pushAccelStreakCount_ = 0;
      jumpToggleTimer_ = pushStartFromStandPose_ ? 0.0 : 0.35;
    } else if (startPhase_ == 2) {   // Flight
      // Land-discovery curriculum (07-20): every Flight-start episode begins at takeoff, with the
      // vertical launch speed itself under curriculum (CommandCurriculum::takeoffVz_) instead of being
      // tied to kMaxHeight_. Starts at v_takeoff_start_ (barely-leaves-the-ground jumps, easy landings)
      // and advances by advance_vz_ once land_rate — the success rate of Flight-start episodes
      // specifically, see recordFlightEpisodeDone() above — clears quality_rate_. Only active before
      // lim_h_ starts advancing; the lateRegime hardcoded stand/land split above means startPhase_ is
      // never 2 again once it does, so the curriculum is naturally frozen from that point on.
      gc_ = gc_takeoff_;
      gv_[2] = commandCurriculum_.getTakeoffVz();
      jumpToggleTimer_ = 0.6;  // ~time a real jump would already have used reaching takeoff
    } else {                          // Land
      gc_ = gc_flight_;
      // gv_ left at gv_init_ (zero) — Land-start episodes are meant to teach land->stand recovery
      // specifically, not impact absorption; the actual falling/impact behavior is learned through
      // Flight-start episodes falling under real gravity into their own Flight->Land transition.
      // Toggle pre-seeded fixed at 2.0s elapsed (07-29, was sampled 1.0-2.0s) — leaves exactly 1.0s of
      // this inherited toggle's budget to reach a genuine Stand before it expires. This first, inherited
      // cycle never earns success on its own even if it lands stably — a Land-start episode must
      // actually complete a full *second*, self-initiated cycle (push, flight, land, stable) to succeed
      // (see toggleCycleEarnsSuccess_ and updateJumpToggle()/updateJumpPhase()).
      jumpToggleTimer_ = 2.0;
      toggleCycleEarnsSuccess_ = false;
    }
    pTarget_.tail(nJoints_) = gc_.tail(nJoints_);

    footInContact_.clear();
    suddenSlipOccurrence_.reset();

    // Scoped to Stand-start, push-from-stand, and Land-start only (07-29): these are the three RSI
    // branches whose starting pose is meant to be "standing-ish," where the network needs to generalize
    // across a neighborhood of near-nominal poses rather than overfitting to one exact configuration
    // (motivated by land-init's second-cycle Push failing to trigger from a not-quite-canonical
    // post-recovery stance — see claude/summaries for the diagnosis). Push-from-crouch and Flight-start
    // keep their exact fixed RSI poses unrandomized.
    bool applyInitialStateRand = envFlags_["initial_state_rand"]
        && (startPhase_ == 0 || startPhase_ == 3 || (startPhase_ == 1 && pushStartFromStandPose_));
    // Land-start keeps the original scheme (full roll/pitch/yaw axis-angle tilt, std 0.1 rad, symmetric
    // gaussian joint noise) — unchanged. Stand-start (07-29 cont.) also gets roll/pitch tilt, but a
    // smaller std (0.05 rad) — these episodes are meant to start from a mostly-but-not-perfectly
    // balanced standing pose. Push-from-stand stays yaw-only, roll/pitch held exactly level (unchanged).
    // Stand-start uses the narrower, asymmetric joint-noise scheme below regardless of tilt: HFE/KFE
    // uniform in [-7,+7]deg, HAA uniform outward-only in [0,+7]deg (never inward), sampled
    // independently per leg. Push-from-stand (07-29 cont., 2nd revision) is narrower still: HFE/KFE
    // get no randomization at all, and HAA gets a single outward-only magnitude in [0,7]deg shared by
    // all four legs (same flare amount everywhere, not independently sampled per leg) — a uniform
    // flare rather than per-leg noise.
    bool isLandStartRand = applyInitialStateRand && startPhase_ == 3;
    bool isPushFromStandRand = applyInitialStateRand && startPhase_ == 1;
    // Curriculum-scaled magnitude (07-30-15-32-34 run cont.): the 07-30-15-32-34 run showed
    // full-magnitude randomization from iter.0 letting the policy discover a degenerate crouch (HAA at
    // 0deg, all four shanks flat on the ground) before it had any real crouch posture to anchor to —
    // giving initial_state_rand its own ramp means early episodes start close to the exact nominal RSI
    // pose and only gradually widen toward the full tilt/joint-noise magnitudes below as training
    // progresses, rather than the initial motion discovery having to fight full randomization from the
    // very first iteration. Scales every magnitude in this block uniformly (tilt angle, yaw range,
    // joint-noise bound/std) — same relative shape, just smaller early on. Uses "near_zero_start"
    // ([0, 0.01, 0.993], 07-30 cont. — was "correction" [0, 0.1, 0.993]): a lower initial factor keeps
    // the randomization even closer to exact-nominal at iter.0 than correction's already-small 0.1 did.
    const double randCf = curriculums_->operator[]("near_zero_start");
    if (applyInitialStateRand) {
      /// randomize initial state
      raisim::Mat<3, 3> rotMat;
      raisim::Vec<4> quaternion;
      if (isLandStartRand || startPhase_ == 0) {
        raisim::Mat<3, 3> yawRot;
        raisim::Mat<3, 3> pitchRollMat;
        raisim::Vec<3> axis = {normDist_(gen_), normDist_(gen_), normDist_(gen_)};
        axis /= axis.norm();
        double pitchRollStd = (isLandStartRand ? 0.1 : 0.05) * randCf;  // rad; stand-init (07-29 cont.) gets a smaller tilt than land-start
        raisim::angleAxisToRotMat(axis, normDist_(gen_) * pitchRollStd, pitchRollMat);  // roll+pitch tilt only; yaw below stays fully randomized
        raisim::angleAxisToRotMat({0, 0, 1}, uniDist_(gen_) * 2. * M_PI * randCf, yawRot);
        rotMat = pitchRollMat * yawRot;
      } else {
        // Push-from-stand (07-29 cont.): yaw-only — roll/pitch held exactly level.
        raisim::angleAxisToRotMat({0, 0, 1}, uniDist_(gen_) * 2. * M_PI * randCf, rotMat);
      }
      raisim::rotMatToQuat(rotMat, quaternion);

      gc_.head(2).setZero();
      gc_.segment(3, 4) = quaternion.e();

      if (isLandStartRand) {
        // 7 deg (07-29, was 0.3 rad ~= 17.2 deg) — see the applyInitialStateRand scoping comment above.
        // Scaled by randCf (07-29 cont.) — see the correction-curriculum comment above.
        const double kJointNoiseStd = 7.0 * M_PI / 180.0 * randCf;
        for (int i = 0; i < nJoints_; ++i) {
          // Noise around whichever RSI pose was just selected above, not always gc_init_ — otherwise
          // this would silently discard the crouch/flight/land pose and collapse back to nominal.
          double basePose = gc_[i + 7];
          while (true) {
            gc_[i + 7] = basePose + kJointNoiseStd * normDist_(gen_);
            if (gc_[i + 7] > jointLimit_[i + 6][0] && gc_[i + 7] < jointLimit_[i + 6][1])
              break;
          }
        }
      } else if (isPushFromStandRand) {
        // Push-from-stand (07-29 cont., 2nd revision): HFE/KFE untouched (no randomization). HAA gets
        // a single shared outward-only magnitude in [0,+7]deg, sampled once and applied to all four
        // legs with the per-leg outward sign — a uniform flare, not independent per-leg noise. Joint
        // order is [LF,RF,LH,RH]x[HAA,HFE,KFE]; outward sign matches gc_push_/gc_flight_/actionMean_'s
        // flare convention (LF/LH outward=+, RF/RH outward=-). Bound scaled by randCf (07-29 cont.).
        const double kHaaFlareBound = 7.0 * M_PI / 180.0 * randCf;
        double haaFlareMag = uniformSampler(0.0, kHaaFlareBound);
        for (int i = 0; i < nJoints_; ++i) {
          int jointType = i % 3;  // 0=HAA, 1=HFE, 2=KFE
          if (jointType != 0) continue;
          int    leg         = i / 3;  // 0=LF, 1=RF, 2=LH, 3=RH
          double basePose     = gc_[i + 7];
          double outwardSign = (leg % 2 == 0) ? 1.0 : -1.0;
          double candidate    = basePose + outwardSign * haaFlareMag;
          gc_[i + 7] = std::min(std::max(candidate, jointLimit_[i + 6][0]), jointLimit_[i + 6][1]);
        }
      } else {
        // Stand-start (07-29 cont.): uniform bound (not gaussian std) — HFE/KFE symmetric [-7,+7]deg,
        // HAA outward-only [0,+7]deg (never inward), each joint sampled independently. Joint order is
        // [LF,RF,LH,RH]x[HAA,HFE,KFE]; outward sign matches gc_push_/gc_flight_/actionMean_'s flare
        // convention (LF/LH outward=+, RF/RH outward=-). Bound scaled by randCf (07-29 cont.).
        const double kJointNoiseBound = 7.0 * M_PI / 180.0 * randCf;
        for (int i = 0; i < nJoints_; ++i) {
          double basePose  = gc_[i + 7];
          int    jointType = i % 3;  // 0=HAA, 1=HFE, 2=KFE
          int    leg       = i / 3;  // 0=LF, 1=RF, 2=LH, 3=RH
          while (true) {
            if (jointType == 0) {
              double outwardSign = (leg % 2 == 0) ? 1.0 : -1.0;
              gc_[i + 7] = basePose + outwardSign * uniformSampler(0.0, kJointNoiseBound);
            } else {
              gc_[i + 7] = basePose + uniformSampler(-kJointNoiseBound, kJointNoiseBound);
            }
            if (gc_[i + 7] > jointLimit_[i + 6][0] && gc_[i + 7] < jointLimit_[i + 6][1])
              break;
          }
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
    // MOR torque-command architecture (2026-08-10): raibotController::advance() now leaves the
    // robot in ControlMode::FORCE_AND_TORQUE, not PD_PLUS_FEEDFORWARD_TORQUE — RaiSim's own
    // implicit-PD mechanism is bypassed entirely, so the old "zero the feedforward and read back
    // RaiSim's own PD response" trick this function used to rely on no longer produces anything
    // meaningful (there is no implicit PD term left for RaiSim to add). Instead, the PD torque is
    // computed explicitly, every substep, against the actor's held target — pTarget_/vTarget_,
    // this project's own trainManager members, synced once per control step from
    // raibotController via atAction()'s existing robot_->getPdTarget() call, exactly like the
    // reference codebase's applyTorque() reads its own controller_.pTarget_/vTarget_. Read fresh
    // every substep since gc_/gv_ keep evolving under a target held fixed for the whole control
    // step (same reasoning that motivated the old implicit-PD trick in the first place).
    gc_ = robot_->getGeneralizedCoordinate().e();
    gv_ = robot_->getGeneralizedVelocity().e();

    torqueFeedForward_.setZero();
    torqueFeedForward_.tail(nJoints_) =
        jointPGain_.tail(nJoints_).cwiseProduct(pTarget_.tail(nJoints_) - gc_.tail(nJoints_)) +
        jointDGain_.tail(nJoints_).cwiseProduct(vTarget_.tail(nJoints_) - gv_.tail(nJoints_));
    // pdOnlyTorque_ retained, now simply equal to this explicitly-computed PD torque (before
    // friction/MOR) — so downstream reward/diagnostic code reading it (basic_MOR's block in
    // updateReward(), untouched this session per explicit instruction) still reads a sensible,
    // non-tautological value instead of silently reading zero.
    pdOnlyTorque_ = torqueFeedForward_;

    if (envFlags_["joint_friction_rand"]) {
      torqueFeedForward_ += frictionTorques_;
    }

    robot_->setGeneralizedForce(torqueFeedForward_);

    // Physics-based motor MOR (2026-08-10) — see robot/Raibo_MOR.hpp, ported from
    // ~/Downloads/Raibo2 MOR_20260806/Raibo_MOR.hpp. Substep-resolution PER-JOINT torque clip
    // against the real current- and voltage-limited operating region (driver current limit,
    // saturation curve, per-episode-randomized battery EMF via the terminal-voltage-from-last-step
    // feedback loop — see reset_env()), gated on simulate_motor_specs — reviving that
    // previously-dead flag (its old consumer was disabled 2026-08-06) with its original, literal
    // meaning. applyTorqueLimits() clips torqueFeedForward_ in place (via its own
    // setGeneralizedForce() call) and refreshes motor_->power()/power_.terminalVoltage for next
    // substep's voltage equation; evaluateOnly() does the same power/voltage bookkeeping without
    // clipping, so the motor model stays live for diagnostics (basic_MOR, debug.py) even with the
    // clip disabled. Note both branches still pay evaluateOperatingRegion()'s full cost (the
    // voltage-equation solve for all 12 joints) — simulate_motor_specs only gates whether the
    // result is actually applied, not whether it's computed.
    //
    // Battery pack current/power-budget water-filling is deliberately NOT here (2026-08-11,
    // corrected from an earlier same-session design) — it lives entirely in
    // raibotController::advance() instead, once per control step against the actor's own expected
    // torque, not here at substep resolution. This substep clip is per-joint only, unconditionally.
    if (envFlags_["simulate_motor_specs"]) motor_->applyTorqueLimits();
    else                                   motor_->evaluateOnly();

    // Re-read immediately: this is the exact torque about to be integrated (post-MOR-clip if the
    // clip ran this substep). Stored in gf_ for downstream torque reporting/reward reads
    // (getJointStats(), basic_joint_torque/basic_joint_speed, ph1_push_torque_imbalance_*) to consume
    // instead of calling getGeneralizedForce() again later, once integrate() has moved the state
    // forward (07-20 diagnosis, still applicable under the new control mode).
    gf_ = robot_->getGeneralizedForce().e();

    // Per-substep torque/speed history (2026-08-06) — debug.py's torque-speed scatter plots want
    // every physics substep within this control step, not just the last one gf_/gv_ end up holding.
    // Appended here (simulate() runs once per substep, unconditionally — see accumulateSim()'s own
    // per-substep bookkeeping for the same cadence), cleared once per control step in beforeStep().
    // gf_/gv_ are both exactly self-consistent at this point (same instant, no integrate() call in
    // between — see the comment above), so each appended pair genuinely reflects one moment in the
    // robot's real physics trajectory, not a reconstruction.
    substepTorque_.push_back(gf_.tail(nJoints_));
    substepSpeed_.push_back(gv_.tail(nJoints_));
  }

  void beforeStep(raisim::World *world) {
    num_accum_ = 0;
    footSlippage_ = 0.;
    footClearance_ = 0.;
    footGRF_.setZero();
    substepTorque_.clear();
    substepSpeed_.clear();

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
    if (jumpMode_) {
      updateJumpPhase();
      updateJumpToggle();
    }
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
      // basic_joint_torque / basic_joint_speed re-invited (07-27) as simple mean-over-12-joints
      // quadratic penalties, superseding basic_joint_torqueSpeed (07-20/07-23's MOR-aware combined,
      // max-over-joints exponential term — removed 07-27). Motivation: a max-based
      // measure saturates identically the instant any single joint sits at the MOR ceiling (gf_ WAS
      // already physically clipped by simulate()'s torque-saturation correction before the reward
      // ever reads it, so degree-of-saturation information beyond that single joint was lost); a mean
      // over all 12 joints stays differentiable over a much wider operating range instead of pinning
      // to the same value the moment one joint saturates. No clipping — deliberately unbounded.
      // (2026-08-06: simulate()'s torque-space correction is now disabled — see that function — so
      // gf_ here is genuinely raw/unclipped torque, not the post-saturation value the paragraph
      // above describes; the mean-vs-max reasoning itself still holds, just the "why max saturates
      // identically" premise is now historical rather than currently true.)
      {
        double meanTau = gf_.tail(nJoints_).cwiseAbs().mean();
        rewards_->record("basic_joint_torque", std::pow(meanTau / 80.0, 2));  // raw=1.0 at mean|tau|=80 Nm
      }
      {
        double meanSpeed = gv_.tail(nJoints_).cwiseAbs().mean();
        rewards_->record("basic_joint_speed", std::pow(meanSpeed / 31.5, 2));  // raw=1.0 at mean|qd|=31.5 rad/s
      }
      { // basic_joint_accel: mean-over-12-joints quadratic penalty, same convention as
        // basic_joint_torque/basic_joint_speed above. Finite-differenced against prevJointVel_ (last
        // control step's gv_.tail(nJoints_), snapshotted at the end of this jump-mode branch below) —
        // divided by realizedControlDt_, not control_dt_, matching ph1_push_vert_accel_aligned's own
        // finite-difference (see prevWorldVz_) so this stays correct under simulation_dt_rand.
        Eigen::VectorXd jointAccel = (gv_.tail(nJoints_) - prevJointVel_) / realizedControlDt_;
        double meanAccel = jointAccel.cwiseAbs().mean();
        rewards_->record("basic_joint_accel", std::pow(meanAccel / 500.0, 2));  // raw=1.0 at mean|qdd|=500 rad/s^2
      }
      { // basic_MOR (2026-08-10): switched from the old flat-80Nm/taper approximation
        // (motor::getUpperTorqueBoundAtSpeed(), robotParameter.hpp) to the physics-based new MOR
        // (robot/Raibo_MOR.hpp's reachableTorqueBounds() — the same voltage+current-limited model
        // the real substep clip uses, see trainManager::simulate()/Raibo_MOR.hpp::MotorModel).
        // For a joint at (joint-frame) speed `spd` with pre-clip PD torque demand `tau`
        // (controller_->getRawDemandTorque()/getRawDemandSpeed() — unchanged source, still the
        // decision-time-only snapshot raibotController::advance() computes every control step; only
        // the boundary curve compared against changed here):
        //   rotorVelocity = spd * reductionRatio
        //   [rotorLower, rotorUpper] = reachableTorqueBounds(actuator, rotorVelocity, supplyVoltage)
        //     — supplyVoltage = last step's sagged terminal voltage (motor_->power().terminalVoltage,
        //     clamped to [0, voltageMax] — 2026-08-11: voltageMax, the pack's real fixed ceiling, not
        //     emf, since terminal voltage can genuinely exceed emf during regen), the exact same
        //     quantity evaluateOperatingRegion() itself reads, so this reward's boundary matches what
        //     the real clip would have enforced this instant.
        //   [jointLower, jointUpper] = [rotorLower, rotorUpper] * reductionRatio, then intersected
        //     with the URDF torque limits the same way the real clip does (a no-op in practice given
        //     how generously urdf_actuation_limit is set, but kept for exactness).
        //   violation = however far tau sits outside [jointLower, jointUpper], 0 if inside — replaces
        //     the old hand-derived driving/braking-quadrant split entirely: the new model's voltage
        //     equation already produces the correct (and not necessarily symmetric) asymmetry between
        //     driving and braking on its own, with no separate case needed.
        // Slope 0.3->0.1 (this session) — the new curve reads on a different raw-value scale than the
        // old one, and hasn't otherwise been retuned; cfg coefficient (-0.7) also still carried over
        // unchanged from the old curve, not yet retuned against either the new boundary or slope.
        // Max (peak) over 12 joints, not mean — targets the single worst-offending joint, same as
        // before.
        constexpr double kMorSlope = 0.1;
        const Eigen::VectorXd& torque = controller_->getRawDemandTorque();
        const Eigen::VectorXd& speed  = controller_->getRawDemandSpeed();
        const mor::ActuatorParameters& actuatorParams = motor_->actuator(0);  // uniform across all 12 joints
        // Clamped to voltageMax (the pack's real fixed ceiling), not emf (this episode's own state
        // of charge) — during regen, terminal voltage can genuinely sit above emf, see
        // Raibo_MOR.hpp's PowerSource::voltageMax comment.
        const double supplyVoltage = std::clamp(motor_->power().terminalVoltage, 0.0, motor_->powerSource().voltageMax);
        double raw_peak = 0.0;
        for (int i = 0; i < nJoints_; ++i) {
          double tau = torque[i];
          double spd = speed[i];
          double rotorVelocity = spd * actuatorParams.reductionRatio;
          mor::TorqueBounds rotorBounds = mor::reachableTorqueBounds(actuatorParams, rotorVelocity, supplyVoltage);
          mor::TorqueBounds jointBounds = mor::intersectWithURDFLimits(
              {rotorBounds.lower * actuatorParams.reductionRatio, rotorBounds.upper * actuatorParams.reductionRatio},
              motor_->jointTorqueMin()[i], motor_->jointTorqueMax()[i]);
          double violation = std::max({0.0, tau - jointBounds.upper, jointBounds.lower - tau});
          raw_peak = std::max(raw_peak, kMorSlope * violation);
        }
        rewards_->record("basic_MOR", raw_peak);  // no clip — unbounded but bounded-slope, continuous
      }
      { // basic_battery_limit (2026-08-19): soft substitute for the now-disabled battery
        // water-filling action clip (raibotController.hpp's advance(), stage 2 — see that function's
        // comment). With hard pack-current enforcement gone, nothing else keeps the battery draw
        // inside [batteryCurrentMin_, batteryCurrentMax_] except this shaping term. Reads
        // controller_->getBatteryCurrentDemand() — the equivalent pack current implied by the
        // (still per-joint-MOR-clipped, but no longer water-filled) decision-time torque demand,
        // same decision-time-only convention as basic_MOR's rawDemandTorque_/rawDemandSpeed_ above.
        //
        // Linear redesign (2026-08-19, user-directed, 3rd shape this session — see claude/summary.md
        // for the full history: an unbounded plain exponential and then that same exponential
        // min()-clipped at 1000 both diverged training to -inf/NaN; a saturating exponential fixed
        // that, then was replaced here by a simpler, genuinely-unbounded linear ramp once analysis
        // showed linear growth structurally cannot reproduce the float32-overflow failure mode —
        // equal steps in I only ever ADD a constant to the penalty, never MULTIPLY it, so no
        // physically-reachable current excursion can blow it up the way the original exponential did
        // (discharge-side I is hard-bounded to ~190-206A by MotorModel's own demand-to-current
        // inversion; reaching even 1e10 raw on the steep regen side would need I on the order of
        // 1e8 A, which is not physically reachable and would indicate a problem elsewhere if it ever
        // occurred).
        //
        // Slope softened + symmetrized (2026-08-21, user-directed): the original 4.75/19 raw/amp
        // asymmetric slopes were found to be blocking CommandCurriculum's lim_h from advancing past
        // 1.07m — the penalty was strong enough that the policy simply avoided any push aggressive
        // enough to need more current, rather than the height command actually being unreachable.
        // Simplified from the old two-parameter (margin value + boundary value) ramp to a single
        // symmetric slope with a single margin: raw=0 up to a 2A margin inside each boundary, then
        // grows linearly at the same 3 raw/amp on both sides, reaching raw=6 exactly at
        // battery_current_max/battery_current_min. Still two independent one-sided ramps, each
        // max(0, ...)-floored so the safe interior stays exactly zero; still unbounded past the
        // boundary, no clip anywhere.
        const double I = controller_->getBatteryCurrentDemand();
        constexpr double kMargin = 2.0;  // A, margin inside each boundary where raw is still 0 (both sides)
        constexpr double kSlope  = 3.0;  // raw/amp, symmetric — raw=6 exactly at battery_current_max/_min
        const double zeroHi = batteryCurrentMax_ - kMargin;  // 38 given current cfg
        const double zeroLo = batteryCurrentMin_ + kMargin;  // -8 given current cfg
        double hiPenalty = std::max(0.0, kSlope * (I - zeroHi));
        double loPenalty = std::max(0.0, kSlope * (zeroLo - I));
        rewards_->record("basic_battery_limit", hiPenalty + loPenalty);
      }
      rewards_->record("basic_smoothness",  std::min(20.0, (pTargetSequence_[0] - pTargetSequence_[1]).squaredNorm()));
      { // basic_haa_pos / basic_hfe_pos / basic_kfe_pos: per-joint-type deviation from the phase's target
        // pose (stand->gc_init_, push->gc_push_, flight->gc_flight_, land->gc_land_), mean over 4 legs,
        // measured against the phase target in every phase including Push (the old Push-phase dead
        // zone — zero inside [20°,60°] HFE / [-100°,-47°] KFE, quadratic outside — has been removed).
        // Per-phase weight: Stand/Push/Land 1x, Flight 5x. Push reverted 3x->1x (08-01): the 07-30
        // clip on hfe_pos/kfe_pos's raw value in Push (see below) combined with a 3x weight meant
        // deep-crouch deviation saturated the clip quickly, decoupling further descent from any
        // penalty growth — while ph1_push_crouch kept paying more for continued descent (uncapped at
        // the time), creating a structural incentive to over-crouch once past the clip (see
        // claude/summary.md's crouch-termination local-optimum analysis). 1x pushes the clip's
        // saturation point deeper (narrowing the over-crouch window); ph1_push_crouch's own velocity
        // clip (added same session, see updateJumpReward()) addresses the other half directly. Push
        // was briefly restored to 3x (08-01 cont.) then reverted back to 1x same session.
        const Eigen::VectorXd& gc_target = (jumpPhase_ == 0) ? gc_init_
                                          : (jumpPhase_ == 1) ? gc_push_
                                          : (jumpPhase_ == 2) ? gc_flight_
                                          : gc_land_;
        const double phaseWeight = (jumpPhase_ == 2) ? 5.0 : 1.0;

        double haaScore = 0.0, hfeScore = 0.0, kfeScore = 0.0;
        for (int i = 0; i < 4; ++i) {
          double dHaa = gc_.tail(nJoints_)(3 * i)     - gc_target.tail(nJoints_)(3 * i);
          double dHfe = gc_.tail(nJoints_)(3 * i + 1) - gc_target.tail(nJoints_)(3 * i + 1);
          double dKfe = gc_.tail(nJoints_)(3 * i + 2) - gc_target.tail(nJoints_)(3 * i + 2);
          haaScore += dHaa * dHaa;
          hfeScore += dHfe * dHfe;
          kfeScore += dKfe * dKfe;
        }
        // Push-phase clip on hfe_pos/kfe_pos raw values (07-30): debug.py's new per-step HFE/KFE
        // angle print traced a huge basic_hfe_pos/basic_kfe_pos penalty spike to the step right
        // before takeoff — the fully-extended leg at that instant is, by construction, the pose
        // furthest from gc_push_ (the crouch target these are measured against), so the penalty
        // fights the push itself at exactly the moment it's supposed to be rewarded. Clipping the
        // *total* (coefficient-applied) penalty at -3 in Push only: raw ceilings of 0.4 (hfe) / 0.8
        // (kfe) give raw*coeff = 0.4*7.0 = 0.8*3.5 = 2.8 (basic_hfe_pos: 0.0>>-7.0, basic_kfe_pos:
        // 0.0>>-3.5 in cfg.yaml), just under the -3 target — a deliberately round, easy-to-reason-
        // about raw threshold rather than the exact 3/7=0.4286 / 3/3.5=0.857. Stand/Flight/Land are
        // unaffected — this only fires while jumpPhase_==1.
        double hfeRaw = phaseWeight * hfeScore / 4.0;
        double kfeRaw = phaseWeight * kfeScore / 4.0;
        if (jumpPhase_ == 1) {
          hfeRaw = std::min(hfeRaw, 0.4);
          kfeRaw = std::min(kfeRaw, 0.8);
        }
        // basic_kfe_pos clip extended to Flight (2026-08-19): same -2.8 total-penalty ceiling as
        // Push (raw 0.8 * coeff -3.5 = -2.8, see the Push clip's comment above) — kfe only, not hfe,
        // per instruction. Flight's phaseWeight=5x reaches this raw ceiling far sooner than Push's
        // 1x does, but the targeted total-penalty magnitude is identical.
        if (jumpPhase_ == 2) {
          kfeRaw = std::min(kfeRaw, 0.8);
        }
        rewards_->record("basic_haa_pos", phaseWeight * haaScore / 4.0);
        rewards_->record("basic_hfe_pos", hfeRaw);
        rewards_->record("basic_kfe_pos", kfeRaw);
      }
      // basic_joint_symmetry (07-27): mean of the 6 squared left-right pairwise joint-angle values
      // from getLeftRightAsymmetry() (front-hind pairs NOT compared; HAA uses a sum, not a
      // difference, per that function's sign-convention comment). Normalized so raw=1.0 at a mean
      // pairwise value of 5°; active every phase, not phase-gated; no clipping.
      {
        constexpr double kSymRefRad = 5.0 * M_PI / 180.0;
        rewards_->record("basic_joint_symmetry", getLeftRightAsymmetry() / (kSymRefRad * kSymRefRad));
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
      // basic_foot_contact (08-04): combines the old ph0_stand_foot_contact and ph3_land_foot_contact
      // (identical formula, allFeetInContact()?1:0, duplicated per-phase) into one term, and extends
      // it to Push as well — Stand/Push/Land all want the same "stay grounded on all 4 feet" signal;
      // only Flight is genuinely airborne by design. Named basic_* despite being phase-gated (not
      // active in every phase, unlike this project's other basic_* terms) because the user asked for
      // it under that name; gated directly on jumpPhase_ here rather than inside updateJumpReward()'s
      // per-phase if/else blocks, since it spans three of them.
      rewards_->record("basic_foot_contact",
                        (jumpPhase_ != 2) ? (allFeetInContact() ? 1.0 : 0.0) : 0.0);
      /// phase-specific jump rewards
      updateJumpReward();
      prevJointVel_ = gv_.tail(nJoints_);  // basic_joint_accel's finite-difference base for next step
      return;
    }

    Eigen::Vector3d command = command_;
    if (standingMode_) command.setZero();

    double hsPromotion = command.head(2).norm() > 1.5 ? 1.0 + 0.5 * std::pow(command.head(2).norm() - 1.5, 2) : 1.0;

    // rewards_->record("cmd_angular", std::exp(-1.5 * pow(command(2) - bodyAngularVel_(2), 2)));  // locomotion only
    // rewards_->record("air_time", airTimeScore_);  // locomotion only
    rewards_->record("basic_joint_torque", robot_->getGeneralizedForce().e().tail(nJoints_).squaredNorm());
    rewards_->record("basic_joint_speed", gv_.tail(12).squaredNorm());
    {
      Eigen::VectorXd jointAccel = (gv_.tail(nJoints_) - prevJointVel_) / realizedControlDt_;
      double meanAccel = jointAccel.cwiseAbs().mean();
      rewards_->record("basic_joint_accel", std::pow(meanAccel / 500.0, 2));  // raw=1.0 at mean|qdd|=500 rad/s^2
    }
    // rewards_->record("foot_slip", footSlippage_);  // locomotion only
    rewards_->record("basic_smoothness", (pTargetSequence_[0] - pTargetSequence_[1]).squaredNorm());
    prevJointVel_ = gv_.tail(nJoints_);  // basic_joint_accel's finite-difference base for next step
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
    /// + body height above ground (1) + foot GRF body frame 3D×4 feet (12) + jump phase, 2-value
    /// sinusoidal embedding (2) + foot contact bool×4 feet (4, added 07-27 — see below) = 22. Jump phase
    /// moved here from the actor's stacked history (07-14, per mentor feedback 07-10) — real hardware
    /// has no ground-truth phase signal, so the actor shouldn't condition on one, but the critic
    /// (value function only, not deployed) can still use it as a privileged shaping signal. (The actor
    /// does separately get the deployable jump-toggle bit as of 07-29 — see
    /// raibotController::CMD_DIM's comment — which is a different, coarser signal than this one.)
    /// Sinusoidal embedding (07-29, replaces the old 2-bit Gray code): theta=0/pi/2/pi/3pi/2 for
    /// stand/push/flight/land respectively, encoded as (cos theta, sin theta) — stand=(1,0),
    /// push=(0,1), flight=(-1,0), land=(0,-1). Not a function of continuous time (phase transitions are
    /// still instantaneous jumps between these 4 fixed points, not interpolated); the point is a
    /// zero-centered, unit-circle embedding rather than raw {0,1} bits.
    double phaseCos, phaseSin;
    switch (jumpPhase_) {
      case 0:  phaseCos =  1.0; phaseSin =  0.0; break;  // Stand
      case 1:  phaseCos =  0.0; phaseSin =  1.0; break;  // Push
      case 2:  phaseCos = -1.0; phaseSin =  0.0; break;  // Flight
      default: phaseCos =  0.0; phaseSin = -1.0; break;  // Land
    }
    // Foot contact bool, ground-truth (07-27): contactStateCur_ is recomputed every substep directly
    // from RaiSim's own contact solver (same ground-truth source basic_foot_slip's investigation
    // confirmed, see claude/summary.md 07-20), in footIndices_ order (LF,RF,LH,RH) — same order as the
    // footGRF_ columns above. Added because jumpPhase_'s label is debounced (0.02s persistence in
    // updateJumpPhase()'s Push->Flight/Flight->Land transitions) and therefore lags the true contact
    // event by 1-2 steps right at takeoff/touchdown — this gives the critic the undelayed ground-truth
    // signal instead of only the phase label's delayed view of it.
    asymObservation_ << gv_(0), gv_(1), gv_(2),
        gc_[2] - groundHeight_,
        footGRF_.col(0), footGRF_.col(1), footGRF_.col(2), footGRF_.col(3),
        phaseCos, phaseSin,
        contactStateCur_[0] ? 1.0 : 0.0,
        contactStateCur_[1] ? 1.0 : 0.0,
        contactStateCur_[2] ? 1.0 : 0.0,
        contactStateCur_[3] ? 1.0 : 0.0;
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

    // Not stable in toggle (07-29, set by updateJumpToggle()): the jump toggle expired and forced the
    // Land->Stand transition, but landingStableDuration_ hadn't reached 0.5s at that instant — the
    // policy never genuinely stabilized within its fixed window. Standard terminal penalty, same as any
    // other failure mode here — cuts off and penalizes a Land phase that never settles, driven by the
    // toggle's clock rather than a separate phaseTimer_ threshold.
    if (jumpMode_ && notStableInToggle_) {
      terminalReward  = static_cast<float>(terminalRewardCoeff_);
      jumpDoneReason_ = 8;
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

  // Piped to the actor via raibotController::setJumpToggle() — see CMD_DIM's comment there for why
  // this (unlike jumpPhase_) is safe/deployable to give the actor directly.
  //
  // Continuous jump-command signal (changed from a flat 1.0, same session): 1.0 the instant a jump
  // command fires, decaying *linearly* to 0.0 over kJumpToggleDuration_, floored at 0.0 thereafter
  // (and always 0.0 during Stand, i.e. whenever jumpToggle_ is false) — motivated by RSI+toggle
  // combinations proving confusing when the actor only ever sees a flat "mid-jump y/n" bit (same
  // failure rate observed even from genuine Stand-init episodes, not just Land-init, ruling out a
  // pose/RSI-specific explanation and pointing at the observation itself). This is purely a change to
  // what's *exposed*: jumpToggle_ (bool) and jumpToggleTimer_ still drive all the actual FSM logic
  // (blocking Push/Flight from expiring early, forcing Land->Stand, success/notStableInToggle_
  // classification) completely unchanged — this getter is the only thing reading them differently.
  // Known, accepted limitation: since jumpToggleTimer_ keeps ticking (blocked, not reset) while
  // genuinely still in Push/Flight past kJumpToggleDuration_, a slow/high jump that overruns the
  // window will show 0.0 here while still actually active — the linear decay is a fixed clock, not a
  // true phase-progress readout, since actual Push+Flight+Land duration varies with commanded height.
  double getJumpToggle() const {
    if (!jumpToggle_) return 0.0;
    return std::max(0.0, 1.0 - jumpToggleTimer_ / kJumpToggleDuration_);
  }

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

  // Jump-command delay window (07-29): tighter once CommandCurriculum's lim_h has advanced (standing
  // and jumping are already mastered by then), wider before it (early exploration benefits from a
  // longer, more deliberate Stand period) — see jumpCommandDelayMin_/Max_/MinLate_/MaxLate_'s cfg keys.
  double sampleJumpCommandDelay() {
    bool late = commandCurriculum_.getLimH() > 0.0;
    return uniformSampler(late ? jumpCommandDelayMinLate_ : jumpCommandDelayMin_,
                          late ? jumpCommandDelayMaxLate_ : jumpCommandDelayMax_);
  }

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
  std::vector<double> getLastPerJointStatsSigned() const { return lastPerJointStatsSigned_; }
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

  // Every physics substep's (torque, speed) from the control step just completed (2026-08-06) —
  // see substepTorque_/substepSpeed_'s own comment (simulate()) for why. Layout: all torque samples
  // flattened (numSubsteps*nJoints_, joint-major within each substep) followed by all speed samples,
  // same [torques..., speeds...] halves convention as getPerJointStatsSigned() above, just longer —
  // Python-side reshapes using the returned length (numSubsteps isn't fixed: simulation_dt_rand
  // varies simulationPerControl_'s effective substep count only if action delay changes which
  // substep advance() lands on, and episodes can end mid-control-step).
  std::vector<double> getSubstepPerJointStatsSigned() const {
    return _flattenSubstepStats(substepTorque_, substepSpeed_);
  }

  std::vector<double> getLastSubstepPerJointStatsSigned() const {
    return _flattenSubstepStats(lastSubstepTorque_, lastSubstepSpeed_);
  }

  // [DEBUG] Raw joint angles (07-30), radians, gc_.tail(nJoints_) directly — [LF,RF,LH,RH]x[HAA,HFE,KFE]
  // order, same as getPerJointStats()/getPerJointStatsSigned(). For debug.py's per-step HFE/KFE angle
  // tracking (investigating basic_hfe_pos/basic_kfe_pos penalty spikes right before takeoff) — needed
  // because the actor obs's joint-angle slice is noised (randomizeState()) and normalized, neither of
  // which this should be for a diagnostic read of the true simulated pose.
  std::vector<double> getJointAngles() const {
    std::vector<double> out(nJoints_);
    for (int i = 0; i < nJoints_; ++i) out[i] = gc_[i + 7];
    return out;
  }
  std::vector<double> getLastJointAngles() const { return lastJointAngles_; }

  // [DEBUG] Direct body-state readout (07-30) — height above ground, world-frame linear velocity —
  // for debug.py's per-step h/vz/vx/vy tracking. Reads gc_/gv_ directly (same values
  // asymObservation_'s first 4 slots use, already synced by afterStep() before this point in the
  // step). Added to replace an earlier approach that called env.observe() a second time per step to
  // get this: observe() is not a pure read — buildActorObs() calls randomizeState() (draws from the
  // shared RNG gen_ that also drives domain randomization) and, when historyInput_ is on, pushes a
  // frame into the history stack — a diagnostic-only extra call was silently desyncing the RNG
  // stream everything else draws from, changing the actual randomized physics of the run being
  // watched. This has no such side effects. Order: [height, vx, vy, vz].
  std::vector<double> getBodyState() const {
    return {gc_[2] - groundHeight_, gv_[0], gv_[1], gv_[2]};
  }
  std::vector<double> getLastBodyState() const { return lastBodyState_; }
  double getVzRequired() const { return lastVzRequired_; }

  // [DEBUG] This episode's fixed battery EMF (V), sampled once in reset_env() — see
  // robot/Raibo_MOR.hpp/this file's own EMF-sampling comment there. For debug.py's torque-speed
  // MOR reference lines: the true instantaneous boundary uses motor_->power().terminalVoltage
  // (sagged under load, changes every substep), but emf (the unloaded/best-case ceiling, fixed
  // for the whole episode) is the more useful single reference curve to overlay on a whole
  // episode's scatter plot.
  double getMotorEmf() const { return motor_->powerSource().emf; }

  // Read-only access for raibotController's action-level clip (2026-08-11) — see
  // raibotController.hpp's setMotorModel()/advance(). Wired once from Environment.hpp's
  // constructor, right after create() below has actually constructed motor_.
  const mor::MotorModel* getMotorModel() const { return motor_.get(); }

  void setFixedCommand(double h, double vx, double vy) {
    commandCurriculum_.setFixedCommand(h, vx, vy);
  }

  // [TEST] tester.py support (07-30): same effect as setFixedCommand(), but takes effect immediately
  // instead of waiting for the next reset_env() — tester.py's whole point is playing many jump cycles
  // back-to-back inside one continuous episode (auto-reset disabled), so there is no "next reset" to
  // wait for. Mirrors exactly what reset_env() itself does with the command (sampleCommand() ->
  // kMaxHeight_ refresh -> reset_cmd() rebuilds command_ from the freshly-sampled vx/vy) without
  // touching anything else reset_env() does (RSI pose, phase, timers). kMaxHeight_ is re-read every
  // step by Environment::updateInputs() regardless, so the height command takes effect on the very
  // next step; vx/vy require the caller (Environment::setCommandLive()) to also push the returned
  // command into raibotController via setCommand(), same as reset() does.
  Eigen::Vector3f setCommandLive(double h, double vx, double vy) {
    commandCurriculum_.setFixedCommand(h, vx, vy);
    commandCurriculum_.sampleCommand(gen_);
    kMaxHeight_ = commandCurriculum_.getHCmd();
    return reset_cmd();
  }

  // [DEBUG] debug.py RSI override — forces reset_env()'s startPhase_ draw to always return `phase`
  // (0=stand,1=push,2=flight,3=land), persistent until called again. Pass -1 to clear the override and
  // go back to normal RSI sampling (phaseRatio_/kLateStandFrac_).
  void setForcedStartPhase(int phase) { forcedStartPhase_ = phase; }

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
  //
  // jumpToggle_/jumpToggleTimer_ (07-30): this function predates the jump-toggle redesign and
  // originally only touched jumpPhase_ — fine back when the actor observed ground-truth phase
  // directly, but the actor no longer does (see getJumpToggle()'s comment); it now infers "am I
  // mid-jump" purely from jumpToggle_'s decaying signal, and updateJumpToggle() (which drives the
  // automatic Land->Stand transition) early-returns while jumpToggle_ is false. Leaving jumpToggle_
  // untouched here left both broken under tester.py: the actor never saw a jump-in-progress signal
  // after a forced Push, and Land never returned to Stand on its own, breaking continuous multi-jump
  // playback. Restoring the same invariant enterPhase() maintains (true throughout Push/Flight/Land,
  // false throughout Stand) fixes both.
  void forceJumpPhase(int phase) {
    jumpPhase_             = phase;
    phaseTimer_            = 0.0;
    flightPersistDuration_ = 0.0;
    landingStableDuration_ = 0.0;
    phaseStartPos_         = gc_.head(2);
    if (phase == 0) jumpCommandDelay_      = sampleJumpCommandDelay();
    if (phase == 1) { pushMinHeight_ = 10.0; pushAccelStreak_ = 0; pushAccelStreakCount_ = 0; }
    if (phase == 2) maxBodyHeightAchieved_ = gc_(2);
    jumpToggle_              = (phase != 0);
    jumpToggleTimer_         = 0.0;
    if (phase != 0) toggleCycleEarnsSuccess_ = true;
  }

  void curriculumUpdate() {
    rewards_->applyCurriculum("basic_joint_torque",   curriculums_->operator[]("near_zero_start"));  // re-invited 07-27
    rewards_->applyCurriculum("basic_joint_speed",    curriculums_->operator[]("near_zero_start"));  // re-invited 07-27
    rewards_->applyCurriculum("basic_joint_accel",    curriculums_->operator[]("near_zero_start"));  // added 08-12, same curriculum as basic_joint_torque/basic_joint_speed
    rewards_->applyCurriculum("basic_MOR",            curriculums_->operator[]("slow"));  // added 07-27 as basic_peak_pdTorque on 'pd_torque', renamed 'slow' 07-28, reshaped/renamed basic_MOR 08-01
    rewards_->applyCurriculum("basic_battery_limit",  curriculums_->operator[]("slow"));  // added 08-19, soft substitute for the disabled water-filling clip; near_zero_start->slow same session (user-directed, same treatment as basic_MOR/basic_joint_symmetry, both found to block early push/crouch discovery when ramped at near_zero_start's pace)
    rewards_->applyCurriculum("basic_smoothness",     curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_haa_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_hfe_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_kfe_pos",         curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_orientation",     curriculums_->operator[]("correction"));
    rewards_->applyCurriculum("basic_roll_pitch",      curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_drift",           curriculums_->operator[]("correction"));
    rewards_->applyCurriculum("basic_foot_slip",       curriculums_->operator[]("near_zero_start"));
    rewards_->applyCurriculum("basic_foot_contact",    curriculums_->operator[]("correction"));  // added 08-04, combines old ph0_stand_foot_contact/ph3_land_foot_contact, now also active in Push
    rewards_->applyCurriculum("basic_joint_symmetry",  curriculums_->operator[]("slow"));  // added 07-27, moved from near_zero_start to slow 07-28 (same discovery-blocking issue as basic_MOR)
    rewards_->applyCurriculum("ph1_push_torque_imbalance_type", curriculums_->operator[]("near_zero_start"));  // revived 07-28, see updateJumpReward()

    if (jumpMode_) {
      double cf = curriculums_->operator[]("correction");
      rewards_->applyCurriculum("cmd_angular",                  cf);
      /// Phase 0 — Stand: see basic_foot_contact above (now shared across Stand/Push/Land)
      /// Phase 1 — Push-off
      rewards_->applyCurriculum("ph1_push_vert_vel_aligned",    curriculums_->operator[]("correction"));
      rewards_->applyCurriculum("ph1_push_vert_accel_aligned",  curriculums_->operator[]("correction"));
      rewards_->applyCurriculum("ph1_push_crouch",               curriculums_->operator[]("correction"));
      /// Phase 2 — Flight
      rewards_->applyCurriculum("ph2_flight_vel",               cf);
      /// Phase 3 — Land: see basic_foot_contact above (now shared across Stand/Push/Land)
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
  // Shared by getSubstepPerJointStatsSigned()/getLastSubstepPerJointStatsSigned() — see
  // getSubstepPerJointStatsSigned()'s comment for the [torques..., speeds...] layout.
  std::vector<double> _flattenSubstepStats(const std::vector<Eigen::VectorXd>& torque,
                                            const std::vector<Eigen::VectorXd>& speed) const {
    std::vector<double> out;
    out.reserve(2 * torque.size() * nJoints_);
    for (const auto& v : torque) for (int i = 0; i < nJoints_; ++i) out.push_back(v[i]);
    for (const auto& v : speed)  for (int i = 0; i < nJoints_; ++i) out.push_back(v[i]);
    return out;
  }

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
  raibotController *controller_;  // see create()'s comment; consumed by basic_MOR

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
  Eigen::Vector4d phaseRatio_ = {0.0, 1.0, 0.0, 0.0};  // RSI start-phase ratio [stand,push,flight,land] — see create()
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
  Eigen::VectorXd pdOnlyTorque_;  // pure PD(state) torque demand, before MOR saturation — see simulate(); consumed by basic_MOR
  std::map<std::string, bool> envFlags_;

  /// physics-based motor + battery MOR (2026-08-10) — see robot/Raibo_MOR.hpp, create(), reset_env(), simulate()
  std::unique_ptr<mor::MotorModel> motor_;
  mor::SeriesResistance batteryResistance_;
  double batteryVoltageMin_   = 72.0;
  double batteryVoltageMax_   = 83.0;
  double batteryVoltageStart_ = 77.5;  // EMF curriculum anchor — see reset_env()'s uniformSamplerUnderCurriculum() call
  double batteryCurrentMin_   = -10.0;
  double batteryCurrentMax_   = 45.0;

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
  double jumpCommandDelayMin_        = 1.0;  // pre-lim_h-advance window; always overwritten by READ_YAML in create() — these defaults only matter if that ever fails to run
  double jumpCommandDelayMax_        = 1.5;
  double jumpCommandDelayMinLate_    = 0.5;  // post-lim_h-advance window (07-29) — see sampleJumpCommandDelay()
  double jumpCommandDelayMaxLate_    = 1.0;
  double noJumpProb_                 = 0.0;  // fraction of Stand/Land-reaching episodes that never get a jump command; only applied once lim_h has advanced — see sampleJumpCommandDelay()'s sibling gating in reset_env()
  bool   noJumpEpisode_              = false; // sampled once per episode when startPhase_ is 0 or 3; forces jumpCommandDelay_ past max_time_
  bool   pushStartFromStandPose_     = false; // set in reset_env() only when startPhase_==1; true iff this Push-start RSI episode began from gc_init_ (not gc_push_) — kept alongside genuine Stand-start (07-29) purely for extra crouch-from-standing practice volume during the bootstrap window; does NOT gate CommandCurriculum recording (that's Stand/Land-start only, see reset_env())
  bool   descendingFlightStart_      = false; // retired 07-20 alongside the descending-mid-flight RSI branch it flagged (see reset_env()'s Flight-start case) — never set true anymore, kept (not deleted) since placeAboveGround() still reads it at !descendingFlightStart_, which is now just always true
  // ── Jump toggle (07-29, fixed same session) ────────────────────────────────────────────────────
  // Internal FSM state, distinct from ground-truth jumpPhase_. Invariant: true throughout Push/Flight/
  // Land, false throughout Stand, always — flips true->false only together with the Land->Stand
  // transition itself (see updateJumpToggle()), and false->true only together with a genuine Stand->Push
  // transition (see updateJumpPhase()). No contact sensing required, unlike jumpPhase_ itself.
  // Everything below and updateJumpToggle() consume this purely as a bool — the actor never sees this
  // raw value directly; getJumpToggle() derives a continuous decaying signal from it (and
  // jumpToggleTimer_) instead, fed via raibotController::setJumpToggle() (Environment.hpp's
  // updateInputs()) — see getJumpToggle()'s comment for why and how.
  bool   jumpToggle_                 = false;
  double jumpToggleTimer_            = 0.0;   // seconds since jumpToggle_ last became true
  static constexpr double kJumpToggleDuration_ = 3.0;  // s — see updateJumpToggle(); derived from a full push+flight+land duration budget, re-checked against h_max=1.6-1.8m worst cases (see claude/summaries — 07-29 jump-toggle design discussion)
  // True unless *this specific toggle cycle* is a Land-start episode's first, RSI-inherited one, which
  // never earns success even if it lands stably (07-29, corrected same session — a Land-start episode
  // must actually complete a full second cycle, not just fire the second command, to succeed). Set true
  // whenever a genuine new Stand->Push transition fires (see updateJumpPhase()'s phase==0 branch);
  // consumed by updateJumpToggle()'s Land->Stand success check.
  bool   toggleCycleEarnsSuccess_    = true;
  // Set by updateJumpToggle() when the toggle expires while jumpPhase_==3 (Land) and
  // landingStableDuration_ hasn't reached 0.5s at that instant — consumed by isTerminalState() as a
  // standard penalty terminal, reason 8 ("not stable in toggle").
  bool   notStableInToggle_          = false;
  static constexpr double kLateStandFrac_ = 0.9;  // see reset_env(); once lim_h_>0, fraction of episodes that start in Stand rather than Land (hardcoded, not cfg — same pattern as kPushStandFrac_ below)
  double pushMinHeight_              = 10.0;  // running min body height so far this Push visit (10.0 = "not yet observed" sentinel); latches ph1_push_crouch off / ph1_push_vert_vel_aligned+accel_aligned on once it drops below kCrouchLatchHeight_
  int pushAccelStreak_               = 0;     // consecutive steps this Push visit with positive world-frame vertical accel (gv_[2] finite diff); resets to 0 the instant accel goes non-positive -- oscillating-push guard, 08-20
  int pushAccelStreakCount_          = 0;     // number of qualifying (> kMinAccelStreakSteps_ consecutive steps) positive-accel streaks seen this Push visit; a 2nd one zeroes ph1_push_vert_accel_aligned for the rest of Push -- see updateJumpReward()
  double flightPersistDuration_      = 0.0;
  double maxBodyHeightAchieved_      = 0.0;
  double prevWorldVz_                = 0.0;  // gv_[2] (world frame) as of the last updateJumpReward() call — for ph1_push_vert_accel_aligned
  Eigen::VectorXd prevJointVel_;              // gv_.tail(nJoints_) as of the last updateReward() call — for basic_joint_accel; sized/zeroed in create(), reset in reset_env()
  double landingStableDuration_      = 0.0;  // all-feet stable contact duration in Phase 3
  // Horizontal (x,y) position as of entry into the current phase — set in enterPhase()/
  // forceJumpPhase() (every phase, not just Land) and reset_env()'s RSI bookkeeping (episode start).
  // Feeds basic_drift, the phase-generic successor to the old Land-only ph3_land_position.
  Eigen::Vector2d phaseStartPos_     = Eigen::Vector2d::Zero();
  int    startPhase_                 = 1;    // phase this episode began in (0=stand,1=push,2=flight,3=land); sampled by RSI in reset_env()
  int    forcedStartPhase_           = -1;   // [DEBUG] see setForcedStartPhase(); -1 = no override, use normal RSI sampling
  bool   episodeSucceeded_           = false; // set once this episode's phase-dependent success milestone is reached
  bool   disableSuccessTerminal_     = false; // [TEST] tester.py: see setDisableSuccessTerminal()
  bool   disableAutoJumpCommand_     = false; // [TEST] tester.py: see setDisableAutoJumpCommand()
  int    jumpDoneReason_             = 0;    // 0=ongoing, 1=success, 2=fall, 3=timeout, 4=flip, 5=crouch-too-low, 6=push-timeout, 7=flight-too-short, 8=not-stable-in-toggle (penalty terminal, see updateJumpToggle())
  int    lastJumpDoneReason_         = 0;    // saved at reset_env() before clear; survives auto-reset
  std::string terminalBodyName_      = "";   // body that triggered contact-loop terminal this episode
  std::string lastTerminalBodyName_  = "";   // saved at reset_env(); survives auto-reset
  int    lastJumpPhase_              = 0;    // phase of the step that just ended; saved at reset_env(), survives auto-reset
  double lastMaxTorque_              = 0.0;  // ditto, for getJointStats()
  double lastMaxSpeed_               = 0.0;
  std::vector<double> lastPerJointStats_;    // ditto, for getPerJointStats()
  std::vector<double> lastPerJointStatsSigned_; // ditto, for getPerJointStatsSigned() — debug.py torque-speed plots (07-30)
  std::string lastContactDebugInfo_  = "";   // ditto, for getContactDebugInfo()
  std::vector<double> lastBodyState_;        // ditto, for getBodyState()
  std::vector<Eigen::VectorXd> substepTorque_;     // per-substep (torque, speed) history, cleared each
  std::vector<Eigen::VectorXd> substepSpeed_;      // control step in beforeStep() — see simulate()
  std::vector<Eigen::VectorXd> lastSubstepTorque_; // ditto, for getLastSubstepPerJointStatsSigned() —
  std::vector<Eigen::VectorXd> lastSubstepSpeed_;  // same reset-boundary hazard as lastPerJointStats_ above
  double lastVzRequired_ = 0.0;              // [DEBUG] see getVzRequired() — only ever set while jumpPhase_==1 (Push); stale (previous Push visit's value) outside Push, same as any per-phase reward term would be
  std::vector<double> lastJointAngles_;      // [DEBUG] see getJointAngles()/getLastJointAngles()
  static constexpr double kSuccessTerminalReward = 70.0;
  static constexpr double kCrouchHeightFloor_    = 0.2;  // m — see isTerminalState()
  static constexpr double kPushPhaseTimeout_     = 0.85; // s — see isTerminalState()
  static constexpr double kPushPhaseMinDuration_ = 0.08; // s (8 steps @ control_dt_=0.01) — see updateJumpPhase(); floor on Push before Push->Flight can fire
  static constexpr double kCrouchLatchHeight_    = 0.40; // m — see updateJumpReward(); pushMinHeight_ crossing this latches ph1_push_crouch off / ph1_push_vert_vel_aligned+accel_aligned on
  static constexpr double kRefLiftoffHeight_     = 0.57; // m — fixed reference body height at which the required-takeoff-velocity (07-27) is evaluated; see updateJumpReward()
  static constexpr double kMinFlightDuration_    = 0.28; // s (28 steps @ control_dt_=0.01) — see enterPhase()/isTerminalState(); floor on Flight before Flight->Land is allowed to succeed
  static constexpr double kPushStandFrac_        = 0.5;  // see reset_env(); of Push-start episodes, the fraction beginning from gc_init_ (standing, "push-from-stand") rather than gc_push_ (full crouch) — kept at 07-29 alongside genuine Stand-start RSI, purely for extra crouch-from-standing practice volume. With phase_ratio's 0.55 push slice, this is 27.5%/27.5% of ALL episodes push-from-stand/push-from-crouch (07-29 cont.: 0.6->0.5, alongside phase_ratio's push slice 0.5->0.55, for a straight even split)
  bool   flightTooShortFail_         = false; // set by enterPhase() when Flight->Land fires before kMinFlightDuration_; consumed and cleared by isTerminalState()

  // ── Jump mode helpers ──────────────────────────────

  void getRollPitch(double &roll, double &pitch) const {
    roll  = std::atan2( rot_.e()(2,1),  rot_.e()(2,2));
    pitch = std::atan2(-rot_.e()(2,0),
                       std::sqrt(rot_.e()(2,1)*rot_.e()(2,1)
                               + rot_.e()(2,2)*rot_.e()(2,2)));
  }

  // Left-right mirror symmetry of joint angles — front-hind pairs (LF vs LH, RF vs RH) are NOT
  // compared, only left-right (LF vs RF, LH vs RH). HFE/KFE use a plain pairwise difference (both
  // legs on either side flex/extend in the same rotational sense); HAA uses a pairwise SUM instead,
  // since this project's HAA sign convention is mirrored across left/right (LF/LH=+flare,
  // RF/RH=-flare in gc_push_/gc_flight_/gc_land_/gc_takeoff_/actionMean_), so a properly mirrored
  // stance has LF_HAA ≈ -RF_HAA, not LF_HAA ≈ RF_HAA. Returns the mean of the 6 squared pairwise
  // values (used by basic_joint_symmetry, 07-27).
  double getLeftRightAsymmetry() const {
    // gc_.tail(12): [LF_HAA, LF_HFE, LF_KFE, RF_HAA, RF_HFE, RF_KFE,
    //               LH_HAA, LH_HFE, LH_KFE, RH_HAA, RH_HFE, RH_KFE]
    auto j = gc_.tail(12);
    double asym = std::pow(j(0) + j(3), 2)    // LF_HAA + RF_HAA ~ 0
                + std::pow(j(6) + j(9), 2)    // LH_HAA + RH_HAA ~ 0
                + std::pow(j(1) - j(4), 2)    // LF_HFE ~ RF_HFE
                + std::pow(j(2) - j(5), 2)    // LF_KFE ~ RF_KFE
                + std::pow(j(7) - j(10), 2)   // LH_HFE ~ RH_HFE
                + std::pow(j(8) - j(11), 2);  // LH_KFE ~ RH_KFE
    return asym / 6.0;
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

    if (nextPhase == 1) {
      pushMinHeight_ = 10.0;
      pushAccelStreak_ = 0;
      pushAccelStreakCount_ = 0;
    }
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
      // noJumpEpisode_ is sampled once at reset_env() for startPhase_ 0 or 3; this transition
      // (Land->Stand) is reachable mid-episode by any start phase whose jump has actually completed.
      jumpCommandDelay_      = noJumpEpisode_ ? (max_time_ + 1.0) : sampleJumpCommandDelay();

    // Episode success (07-29 jump-toggle redesign): no longer set here. This 3->0 transition is now
    // called exclusively from updateJumpToggle() — the jump toggle expiring is what triggers Land->Stand
    // at all (unconditionally, regardless of feet contact), and that same call site already judges
    // success/terminal/continue using landingStableDuration_ and startPhase_==3 before invoking this
    // function. This phase transition itself has no direct success side effect anymore.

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
    // (07-29: jumpToggle_ is 1 throughout Push/Flight/Land and 0 throughout Stand, always — see
    // updateJumpToggle(), which now owns the Land->Stand transition. jumpPhase_==0 always implies
    // jumpToggle_==false, so no freeze/guard is needed here for that any more.)

    if (jumpPhase_ == 0) {
      // 0 → 1 (Stand → Push): jump command fires after a bounded random delay, sampled on entry to
      // Stand — unless tester.py has disabled this, in which case Stand only ends via forceJumpPhase().
      if (!disableAutoJumpCommand_ && phaseTimer_ >= jumpCommandDelay_) {
        // A genuine new jump command always makes the *upcoming* cycle eligible for success (07-29,
        // corrected same session): this is what lets a Land-start episode's second, self-initiated
        // cycle count even though its first, inherited one didn't (toggleCycleEarnsSuccess_ starts
        // false only for that first cycle — see reset_env()'s Land branch). Success itself is NOT
        // granted here — a Land-start episode must still actually complete this cycle (push, flight,
        // land, and a stable Land->Stand) for it to count; see updateJumpToggle().
        enterPhase(1);
        jumpToggle_              = true;
        jumpToggleTimer_         = 0.0;
        toggleCycleEarnsSuccess_ = true;
      }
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
      // Land -> Stand is no longer triggered by stability (07-29 fix) — it's driven entirely by the
      // jump toggle expiring (see updateJumpToggle()), which fires the transition unconditionally and
      // separately judges success/terminal/continue using whatever landingStableDuration_ happens to be
      // at that exact instant. This accumulation keeps tracking the current stable-contact streak for
      // that judgment; it no longer causes the transition by itself.
      landingStableDuration_ = allFeetInContact() ? landingStableDuration_ + control_dt_ : 0.0;
    }
  }

  // Jump toggle (07-29, fixed same session): the deployable "am I mid-jump" bit given to the actor (see
  // raibotController::CMD_DIM's comment). Invariant: jumpToggle_ is 1 throughout Push/Flight/Land and 0
  // throughout Stand, always — enforced by setting both the phase and the toggle together, atomically,
  // at every transition (Stand->Push in updateJumpPhase(); Land->Stand here).
  //
  // Ticks up while true; blocked from expiring while jumpPhase_ is Push or Flight (those transitions are
  // governed by their own physical conditions, not the toggle — the timer just keeps running past
  // kJumpToggleDuration_ harmlessly until Land is reached). Once in Land and the duration is up, the
  // toggle unconditionally forces the Land->Stand transition — *regardless of foot contact* — and
  // classifies the outcome using landingStableDuration_ (captured *before* enterPhase(0) resets it) and
  // toggleCycleEarnsSuccess_ (whether *this specific cycle* is eligible for success at all — false only
  // for a Land-start episode's first, RSI-inherited cycle; true for every other cycle, including a
  // Land-start episode's subsequent, self-initiated one — see reset_env()'s Land branch and
  // updateJumpPhase()'s phase==0 branch, which is what flips it true):
  //   - stable, toggleCycleEarnsSuccess_: genuine success — award it (isTerminalState() applies the
  //     terminal next call). For a Land-start episode this requires it to have actually completed its
  //     second cycle (push, flight, land, stable) — not merely fired the second command.
  //   - stable, !toggleCycleEarnsSuccess_: Land-start episode's first, inherited cycle happened to land
  //     stably — doesn't earn success on its own; just continue into Stand and wait for a real jump
  //     command (see updateJumpPhase()'s phase==0 branch).
  //   - not stable (either case): "not stable in toggle" — a real terminal (standard terminalRewardCoeff_
  //     penalty, reason 8). This is what closes off runaway Land-phase reward farming: a policy that
  //     never stabilizes still gets cut off and penalized once its fixed window runs out, via the
  //     toggle's clock rather than a separate phaseTimer_ threshold.
  void updateJumpToggle() {
    if (!jumpToggle_) return;
    jumpToggleTimer_ += control_dt_;
    if (jumpToggleTimer_ < kJumpToggleDuration_) return;
    if (jumpPhase_ == 1 || jumpPhase_ == 2) return;  // blocked: a real Push/Flight must finish first

    // jumpPhase_ must be 3 (Land) here — Stand is unreachable with jumpToggle_ still true, by the
    // invariant above.
    bool stable = landingStableDuration_ >= 0.5;
    enterPhase(0);       // unconditional — resets landingStableDuration_, so `stable` above must be read first
    jumpToggle_ = false;

    if (!stable) {
      notStableInToggle_ = true;
    } else if (toggleCycleEarnsSuccess_) {
      episodeSucceeded_ = true;
    }
    // else (stable && !toggleCycleEarnsSuccess_): continue — just leave Stand's normal Stand->Push
    // machinery to fire the next command later (see updateJumpPhase()'s phase==0 branch).
  }

  void updateJumpReward() {

    // ── Phase 0: Stand ────────────────────────────────────────────────────────
    // (ph0_stand_foot_contact retired 08-04 — folded into basic_foot_contact in updateReward(),
    // now shared across Stand/Push/Land instead of duplicated per-phase.)

    // ── Phase 1: Push-off ─────────────────────────────────────────────────────
    if (jumpPhase_ == 1) {
      // Shared crouch-threshold latch: pushMinHeight_ (reset to the 10.0 sentinel on every entry to
      // Push) tracks the running minimum height so far this visit. Checking it before updating below
      // reflects "ever reached below kCrouchLatchHeight_ before this step" — the step that first
      // crosses the threshold still counts as "not yet crossed" for gating purposes below.
      bool everBelowCrouchThresh = pushMinHeight_ < kCrouchLatchHeight_;

      // Required takeoff velocity (07-27): the vz needed, evaluated at the fixed reference height
      // kRefLiftoffHeight_ (not the live body height — so the target doesn't move step-to-step
      // during the push itself), to ballistically reach kMaxHeight_: v = sqrt(2g*(h_cmd - h_ref)).
      // E.g. kMaxHeight_=0.8, kRefLiftoffHeight_=0.57 -> sqrt(2*9.81*0.23) ≈ 2.12 m/s. Replaces the
      // old fixed 2.0 m/s clip on vert_vel_aligned below, and gates vert_accel_aligned below that.
      // kVzRequiredMargin_ (07-29): the ideal ballistic v matched to real trajectories worse near
      // takeoff than in flight — legs must lock into a fixed pose right after liftoff, so the CoM
      // jerks slightly instead of decelerating on the perfect -g line real ballistic flight would
      // predict. Confirmed via tensorboard: a run with 4.47 m/s measured at h=0.56 (vzRequired's
      // ideal for that h_cmd was 4.27 m/s) only reached 1.461m peak against a 1.5m command — the
      // 0.2 m/s margin compensates for that gap (4.47 m/s -> 1.588m ideal, just past the quality
      // window) so vert_vel/accel_aligned don't clip out before the push has truly delivered enough.
      constexpr double kG = 9.81;
      constexpr double kVzRequiredMargin_ = 0.4; // m/s
      double vzRequired = std::sqrt(std::max(0.0, 2.0 * kG * (kMaxHeight_ - kRefLiftoffHeight_)))
                         + kVzRequiredMargin_;
      // [DEBUG] Cached purely for getVzRequired() (07-30) — debug.py couldn't otherwise see the
      // exact threshold this step's vert_vel/accel_aligned gating actually used, only reconstruct it
      // by hand from kMaxHeight_/the constants above, which is exactly how the last two rounds of
      // "why is accel zero" investigation went in circles. Read-only side channel — doesn't affect
      // vzRequired itself or anything it gates below.
      lastVzRequired_ = vzRequired;

      // Linear in vz (07-18; was squared, 07-08-21-54-33 form) — the squared form rewarded velocity
      // near the clip disproportionately more than lower velocities, which was suspected of
      // motivating excessive torque usage to chase the top of that curve; linear removes that
      // superlinear incentive while still rewarding more push. No crouch-height scaling. Gated to
      // only activate once the body has ever gone below kCrouchLatchHeight_ this Push visit — rewards
      // the push-off itself, not any vertical velocity picked up before a genuine crouch is reached.
      // Clip at vzRequired (07-27, was a fixed 2.0 m/s) — a low h_cmd no longer rewards chasing more
      // speed than that jump actually needs; a high h_cmd raises the ceiling to match.
      double base_z_world = rot_.e()(2, 2);
      double vz_clipped = std::min(std::max(0.0, gv_[2]), vzRequired);
      double vertVelReward = everBelowCrouchThresh
                            ? vz_clipped * std::exp(-17.2 * (1.0 - base_z_world)) : 0.0;
      rewards_->record("ph1_push_vert_vel_aligned", vertVelReward);

      // Vertical acceleration, world frame (finite difference of gv_[2] against prevWorldVz_, the
      // previous control step's value — see prevWorldVz_ update below). Rewards only positive
      // (upward) acceleration; negative acceleration still gets zero, not a penalty (the penalty
      // side is already basic_joint_torque's job). No longer clipped at a fixed ceiling (07-27, was
      // 15 m/s^2) — instead gated off once gv_[2] reaches vzRequired: once the robot has already
      // attained the velocity this jump needs, further acceleration reward would just motivate
      // overshooting past the commanded height rather than a better push. Same orientation gate and
      // same everBelowCrouchThresh latch as ph1_push_vert_vel_aligned — this is meant to give the deep-
      // crouch moment (vz~0, torque near its peak) a positive counterweight to basic_joint_torque /
      // basic_MOR, which previously had nothing to compete against right at the
      // bottom of the crouch (vert_vel_aligned is ~0 there by construction, since vz=0 is the
      // turning point) — see claude/summary.md 07-12/13 CROUCH_TOO_LOW regression.
      // Divides by realizedControlDt_ (true elapsed sim time this step), not the fixed nominal
      // control_dt_ — with simulation_dt_rand on, the two can differ by up to ~20%, which would
      // otherwise bias this finite difference every time the randomized dt strayed from nominal.
      double accel_z = (gv_[2] - prevWorldVz_) / realizedControlDt_;
      double accel_uncapped = std::max(0.0, accel_z);
      bool belowRequiredVz = gv_[2] < vzRequired;

      // Oscillating-push guard (08-20, mentor feedback from a tensorboard body-height trace showing
      // a brief mid-crouch bounce -- a partial rise then re-descent before the real push-off): without
      // this, accelReward pays out for BOTH the fake bump's upward acceleration and the genuine
      // push's, rewarding the oscillation itself rather than just the eventual push. Track consecutive
      // steps with accel_z > 0; a streak only "counts" (increments pushAccelStreakCount_) once it has
      // been sustained for more than kMinAccelStreakSteps_ steps, so single-step noise never counts as
      // its own region. Once a 2nd such qualifying streak is seen this Push visit, accelReward is
      // zeroed for the rest of Push -- removing the incentive for the bump (and everything after it),
      // rather than merely capping it, so a single clean push is strictly better than bump-then-push.
      constexpr int kMinAccelStreakSteps_ = 5;
      if (accel_z > 0.0) {
        pushAccelStreak_++;
        if (pushAccelStreak_ == kMinAccelStreakSteps_ + 1) pushAccelStreakCount_++;
      } else {
        pushAccelStreak_ = 0;
      }
      bool oscillationDetected = pushAccelStreakCount_ >= 2;

      double accelReward = (everBelowCrouchThresh && belowRequiredVz && !oscillationDetected)
                          ? accel_uncapped * std::exp(-17.2 * (1.0 - base_z_world)) : 0.0;
      rewards_->record("ph1_push_vert_accel_aligned", accelReward);

      // Descent-to-crouch shaping (08-01, changed from an uncapped height-decrement-per-step form):
      // rewards descent velocity directly (raw = -gv_[2], positive since gv_[2]<0 here), clipped at
      // 0.7 m/s — so only the 0 to -0.7 m/s range pays out, and dropping faster than that earns
      // nothing more. The old form was proportional to descent speed too (a per-step height delta at
      // fixed control_dt is just speed*dt) but uncapped, which made faster drops strictly more
      // rewarding with no ceiling — the crouch-termination local-optimum analysis (see
      // claude/summary.md) identified this as a structural incentive to over-crouch. Same latch as
      // before: only active until the body has ever gone below kCrouchLatchHeight_ this Push visit —
      // a latch, not a per-step threshold check, so it doesn't reactivate if the body rises back above
      // kCrouchLatchHeight_ before Push ends.
      // Foot-contact fraction multiplier (nFeetContact/4 — 1.0 with all 4 feet down, 0.25 with only
      // 1): tried 08-01 cont., reverted 08-04 cont. (inconclusive on that pass — the run it was
      // tested on looked good but wasn't confirmed to be caused by the multiplier), restored 08-04
      // (cont. 2) alongside basic_foot_contact's introduction — so descent only pays out while
      // genuinely crouching on the ground, not while airborne/skipping through the same velocity
      // window; coefficient raised 1.0>>1.0 -> 1.5>>1.5 in cfg.yaml to compensate for the
      // multiplier's lower typical raw value.
      int nFeetContact = std::count(contactStateCur_.begin(), contactStateCur_.end(), true);
      double contactFrac = nFeetContact / 4.0;
      double crouchReward = (!everBelowCrouchThresh && gv_[2] < 0.0)
                          ? std::min(0.7, -gv_[2]) * contactFrac : 0.0;
      rewards_->record("ph1_push_crouch", crouchReward);
      pushMinHeight_ = std::min(pushMinHeight_, gc_[2]);

      // Torque-imbalance shaping (mentor feedback, 07-12). ph1_push_torque_imbalance_leg (per-leg
      // variant) removed entirely 08-12 — was already superseded by basic_joint_symmetry's
      // joint-angle-based left-right check and had been dead/commented-out since 07-27. _type
      // revived 07-28: 07-27-06-22-17 showed HAA outward push motion disappearing once this term
      // went to zero, so it's doing real work basic_joint_symmetry doesn't cover — the two aren't
      // redundant despite both landing in the "torque balance" bucket.
      { // _type: penalize uneven mean |torque| usage across HAA/HFE/KFE (variance of the three
        // joint-type means, each averaged over 4 legs). Same convex power law as _leg above.
        // gf_, not a fresh getGeneralizedForce() call — see simulate()'s comment (07-20): avoids
        // reading a stale-correction-vs-fresh-state reconstruction that can overshoot the true
        // applied torque.
        auto tau = gf_.tail(nJoints_).cwiseAbs();
        double haaMean = (tau[0] + tau[3] + tau[6] + tau[9]) / 4.0;
        double hfeMean = (tau[1] + tau[4] + tau[7] + tau[10]) / 4.0;
        double kfeMean = (tau[2] + tau[5] + tau[8] + tau[11]) / 4.0;
        double typeMean = (haaMean + hfeMean + kfeMean) / 3.0;
        double varType = ((haaMean - typeMean) * (haaMean - typeMean)
                         + (hfeMean - typeMean) * (hfeMean - typeMean)
                         + (kfeMean - typeMean) * (kfeMean - typeMean)) / 3.0;
        constexpr double imbalancePow = 2.32193;  // log(5)/log(2): raw(100)=1, raw(200)=5
        rewards_->record("ph1_push_torque_imbalance_type",
                          std::min(5.0, std::pow(varType / 100.0, imbalancePow)));
      }
    } else {
      rewards_->record("ph1_push_vert_vel_aligned", 0.f);
      rewards_->record("ph1_push_vert_accel_aligned", 0.f);
      rewards_->record("ph1_push_crouch", 0.f);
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
    prevWorldVz_    = gv_[2];

    // ── Phase 3: Land ─────────────────────────────────────────────────────────
    // (ph3_land_foot_contact retired 08-04 — folded into basic_foot_contact in updateReward(),
    // now shared across Stand/Push/Land instead of duplicated per-phase.)
  }
};

thread_local std::mt19937 raisim::trainManager::gen_;

} // namespace raisim

#endif    // RSG_RAIBOT__TRAIN_MANAGER_HPP_
