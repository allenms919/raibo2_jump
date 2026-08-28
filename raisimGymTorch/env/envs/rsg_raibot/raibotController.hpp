// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef _RSG_RAIBOT_RAIBOT_CONTROLLER_HPP
#define _RSG_RAIBOT_RAIBOT_CONTROLLER_HPP

#include <set>
#include <vector>
#include <algorithm>
#include "raisim/World.hpp"
#include "robot/robotParameter.hpp"
#include "robot/Raibo_MOR.hpp"

namespace raisim {

class raibotController {

 public:

  /// V2 obs layout: cmd(5, non-stacked) ++ proprio(42) stacked across history frames. Ground-truth jump
  /// PHASE is still not part of the actor observation (07-14/15, per mentor feedback 07-10) — the
  /// actor has no ground-truth phase signal on real hardware, so it shouldn't condition on one; the
  /// critic still sees the full 2-value sinusoidal phase embedding via trainManager.hpp's
  /// asymObservation_ (privileged, non-stacked, critic-only). The JUMP COMMAND SIGNAL (added 07-29,
  /// cmdCurrent_'s 5th slot) is different from ground-truth phase and deliberately IS given to the
  /// actor: it's a real hardware-deployable signal, computed from internal FSM state
  /// (trainManager.hpp's jumpToggle_/jumpToggleTimer_) that never itself reaches the actor — no contact
  /// sensing required, unlike the earlier "jump command active" bit tried and reverted 07-15, whose
  /// off-transition needed detecting touchdown. Continuous, not binary (changed same session, still
  /// 07-29): 1.0 the instant a jump command fires, decaying linearly to 0.0 over
  /// trainManager.hpp's kJumpToggleDuration_ (3s), 0.0 throughout Stand — a flat 0/1 bit proved
  /// confusing once combined with multi-phase RSI (the same failure showed up even from genuine
  /// Stand-init episodes, not just Land-init, ruling out an RSI-pose-specific cause). See
  /// trainManager.hpp's getJumpToggle() for the exact formula and its known limitations.
  static constexpr int CMD_DIM     = 5;   // max_height, vx, vy, yaw (body frame), jump_command_signal — current frame only
  static constexpr int PROPRIO_DIM = 42;  // orientation(3)+angvel(3)+joints(12)+jointvel(12)+prevaction(12)
  static constexpr int STATE_DIM   = PROPRIO_DIM;  // 42; this is what gets stacked across history

  bool create(raisim::World *world) {
    raibot_ = reinterpret_cast<raisim::ArticulatedSystem*>(world->getObject("robot"));

    /// get robot data
    gcDim_ = raibot_->getGeneralizedCoordinateDim();
    gvDim_ = raibot_->getDOF();
    nJoints_ = gvDim_ - 6;

    /// initialize containers
    gc_.setZero(gcDim_);
    gv_.setZero(gvDim_);
    gc_init_.setZero(gcDim_);
    gv_init_.setZero(gvDim_);
    pTarget_.setZero(gcDim_);
    vTarget_.setZero(gvDim_);
    pTarget12_.setZero(nJoints_);
    rawDemandTorque_.setZero(nJoints_);
    rawDemandSpeed_.setZero(nJoints_);

    /// this is nominal configuration of raibot
    gc_init_ << 0, 0, 0.54, 1, 0.0, 0.0, 0.0,
                0.0, 0.559836, -1.119672, -0.0, 0.559836, -1.119672, 0.0, 0.559836, -1.119672, -0.0, 0.559836, -1.119672;
    raibot_->setState(gc_init_, gv_init_);
    pTarget12_ = gc_init_.tail(nJoints_);  // matches pTarget_ below; see reset()'s own seeding for why

    /// set pd gains
    jointPGain_.setZero(gvDim_);
    jointDGain_.setZero(gvDim_);
    jointPGain_.tail(nJoints_).setConstant(100.0);
    jointDGain_.tail(nJoints_).setConstant(0.5);
    raibot_->setPdGains(jointPGain_, jointDGain_);
    pTarget_.tail(12) = gc_init_.tail(12);
    raibot_->setPdTarget(pTarget_, vTarget_);
    raibot_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));
    // MOR torque-command architecture (2026-08-10): setPdGains() above unconditionally forces
    // ControlMode::PD_PLUS_FEEDFORWARD_TORQUE as a side effect (confirmed against this project's
    // installed raisim, ArticulatedSystem.hpp:1159/1178) — state the real intended mode after.
    // jointPGain_/jointDGain_ themselves are NOT zeroed: under FORCE_AND_TORQUE, RaiSim's own
    // internal implicit-PD mechanism is bypassed entirely regardless of what's stored via
    // setPdGains(), but these same Kp/Kd values are still used explicitly, every substep, by
    // trainManager::simulate()'s own manually-computed PD-style torque (reading this controller's
    // pTarget_/vTarget_, synced into trainManager via atAction()) — see that function's comment.
    raibot_->setControlMode(raisim::ControlMode::FORCE_AND_TORQUE);

    /// vector dimensions
    obDim_ = CMD_DIM + STATE_DIM;  // 47; flat single-frame obs (used only when historyInput_=false)
    estDim_ = 8;
    actionDim_ = nJoints_;

    actionMean_.setZero(actionDim_);
    actionStd_.setZero(actionDim_);
    cmdCurrent_.setZero(CMD_DIM);
    stateRaw_.setZero(STATE_DIM);
    obFlat_.setZero(obDim_);
    command_.setZero();

    /// action scaling
    actionMean_ = gc_init_.tail(nJoints_);
    // Bias HAA 7° outward (mentor feedback, 07-10): action sampling centers here instead of pure
    // standing pose, to speed up discovery of the desired push motion. Single fixed adjustment,
    // not phase-dependent. Same flare convention as gc_push_/gc_flight_/gc_land_/gc_takeoff_
    // (LF/LH +7°, RF/RH -7°); joint order is [LF,RF,LH,RH] x [HAA,HFE,KFE].
    constexpr double kHaaFlare = 0.122173;  // 7 deg in rad
    actionMean_(0) += kHaaFlare;
    actionMean_(3) -= kHaaFlare;
    actionMean_(6) += kHaaFlare;
    actionMean_(9) -= kHaaFlare;
    actionStd_.setConstant(0.5);

    /// foot frame indices
    footFrameIndices_.push_back(raibot_->getFrameIdxByName("LF_S2F"));
    footFrameIndices_.push_back(raibot_->getFrameIdxByName("RF_S2F"));
    footFrameIndices_.push_back(raibot_->getFrameIdxByName("LH_S2F"));
    footFrameIndices_.push_back(raibot_->getFrameIdxByName("RH_S2F"));

    /// history config: state(proprio) snapshots stacked at these lags (control steps back).
    /// Contiguous 0-5 (0-0.05s @ control_dt=0.01s), replacing the old sparse {0,1,2,4,8,16,30}
    /// (0-0.3s) — 07-15: jump phase is now fully out of the actor obs (critic-only), so the long
    /// sparse tail's main justification (implicitly inferring phase-relative timing) is gone; a
    /// short contiguous window covers observed fast-exploit timescales (self-collision/thigh-
    /// contact patterns previously seen developing over 3-4 steps) while giving the network several
    /// adjacent finite-difference points to denoise velocity/acceleration estimates against
    /// observation_rand noise, rather than a single noisy 2-3 point difference.
    historySelected_ = {0, 1, 2, 3, 4, 5};
    history_.resize(historySelected_.back() + 1);
    for (auto &h : history_) h.setZero(STATE_DIM);
    historyFloat_.setZero(CMD_DIM + historySelected_.size() * STATE_DIM);

    updateObservation(world);

    return true;
  }

  bool init(raisim::World *world) {
    raibot_ = reinterpret_cast<raisim::ArticulatedSystem*>(world->getObject("robot"));
    return true;
  }

  bool reset(raisim::World *world) {
    command_ << 0., 0., 0.;
    // pTarget12_ (now the "previous action" source, see updateObservation()) needs an explicit
    // reset here (2026-08-06): unlike the old getPdTarget()-based readback, it's a plain member
    // that would otherwise carry over the previous episode's last raw action into this episode's
    // first observation. trainManager.hpp's reset_env() sets the actual PD target to match the
    // RSI-sampled starting pose (gc_.tail(nJoints_) plus tiny noise — "randomize positional target
    // (first observation)"), so re-reading the fresh post-reset state here and using it directly
    // reproduces that same zero-motion-default starting point.
    raibot_->getState(gc_, gv_);
    pTarget12_ = gc_.tail(nJoints_);
    updateObservation(world);
    for (int i = 0; i < history_.size(); ++i) {
      history_[i] = stateRaw_.cast<float>();
    }
    historyFloat_.head(CMD_DIM) = cmdCurrent_.cast<float>();
    for (int i = 0; i < historySelected_.size(); ++i)
      historyFloat_.segment(CMD_DIM + i * STATE_DIM, STATE_DIM) = history_[historySelected_[i]];
    return true;
  }

  bool advance(raisim::World *world, const Eigen::Ref<EigenVec>& action) {
    // MOR torque-command architecture (2026-08-10): FORCE_AND_TORQUE, not PD_PLUS_FEEDFORWARD_TORQUE
    // — restated every call as a defensive measure (matches the reference's own pattern), since
    // nothing else in this function should ever flip it back. See create()'s comment for why.
    raibot_->setControlMode(raisim::ControlMode::FORCE_AND_TORQUE);

    /// action scaling
    pTarget12_ = action.cast<double>();
    pTarget12_ = pTarget12_.cwiseProduct(actionStd_);
    pTarget12_ += actionMean_;
    pTarget_.tail(nJoints_) = pTarget12_;

    // Action-level MOR clip (2026-08-11) — replaces the 2026-08-06 old-curve version removed
    // 2026-08-10. Runs unconditionally (NOT gated by simulate_motor_specs — that flag only gates
    // the separate, per-joint-only substep clip in trainManager::simulate(); this is the only
    // place battery current is ever judged). Two stages, both operating on the EXPECTED torque a
    // joint would produce at its current decision-time position/velocity, not on anything actually
    // applied yet:
    //   1. Per-joint new-MOR clip (reachableTorqueBounds()) — same physics as the substep clip.
    //   2. Battery pack current/power-budget water-filling on the result of (1), across ALL 12
    //      joints with no pre-exclusion (2026-08-11 design decision: excluding joints (1) already
    //      pinned can force a small remaining subset to absorb the whole adjustment even when a
    //      pinned joint has real room left within its own range to help — see
    //      Raibo_MOR.hpp::waterFillPower()'s own comment).
    // pTarget_ is back-solved once, against whatever (1) or (1)+(2) decided.
    //
    // rawDemandTorque_/rawDemandSpeed_ capture the RAW, pre-any-clip PD-implied demand — purely for
    // basic_MOR's reward to read (trainManager.hpp's updateReward()), unaffected by either stage.
    raibot_->getState(gc_, gv_);
    Eigen::VectorXd clippedTorque(nJoints_);
    for (int i = 0; i < nJoints_; i++) {
      double pos = gc_[7 + i];
      double vel = gv_[6 + i];
      double kp = jointPGain_[6 + i];
      double kd = jointDGain_[6 + i];
      rawDemandTorque_[i] = kp * (pTarget12_[i] - pos) - kd * vel;
      rawDemandSpeed_[i] = vel;
      clippedTorque[i] = rawDemandTorque_[i];  // overwritten below if motor_ is wired
    }

    if (motor_) {
      const mor::ActuatorParameters &p = motor_->actuator(0);  // uniform across all 12 joints
      // Clamped to voltageMax (the pack's real fixed ceiling), not emf (this episode's own state
      // of charge) — during regen, terminal voltage can genuinely sit above emf, see
      // Raibo_MOR.hpp's PowerSource::voltageMax comment.
      const double supplyVoltage = std::clamp(motor_->power().terminalVoltage, 0.0, motor_->powerSource().voltageMax);

      // Stage 1: per-joint new-MOR clip.
      Eigen::VectorXd iLo(nJoints_), iHi(nJoints_), rotorVel(nJoints_);
      for (int i = 0; i < nJoints_; i++) {
        double vel = gv_[6 + i];
        rotorVel[i] = vel * p.reductionRatio;
        mor::CurrentBounds cb;
        mor::TorqueBounds rotorBounds = mor::reachableTorqueBounds(p, rotorVel[i], supplyVoltage, &cb);
        iLo[i] = cb.lower;
        iHi[i] = cb.upper;
        double jointLower = rotorBounds.lower * p.reductionRatio;
        double jointUpper = rotorBounds.upper * p.reductionRatio;
        clippedTorque[i] = std::clamp(rawDemandTorque_[i], jointLower, jointUpper);
      }

      // Demand implied by the stage-1-clipped torque (Watts) — still computed (even with stage 2
      // disabled below) since batteryCurrentDemand_ needs it: basic_battery_limit
      // (trainManager.hpp's updateReward()) is the soft reward-shaping substitute for the disabled
      // hard enforcement, and reads exactly this decision-time-only value.
      const mor::PowerSource &src = motor_->powerSource();
      const double emf = src.emf;
      const double resistance = src.resistance.total();
      auto demandAt = [&](double I) { return emf * I - resistance * I * I; };
      double demandMin = demandAt(src.currentMin);
      double demandMax = demandAt(src.currentMax);
      if (demandMin > demandMax) std::swap(demandMin, demandMax);  // defensive; not expected to trigger

      double demand = 0.0;
      std::vector<double> desired(nJoints_);
      std::vector<mor::PowerRange> range(nJoints_);
      for (int i = 0; i < nJoints_; i++) {
        double vel = gv_[6 + i];
        double rotorTorque = clippedTorque[i] / p.reductionRatio;
        double current = mor::torqueToCurrent(p, rotorTorque);
        desired[i] = clippedTorque[i] * vel + mor::copperLoss(p, current);
        demand += desired[i];
        range[i] = mor::motorPowerRange(p, iLo[i], iHi[i], rotorVel[i]);
      }

      // Stage 2: battery water-filling — DISABLED (2026-08-19, user-directed). Previously corrected
      // stage 1's result whenever `demand` violated the pack's current budget (see Raibo_MOR.hpp's
      // waterFillPower()); the pack current is now only judged softly, via basic_battery_limit
      // reading batteryCurrentDemand_ below — no hard action-level battery-current enforcement
      // remains. Stage 1 above and the substep-level per-joint clip (trainManager::simulate(),
      // motor_->applyTorqueLimits()/evaluateOnly()) are both unchanged. Uncomment to re-enable:
      // if (demand < demandMin || demand > demandMax) {
      //   const double target = std::clamp(demand, demandMin, demandMax);
      //   std::vector<double> allocated = mor::waterFillPower(desired, range, target);
      //   for (int i = 0; i < nJoints_; i++) {
      //     double newCurrent = mor::solveCurrentForPower(p, iLo[i], iHi[i], rotorVel[i], allocated[i]);
      //     clippedTorque[i] = mor::currentToTorque(p, newCurrent) * p.reductionRatio;
      //   }
      // }

      // batteryCurrentDemand_ (2026-08-19): equivalent pack current implied by `demand`, via the same
      // quadratic inversion Raibo_MOR.hpp's MotorModel::updatePower() uses (R*I^2 - emf*I + demand = 0,
      // solved for I) — decision-time-only, pre-any-correction (and, with stage 2 disabled above,
      // literally what would be applied). Consumed by trainManager.hpp's basic_battery_limit.
      if (resistance > 1.0e-12) {
        const double discriminant = emf * emf - 4.0 * resistance * demand;
        batteryCurrentDemand_ = (discriminant >= 0.0)
            ? (emf - std::sqrt(discriminant)) / (2.0 * resistance)
            : emf / (2.0 * resistance);
      } else {
        batteryCurrentDemand_ = demand / emf;
      }
    }

    for (int i = 0; i < nJoints_; i++) {
      double pos = gc_[7 + i];
      double vel = gv_[6 + i];
      double kp = jointPGain_[6 + i];
      double kd = jointDGain_[6 + i];
      pTarget_[7 + i] = pos + (clippedTorque[i] + kd * vel) / kp;
    }

    raibot_->setPdTarget(pTarget_, vTarget_);
    return true;
  }

  void updateObservation(raisim::World *world)
  {
    raibot_->getState(gc_, gv_);
    raisim::Vec<4> quat;
    quat[0] = gc_[3]; quat[1] = gc_[4]; quat[2] = gc_[5]; quat[3] = gc_[6];
    raisim::quatToRotMat(quat, rot_);
    bodyAngularVel_ = rot_.e().transpose() * gv_.segment(3, 3);

    /// rotate vx/vy command from world frame into body frame; yaw rate is a scalar (unchanged)
    Eigen::Vector3d cmd_body;
    cmd_body[0] = rot_.e()(0,0) * command_[0] + rot_.e()(1,0) * command_[1];
    cmd_body[1] = rot_.e()(0,1) * command_[0] + rot_.e()(1,1) * command_[1];
    cmd_body[2] = command_[2];
    cmdCurrent_ << max_height_,                /// max height command [m]            [0]
        cmd_body,                              /// velocity commands body frame       [1:4]
        jumpToggle_;                           /// jump command signal (continuous, [0,1])  [4]

    // "previous action" is pTarget12_ (2026-08-06, changed from reading back robotHub_'s actual,
    // MOR-clipped PD target via getPdTarget()) — deliberately the RAW, un-clipped scaled action, so
    // the actor can tell when its own output got overridden rather than always seeing an
    // already-compliant result. See advance()'s comment for the full reasoning.
    stateRaw_ << rot_.e().row(2).transpose(),  /// body orientation: z-axis           [0:3]
        bodyAngularVel_,                       /// body angular velocity              [3:6]
        gc_.tail(12),                          /// joint angles                       [6:18]
        gv_.tail(12),                          /// joint velocity                     [18:30]
        pTarget12_;                            /// previous action (raw, pre-clip)    [30:42]
  }

  // state: 42-dim [proprio] snapshot for this step (already noised by caller).
  void updateHistory(const Eigen::VectorXf &state) {
    std::rotate(history_.begin(), history_.begin()+1, history_.end());
    history_[history_.size() - 1] = state;

    historyFloat_.head(CMD_DIM) = cmdCurrent_.cast<float>();  // cmd is never stacked — current frame only
    for (int i = 0; i < historySelected_.size(); ++i)
      historyFloat_.segment(CMD_DIM + i * STATE_DIM, STATE_DIM) = history_[historySelected_[i]];
  }

  void setCommand(const Eigen::Ref<EigenVec>& command) {
    command_ = command.cast<double>();

    // project to centrifugal accel. vxy * wz = 0.3 * g
    if (std::abs(command_(2)) - 2.943 / (command_.head(2).norm() + 1e-8) > 0) {
      command_(2) = std::copysign(2.943 / (command_.head(2).norm() + 1e-8), command_(2));
    }
  }

  Eigen::Vector3d getCommand() { return command_; }

  // 42-dim [proprio] snapshot for this step — feeds updateHistory() (via trainManager's noise pass).
  const Eigen::VectorXd& getState() { return stateRaw_; }

  // Flat 47-dim (cmd + state) fallback, used only when historyInput_=false.
  const Eigen::VectorXd& getObservation() {
    obFlat_.head(CMD_DIM) = cmdCurrent_;
    obFlat_.tail(STATE_DIM) = stateRaw_;
    return obFlat_;
  }

  const Eigen::VectorXf& getHistory() { return historyFloat_; }

  int getObDim() const { return obDim_; }

  void setMaxHeight(double h) { max_height_ = h; }

  // Jump command signal (07-29, continuous — see CMD_DIM's comment): piped from
  // trainManager::getJumpToggle() every step, same pattern as setMaxHeight()/max_height_ above.
  void setJumpToggle(double t) { jumpToggle_ = t; }

  int getEstDim() const { return estDim_; }

  int getActionDim() const { return actionDim_; }

  int getHistoryDim() const { return historyFloat_.size(); }

  Eigen::VectorXd getJointPGain() const { return jointPGain_; }

  Eigen::VectorXd getJointDGain() const { return jointDGain_; }

  Eigen::VectorXd getJointPTarget() const { return pTarget12_; }

  // Raw (pre-clip) PD torque demand implied by the actor's raw output, and the joint speed it was
  // evaluated against — both snapshotted once per control step inside advance(), at the same
  // instant the MOR action clip is computed (2026-08-06). Consumed by trainManager.hpp's basic_MOR,
  // replacing pdOnlyTorque_/gv_ (now downstream of the clip and therefore tautologically
  // MOR-compliant, unable to teach the actor anything about what it actually asked for).
  const Eigen::VectorXd& getRawDemandTorque() const { return rawDemandTorque_; }
  const Eigen::VectorXd& getRawDemandSpeed() const { return rawDemandSpeed_; }

  // Equivalent battery pack current (A) implied by the decision-time demand — see advance()'s
  // batteryCurrentDemand_ comment. Consumed by trainManager.hpp's basic_battery_limit.
  double getBatteryCurrentDemand() const { return batteryCurrentDemand_; }

  void getInitState(Eigen::VectorXd &gc, Eigen::VectorXd &gv) {
    gc.resize(gcDim_);
    gv.resize(gvDim_);
    gc << gc_init_;
    gv << gv_init_;
  }

  Eigen::VectorXd& getActionStd() { return actionStd_; }

  Eigen::VectorXd& getActionMean() { return actionMean_; }

private:
  raisim::ArticulatedSystem *raibot_;

  int gcDim_;
  int gvDim_;
  int nJoints_;
  Eigen::VectorXd gc_init_;
  Eigen::VectorXd gv_init_;
  Eigen::VectorXd jointPGain_;
  Eigen::VectorXd jointDGain_;

  Eigen::VectorXd gc_;
  Eigen::VectorXd gv_;
  raisim::Mat<3,3> rot_;
  Eigen::Vector3d bodyAngularVel_;
  std::vector<size_t> footFrameIndices_;

  int obDim_;
  int estDim_;
  int actionDim_;
  double max_height_ = 0.0;
  double jumpToggle_ = 0.0;      // continuous [0,1] jump command signal, not a binary bit; see setJumpToggle()
  Eigen::Vector3d command_;
  Eigen::VectorXd cmdCurrent_;   // [max_height, vx_body, vy_body, yaw_rate, jump_command_signal] — current frame only
  Eigen::VectorXd stateRaw_;     // 42-dim [proprio] — stacked across history
  Eigen::VectorXd obFlat_;       // 47-dim cmd+state fallback (historyInput_=false only)

  std::vector<int> historySelected_;
  std::vector<Eigen::VectorXf> history_;
  Eigen::VectorXf historyFloat_;

  Eigen::VectorXd pTarget_;
  Eigen::VectorXd pTarget12_;
  Eigen::VectorXd vTarget_;
  Eigen::VectorXd actionMean_;
  Eigen::VectorXd actionStd_;
  Eigen::VectorXd rawDemandTorque_;  // see getRawDemandTorque()
  Eigen::VectorXd rawDemandSpeed_;   // see getRawDemandSpeed()
  double batteryCurrentDemand_ = 0.0;  // see getBatteryCurrentDemand()

  // Action-level MOR clip (2026-08-11) — see advance()'s own comment. Const: advance() only ever
  // reads actuator()/powerSource()/power() from it, never mutates trainManager's MotorModel.
  const mor::MotorModel *motor_ = nullptr;

 public:
  // Wired once from Environment.hpp's constructor, right after trainManager::create() has
  // actually constructed its motor_ — mirrors the existing controller_->trainManager pointer
  // (trainManager.hpp's own controller_ member) in the opposite direction.
  void setMotorModel(const mor::MotorModel *motor) { motor_ = motor; }
};

} // namespace raisim

#endif //_RSG_RAIBOT_RAIBOT_CONTROLLER_HPP
