// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef _RSG_RAIBOT_RAIBOT_CONTROLLER_HPP
#define _RSG_RAIBOT_RAIBOT_CONTROLLER_HPP

#include <set>
#include "raisim/World.hpp"

namespace raisim {

class raibotController {

 public:

  /// V2 obs layout: cmd(4, non-stacked) ++ proprio(42) stacked across history frames. Jump phase is
  /// not part of the actor observation at all (07-14/15, per mentor feedback 07-10) — the actor has
  /// no ground-truth phase signal on real hardware, so it shouldn't condition on one; the critic
  /// still sees the full 2-bit Gray code via trainManager.hpp's asymObservation_ (privileged,
  /// non-stacked, critic-only). A "jump command active" bit was briefly given to the actor here too,
  /// but reverted (07-15): Raibo2 has no contact sensing, so that bit's off-transition at Flight->Land
  /// would have required detecting touchdown — exactly the phase-inference problem being avoided.
  static constexpr int CMD_DIM     = 4;   // max_height, vx, vy, yaw (body frame) — current frame only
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

    /// this is nominal configuration of raibot
    gc_init_ << 0, 0, 0.54, 1, 0.0, 0.0, 0.0,
                0.0, 0.559836, -1.119672, -0.0, 0.559836, -1.119672, 0.0, 0.559836, -1.119672, -0.0, 0.559836, -1.119672;
    raibot_->setState(gc_init_, gv_init_);

    /// set pd gains
    jointPGain_.setZero(gvDim_);
    jointDGain_.setZero(gvDim_);
    jointPGain_.tail(nJoints_).setConstant(100.0);
    jointDGain_.tail(nJoints_).setConstant(0.5);
    raibot_->setPdGains(jointPGain_, jointDGain_);
    pTarget_.tail(12) = gc_init_.tail(12);
    raibot_->setPdTarget(pTarget_, vTarget_);
    raibot_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));

    /// vector dimensions
    obDim_ = CMD_DIM + STATE_DIM;  // 46; flat single-frame obs (used only when historyInput_=false)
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
    raibot_->setControlMode(raisim::ControlMode::PD_PLUS_FEEDFORWARD_TORQUE);

    /// action scaling
    pTarget12_ = action.cast<double>();
    pTarget12_ = pTarget12_.cwiseProduct(actionStd_);
    pTarget12_ += actionMean_;
    pTarget_.tail(nJoints_) = pTarget12_;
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
    raibot_->getPdTarget(pTarget_, vTarget_);

    /// rotate vx/vy command from world frame into body frame; yaw rate is a scalar (unchanged)
    Eigen::Vector3d cmd_body;
    cmd_body[0] = rot_.e()(0,0) * command_[0] + rot_.e()(1,0) * command_[1];
    cmd_body[1] = rot_.e()(0,1) * command_[0] + rot_.e()(1,1) * command_[1];
    cmd_body[2] = command_[2];
    cmdCurrent_ << max_height_,                /// max height command [m]            [0]
        cmd_body;                              /// velocity commands body frame       [1:4]

    stateRaw_ << rot_.e().row(2).transpose(),  /// body orientation: z-axis           [0:3]
        bodyAngularVel_,                       /// body angular velocity              [3:6]
        gc_.tail(12),                          /// joint angles                       [6:18]
        gv_.tail(12),                          /// joint velocity                     [18:30]
        pTarget_.tail(12);                     /// previous action                    [30:42]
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

  // Flat 46-dim (cmd + state) fallback, used only when historyInput_=false.
  const Eigen::VectorXd& getObservation() {
    obFlat_.head(CMD_DIM) = cmdCurrent_;
    obFlat_.tail(STATE_DIM) = stateRaw_;
    return obFlat_;
  }

  const Eigen::VectorXf& getHistory() { return historyFloat_; }

  int getObDim() const { return obDim_; }

  void setMaxHeight(double h) { max_height_ = h; }

  int getEstDim() const { return estDim_; }

  int getActionDim() const { return actionDim_; }

  int getHistoryDim() const { return historyFloat_.size(); }

  Eigen::VectorXd getJointPGain() const { return jointPGain_; }

  Eigen::VectorXd getJointDGain() const { return jointDGain_; }

  Eigen::VectorXd getJointPTarget() const { return pTarget12_; }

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
  Eigen::Vector3d command_;
  Eigen::VectorXd cmdCurrent_;   // [max_height, vx_body, vy_body, yaw_rate] — current frame only
  Eigen::VectorXd stateRaw_;     // 42-dim [proprio] — stacked across history
  Eigen::VectorXd obFlat_;       // 46-dim cmd+state fallback (historyInput_=false only)

  std::vector<int> historySelected_;
  std::vector<Eigen::VectorXf> history_;
  Eigen::VectorXf historyFloat_;

  Eigen::VectorXd pTarget_;
  Eigen::VectorXd pTarget12_;
  Eigen::VectorXd vTarget_;
  Eigen::VectorXd actionMean_;
  Eigen::VectorXd actionStd_;
};

} // namespace raisim

#endif //_RSG_RAIBOT_RAIBOT_CONTROLLER_HPP
