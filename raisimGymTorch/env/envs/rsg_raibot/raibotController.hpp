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
    obDim_ = 66;  // 4 cmd + 42 proprioception + 4 phase + 3 body_lin_vel + 1 body_height + 12 foot_grf (3D×4 feet); all in body frame
    estDim_ = 8;
    actionDim_ = nJoints_;

    actionMean_.setZero(actionDim_);
    actionStd_.setZero(actionDim_);
    obDouble_.setZero(obDim_);
    command_.setZero();
    bodyLinVelWorld_.setZero();
    bodyHeightAboveGround_ = 0.0;
    footGRF_.setZero();

    /// action scaling
    actionMean_ = gc_init_.tail(nJoints_);
    actionStd_.setConstant(0.5);

    /// foot frame indices
    footFrameIndices_.push_back(raibot_->getFrameIdxByName("LF_S2F"));
    footFrameIndices_.push_back(raibot_->getFrameIdxByName("RF_S2F"));
    footFrameIndices_.push_back(raibot_->getFrameIdxByName("LH_S2F"));
    footFrameIndices_.push_back(raibot_->getFrameIdxByName("RH_S2F"));

    /// history config
    historySelected_ = {0, 2, 5, 10, 20};
    history_.resize(historySelected_.back() + 1);
    historyFloat_.setZero(historySelected_.size() * obDim_);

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
      history_[i].setZero(obDim_);
      history_[i] = obDouble_.cast<float>();
    }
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
    bodyLinearVel_ = rot_.e().transpose() * gv_.head(3);
    bodyAngularVel_ = rot_.e().transpose() * gv_.segment(3, 3);
    raibot_->getPdTarget(pTarget_, vTarget_);
    raisim::Vec<3> fpos;
    Eigen::Vector4d footHeights;

    for (int i = 0; i < footFrameIndices_.size(); ++i) {
      raibot_->getFramePosition(footFrameIndices_[i], fpos);
      footHeights[i] = fpos[2];
    }

    /// rotate vx/vy command from world frame into body frame; yaw rate is a scalar (unchanged)
    Eigen::Vector3d cmd_body;
    cmd_body[0] = rot_.e()(0,0) * command_[0] + rot_.e()(1,0) * command_[1];
    cmd_body[1] = rot_.e()(0,1) * command_[0] + rot_.e()(1,1) * command_[1];
    cmd_body[2] = command_[2];

    obDouble_ << max_height_,                  /// max height command [m]            [0]
        cmd_body,                              /// velocity commands body frame       [1:4]
        /// jump phase one-hot (phases 0=prep, 1=push, 2=flight, 3=land)  MLP only    [4:8]
        (double)(jumpPhase_ == 0),
        (double)(jumpPhase_ == 1),
        (double)(jumpPhase_ == 2),
        (double)(jumpPhase_ == 3),
        /// proprioceptive quantities — GRU input                                      [8:50]
        rot_.e().row(2).transpose(),           /// body orientation: z-axis           [8:11]
        bodyAngularVel_,                       /// body angular velocity               [11:14]
        gc_.tail(12),                          /// joint angles                        [14:26]
        gv_.tail(12),                          /// joint velocity                      [26:38]
        pTarget_.tail(12),                     /// previous action                     [38:50]
        /// privileged observations — all in body frame — GRU input                   [50:66]
        bodyLinearVel_,                        /// body linear velocity body frame     [50:53]
        bodyHeightAboveGround_,                /// body height above ground (m)        [53]
        footGRF_.col(0),                       /// LF GRF body frame [fx,fy,fz]        [54:57]
        footGRF_.col(1),                       /// RF GRF body frame [fx,fy,fz]        [57:60]
        footGRF_.col(2),                       /// LH GRF body frame [fx,fy,fz]        [60:63]
        footGRF_.col(3);                       /// RH GRF body frame [fx,fy,fz]        [63:66]
  }

  void updateHistory(const Eigen::VectorXf &ob) {
    std::rotate(history_.begin(), history_.begin()+1, history_.end());
    history_[history_.size() - 1] = ob.head(obDim_);

    for (int i = 0; i < historySelected_.size(); ++i)
      historyFloat_.segment(i * obDim_, obDim_) = history_[historySelected_[i]];
  }

  void setCommand(const Eigen::Ref<EigenVec>& command) {
    command_ = command.cast<double>();

    // project to centrifugal accel. vxy * wz = 0.3 * g
    if (std::abs(command_(2)) - 2.943 / (command_.head(2).norm() + 1e-8) > 0) {
      command_(2) = std::copysign(2.943 / (command_.head(2).norm() + 1e-8), command_(2));
    }
  }

  Eigen::Vector3d getCommand() { return command_; }

  const Eigen::VectorXd& getObservation() { return obDouble_; }

  const Eigen::VectorXf& getHistory() { return historyFloat_; }

  int getObDim() const { return obDim_; }

  void setJumpPhase(int phase) { jumpPhase_ = phase; }

  void setMaxHeight(double h) { max_height_ = h; }

  void setBodyLinVelWorld(const Eigen::Vector3d& v) { bodyLinVelWorld_ = v; }

  void setBodyHeightAboveGround(double h) { bodyHeightAboveGround_ = h; }

  void setFootGRF(const Eigen::Matrix<double, 3, 4>& grf) { footGRF_ = grf; }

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
  Eigen::Vector3d bodyLinearVel_;
  Eigen::Vector3d bodyAngularVel_;
  std::vector<size_t> footFrameIndices_;

  int obDim_;
  int estDim_;
  int actionDim_;
  int jumpPhase_ = 0;
  double max_height_ = 0.0;
  Eigen::Vector3d command_;
  Eigen::Vector3d bodyLinVelWorld_;
  double bodyHeightAboveGround_ = 0.0;
  Eigen::Matrix<double, 3, 4> footGRF_;
  Eigen::VectorXd obDouble_;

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
