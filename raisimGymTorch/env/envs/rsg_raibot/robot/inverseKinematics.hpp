// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef _RAIBO_GYM_INVERSE_KINEMATICS_HPP
#define _RAIBO_GYM_INVERSE_KINEMATICS_HPP

#include "robotParameter.hpp"

namespace robot::raibo2
{

enum class LegType : int
{
  LEFT = 1,
  RIGHT = -1,
};

enum class FrameType : int
{
  NOMINAL_FOOT_FRAME = 0,
};

class LegKinematics
{
 public:
  LegKinematics(const LegType legType,
                const FrameType frameType,
                const Eigen::Vector3d &posToNominalFrameFromHAA)
  : legType_(legType),
    operationFrame_(frameType)
  {
    RSFATAL_IF(legType_ != LegType::LEFT && legType_ != LegType::RIGHT,
               "Wrong leg type")
    RSFATAL_IF(operationFrame_ != FrameType::NOMINAL_FOOT_FRAME,
               "Not implemented yet")
    haaPos_ = -posToNominalFrameFromHAA;
    coord_.setZero();
    hfePos_.setZero();
    coordPrior_.setZero();
  }

  ~LegKinematics() = default;

  Eigen::Vector3d inverse(const Eigen::Vector3d &eePos,
                          const double &haaCoordPrior)
  {
    coordPrior_[0] = haaCoordPrior;
    return inverse(eePos);
  }

  Eigen::Vector3d inverse(const Eigen::Vector3d &eePos)
  {
    /// Hip abduction / adduction coordinate:
    /// 2 solutions exist; choose one closer to the previous value.
    coord_[0] = std::atan2(eePos[2] - haaPos_[2], int(legType_) * (eePos[1] - haaPos_[1]));
    double alpha = std::acos(HIP_LENGTH / (eePos.tail(2) - haaPos_.tail(2)).norm());
    double candi0[2] = {coord_[0] + alpha, coord_[0] - alpha};
    coord_[0] = std::abs(candi0[0] - coordPrior_[0]) < std::abs(candi0[1] - coordPrior_[0]) ?
        candi0[0] : candi0[1];
    coord_[0] *= int(legType_);

    hfePos_ = haaPos_;
    hfePos_[1] += int(legType_) * HIP_LENGTH * std::cos(coord_[0]);
    hfePos_[2] += int(legType_) * HIP_LENGTH * std::sin(coord_[0]);

    /// Flexion / extension coordinates:
    /// 2 solutions should exist, but kfe limit of raibo2 makes it unique.
    double distHfeToFoot = (eePos - hfePos_).norm();
    double angThighFoot = std::acos((THIGH_LENGTH * THIGH_LENGTH + distHfeToFoot * distHfeToFoot - \
      SHANK_LENGTH * SHANK_LENGTH) / (2 * THIGH_LENGTH * distHfeToFoot));
    coord_[1] = std::asin(-(eePos[0] - hfePos_[0]) / distHfeToFoot);
    if (eePos[2] - hfePos_[2] >= 0) {
      coord_[1] = coord_[1] > 0. ? M_PI - coord_[1] : -M_PI - coord_[1];
    }
    coord_[1] += angThighFoot;
    coord_[2] = -(angThighFoot + std::asin((THIGH_LENGTH / SHANK_LENGTH) * std::sin(angThighFoot)));

    /// NaN guard
    if (coord_.array().isNaN().any()) {
      coord_ = coordPrior_;
    }
    coordPrior_ = coord_;
    return coord_;
  }

 private:
  LegType legType_;
  FrameType operationFrame_;
  Eigen::Vector3d coord_;

  Eigen::Vector3d coordPrior_;
  Eigen::Vector3d haaPos_;
  Eigen::Vector3d hfePos_;
};

class Kinematics
{
 public:
  Kinematics() = default;
  ~Kinematics() = default;

  void create(const FrameType frameType,
              const std::vector<Eigen::Vector3d> &posToNominalFrameFromHAA)
  {
    legs_.emplace_back(LegType::LEFT, frameType, posToNominalFrameFromHAA[0]);
    legs_.emplace_back(LegType::RIGHT, frameType, posToNominalFrameFromHAA[1]);
    legs_.emplace_back(LegType::LEFT, frameType, posToNominalFrameFromHAA[2]);
    legs_.emplace_back(LegType::RIGHT, frameType, posToNominalFrameFromHAA[3]);
  }

  void inverse(const Eigen::VectorXd &footPositions,
               Eigen::VectorXd &jointCoordinates)
  {
    for (int i = 0; i < legs_.size(); ++i)
      jointCoordinates.segment(3*i, 3) = legs_[i].inverse(footPositions.segment(3*i, 3));
  }

  void _leg_inverse(const size_t legIdx,
                    const Eigen::Vector3d &footPosition,
                    Eigen::Vector3d &legJointCoord)
  {
    legJointCoord = legs_[legIdx].inverse(footPosition);
  }
  
 private:
  std::vector<LegKinematics> legs_;
  
};

} // namespace robot::raibo2

#endif //_RAIBO_GYM_INVERSE_KINEMATICS_HPP
