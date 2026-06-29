//
// Created by suyoung on 6/8/23.
//

#include <vector>
#include <string>

#ifndef _RAIBO_GYM_ROBOT_PARAMETER_HPP
#define _RAIBO_GYM_ROBOT_PARAMETER_HPP

namespace robot
{

struct InertialParameter
{
  double mass;
  raisim::Vec<3> com;
  raisim::Mat<3, 3> inertia;
  raisim::Vec<3> principalInertia;
  raisim::Mat<3, 3> principalAxis;
};

namespace raibo2
{

static constexpr double HIP_LENGTH = 0.09531000;
static constexpr double THIGH_LENGTH = 0.32;
static constexpr double SHANK_LENGTH = 0.30404017;
static constexpr double FOOT_RADIUS = 0.0275;

namespace motor
{

static constexpr double GEAR_RATIO = 7.154;

double getSaturatedTorqueAtMotorSpeed (
    const double &actuatorTorque,
    const double &actuatorSpeed)
{
  if (actuatorSpeed * actuatorTorque <= 0)
  {
    return actuatorTorque;
  }

  double motorSpeed = actuatorSpeed * GEAR_RATIO;
  double motorTorque = actuatorTorque / GEAR_RATIO;

  if (std::abs(motorSpeed) < 179.0871)
  {
    if (motorSpeed > 0) {
      motorTorque = std::min(12.68, motorTorque);
    } else {
      motorTorque = std::max(-12.68, motorTorque);
    }
  }
  else if (std::abs(motorSpeed) < 238.3159)
  {
    if (motorSpeed > 0) {
      motorTorque = std::min(-0.1497 * motorSpeed + 39.6241, motorTorque);
    } else {
      motorTorque = std::max(-0.1497 * motorSpeed - 39.6241, motorTorque);
    }
  }
  else if (std::abs(motorSpeed) < 252.2438)
  {
    if (motorSpeed > 0) {
      motorTorque = std::min(
          -0.0096 * motorSpeed * motorSpeed + 4.4327 * motorSpeed - 506.3985, motorTorque);
    } else {
      motorTorque = std::max(
          0.0096 * motorSpeed * motorSpeed + 4.4327 * motorSpeed + 506.3985, motorTorque);
    }
  }
  else
  {
    motorTorque = 0.;
  }

  return motorTorque * GEAR_RATIO;
}

} // namespace motor

} // namespace raibo2

} // namespace robot

#endif //_RAIBO_GYM_ROBOT_PARAMETER_HPP
