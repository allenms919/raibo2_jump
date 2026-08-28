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

// Original manufacturer-fit motor-space curve (breakpoints at motor speed 179.0871/238.3159/
// 252.2438 rad/s, i.e. ~25.04/33.32/35.27 rad/s in joint space after /GEAR_RATIO). Commented
// out, not deleted, for a 07-20 test swap against the simplified joint-space model below —
// pending exact numbers from mentor. Restore this if the simplified model doesn't hold up.
// double getSaturatedTorqueAtMotorSpeed (
//     const double &actuatorTorque,
//     const double &actuatorSpeed)
// {
//   if (actuatorSpeed * actuatorTorque <= 0)
//   {
//     return actuatorTorque;
//   }
//
//   double motorSpeed = actuatorSpeed * GEAR_RATIO;
//   double motorTorque = actuatorTorque / GEAR_RATIO;
//
//   if (std::abs(motorSpeed) < 179.0871)
//   {
//     if (motorSpeed > 0) {
//       motorTorque = std::min(12.68, motorTorque);
//     } else {
//       motorTorque = std::max(-12.68, motorTorque);
//     }
//   }
//   else if (std::abs(motorSpeed) < 238.3159)
//   {
//     if (motorSpeed > 0) {
//       motorTorque = std::min(-0.1497 * motorSpeed + 39.6241, motorTorque);
//     } else {
//       motorTorque = std::max(-0.1497 * motorSpeed - 39.6241, motorTorque);
//     }
//   }
//   else if (std::abs(motorSpeed) < 252.2438)
//   {
//     if (motorSpeed > 0) {
//       motorTorque = std::min(
//           -0.0096 * motorSpeed * motorSpeed + 4.4327 * motorSpeed - 506.3985, motorTorque);
//     } else {
//       motorTorque = std::max(
//           0.0096 * motorSpeed * motorSpeed + 4.4327 * motorSpeed + 506.3985, motorTorque);
//     }
//   }
//   else
//   {
//     motorTorque = 0.;
//   }
//
//   return motorTorque * GEAR_RATIO;
// }

// Simplified joint-space model, widened braking/regen quadrants (07-23; driving-quadrant shape
// from 07-20 test unchanged: flat 80 Nm to 20 rad/s, linear taper to 0 Nm at 30 rad/s). This is the
// same torque-vs-speed ceiling curve trainManager.hpp's simulate() uses for the physics clip AND
// basic_MOR's reward reads (via getUpperTorqueBoundAtSpeed() below) to normalize raw torque into
// tauEff — so the actual applied torque and the reward penalty agree on one hardware model in
// quadrants I/III (basic_MOR's own raw(tauEff) shape is unrelated to this torque-vs-speed curve's
// shape — see trainManager.hpp's updateReward()). Quadrants II/IV (braking:
// torque and speed have opposite signs) were previously left completely unclipped by design (real
// motors can typically brake harder than they drive — see the KAIST Hound MOR paper,
// arXiv:2312.17507, Fig. 3(a): the operating region trapezoid is wider in the braking/regen
// quadrants than the driving ones, since back-EMF adds voltage margin beyond what the battery
// alone supplies) — but "unclipped" allowed torque up to the raised 1000 Nm actuation limit
// (Bug 4, simulate_motor_specs.md), which showed up as e.g. 200 Nm during crouch-descent braking.
// Exact real motor parameters (Kt/Kv/R/Vbus) for Raibo2's actuators to compute the paper's actual
// widened boundary aren't available, so this is a symmetric, conservative approximation instead:
// one continuous line, valid across all signed speed, that is flat +80 Nm up to 20 rad/s, tapers
// through 0 at 30 rad/s (identical to the old driving-quadrant taper), and continues past zero —
// now covering the braking quadrant — down to -80 Nm by 40 rad/s, flat beyond. Mirrored for the
// opposite sign to get the corresponding floor. Operates directly in joint space (actuatorTorque/
// actuatorSpeed are already joint-space values, same as the retired motor-space fit above) — no
// gear-ratio conversion needed since these numbers were given in joint space to begin with.
static constexpr double kPeakTorque = 80.0, kFlatSpeed = 20.0, kZeroSpeed = 30.0;
static constexpr double kSlope = kPeakTorque / (kZeroSpeed - kFlatSpeed);  // 8.0 Nm per rad/s

// τ_upper(speed): ceiling on torque at a given *signed* speed — flat +peak for speed<=20
// (quadrant I driving), tapering through 0 at speed=30, continuing to -peak by speed=40
// (quadrant IV braking, now bounded instead of unclipped), flat beyond. Exposed (not a local
// lambda) so trainManager.hpp's basic_MOR reward can share the exact same curve
// as the physics clip below, rather than duplicating these numbers (07-23).
inline double getUpperTorqueBoundAtSpeed(double speed) {
  double raw = kPeakTorque - kSlope * (speed - kFlatSpeed);
  return std::min(kPeakTorque, std::max(-kPeakTorque, raw));
}

double getSaturatedTorqueAtMotorSpeed (
    const double &actuatorTorque,
    const double &actuatorSpeed)
{
  double upper = getUpperTorqueBoundAtSpeed(actuatorSpeed);    // binds in quadrants I/IV
  double lower = -getUpperTorqueBoundAtSpeed(-actuatorSpeed);  // mirrored: binds in quadrants II/III

  return std::min(upper, std::max(lower, actuatorTorque));
}

} // namespace motor

} // namespace raibo2

} // namespace robot

#endif //_RAIBO_GYM_ROBOT_PARAMETER_HPP
