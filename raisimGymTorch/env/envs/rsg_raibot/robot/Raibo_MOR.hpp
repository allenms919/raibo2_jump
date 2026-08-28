//----------------------------------------------------------//
// Motor Operating Region (MOR) model for RAIBO2             //
//----------------------------------------------------------//
//
// Ported nearly verbatim (2026-08-10) from the backflip reference codebase
// (~/Downloads/Raibo2 MOR_20260806/Raibo_MOR.hpp) — a physics-based motor+battery model built from
// real measured PMSM parameters (Rs, Ls, pole pairs, torque constant, saturation curve) and a
// real battery pack model (EMF, series resistance, charge/discharge current limits), replacing this
// project's older flat-80Nm/taper-to-30rad/s approximation (robot/robotParameter.hpp's
// motor::getSaturatedTorqueAtMotorSpeed(), from the arXiv:2312.17507 paper's crude series-DC-circuit
// voltage approximation — see claude/summary.md's 08-06 entry for why that approximation was
// abandoned). No functional changes from the reference — see trainManager.hpp for how this project
// wires it in (substep-resolution torque clip, gated on the `simulate_motor_specs` cfg flag).

#pragma once

#include "raisim/World.hpp"

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace raisim {
namespace mor {

//============================================================================//
// Part 1. Conventions and stateless maths                                    //
//============================================================================//

/// Space-vector PWM lets an inverter reach a phase amplitude of Vdc / sqrt(3).
inline constexpr double sqrt3 = 1.7320508075688772935;

 // |i| <= ratedCurrent     tau = torqueConstant * i          exact
 // |i| >  ratedCurrent     tau = c0 + c1*i + c2*i^2          fitted

struct SaturationFit {
  double c0 = 0.0;
  double c1 = 0.0;
  double c2 = 0.0;
};

/// Closed interval of reachable torque
struct TorqueBounds {
  double lower = 0.0;
  double upper = 0.0;
};

/// The same interval one step earlier in the chain, in rotor amperes
struct CurrentBounds {
  double lower = 0.0;
  double upper = 0.0;
};

/// One actuator: its winding, its gearbox, and its torque curve.
struct ActuatorParameters {
  std::string name;

  double phaseResistance = 0.0;   ///< Ohm, per phase
  double phaseInductance = 0.0;   ///< H, per phase
  double polePairs       = 1.0;   ///< pole PAIRS
  double reductionRatio  = 1.0;   ///< jointTorque / rotorTorque

  double torqueConstant     = 0.0;  ///< N*m/A, exact below ratedCurrent
  double ratedCurrent       = 0.0;  ///< A, where the linear region ends
  double driverCurrentLimit = 0.0;  ///< A, the hard ceiling the driver enforces
  SaturationFit saturation;         ///< only consulted above ratedCurrent
};

/// True when the whole operating range is linear, i.e. no saturation is modeled.
inline bool isLinearThroughout(const ActuatorParameters &p) {
  return p.ratedCurrent >= p.driverCurrentLimit;
}

/// Torque at the end of the linear region.
inline double ratedTorque(const ActuatorParameters &p) {
  return p.torqueConstant * p.ratedCurrent;
}

/// Magnet flux linkage, from tau = 1.5 * polePairs * flux * i_q.
inline double fluxLinkage(const ActuatorParameters &p) {
  return p.torqueConstant / (1.5 * p.polePairs);
}

/// Rotor current -> rotor torque
inline double currentToTorque(const ActuatorParameters &p, double rotorCurrent) {
  const double sign = (rotorCurrent < 0.0) ? -1.0 : 1.0;
  const double magnitude = std::min(std::abs(rotorCurrent), p.driverCurrentLimit);

  if (magnitude <= p.ratedCurrent)
    return sign * magnitude * p.torqueConstant;

  const SaturationFit &fit = p.saturation;
  return sign * (fit.c0 + fit.c1 * magnitude + fit.c2 * magnitude * magnitude);
}

/// Rotor torque -> rotor current.
inline double torqueToCurrent(const ActuatorParameters &p, double rotorTorque) {
  const double sign = (rotorTorque < 0.0) ? -1.0 : 1.0;
  const double magnitude = std::abs(rotorTorque);

  if (magnitude <= ratedTorque(p))
    return sign * magnitude / p.torqueConstant;

  // Invert tau = c0 + c1*i + c2*i^2 for i with the quadratic formula
  const SaturationFit &fit = p.saturation;
  double current = magnitude / p.torqueConstant;  // // A torque no current can produce returns the driver's ceiling.
  if (std::abs(fit.c2) > 1.0e-12) {
    const double discriminant = fit.c1 * fit.c1 - 4.0 * fit.c2 * (fit.c0 - magnitude);
    if (discriminant >= 0.0)
      current = (-fit.c1 + std::sqrt(discriminant)) / (2.0 * fit.c2);
  } else if (std::abs(fit.c1) > 1.0e-12) {
    current = (magnitude - fit.c0) / fit.c1;
  }

  return sign * std::min(current, p.driverCurrentLimit);
}

/// Largest rotor torque the driver can produce, at its current ceiling.
inline double maxRotorTorque(const ActuatorParameters &p) {
  return currentToTorque(p, p.driverCurrentLimit);
}

/// Heat dissipated in a three-phase winding carrying this current amplitude.
inline double copperLoss(const ActuatorParameters &p, double current) {
  return 1.5 * p.phaseResistance * current * current;
}

/// Reject a parameter set that cannot produce a usable motor model.
inline void validateActuator(const ActuatorParameters &p) {
  const std::string tag = "[RAIBO_MOR] actuator '" + p.name + "': ";

  if (!(p.phaseResistance > 0.0))
    throw std::runtime_error(tag + "phaseResistance must be positive.");
  if (!(p.phaseInductance >= 0.0))
    throw std::runtime_error(tag + "phaseInductance must be non-negative.");
  if (!(p.polePairs >= 1.0))
    throw std::runtime_error(tag + "polePairs must be at least 1 (pole pairs, not poles).");
  if (!(p.reductionRatio > 0.0))
    throw std::runtime_error(tag + "reductionRatio must be positive.");

  if (!(p.torqueConstant > 0.0))
    throw std::runtime_error(tag + "torqueConstant must be positive.");
  if (!(p.ratedCurrent > 0.0))
    throw std::runtime_error(tag + "ratedCurrent must be positive.");
  if (!(p.driverCurrentLimit >= p.ratedCurrent))
    throw std::runtime_error(tag + "driverCurrentLimit must be at least ratedCurrent. "
                                   "Set them equal to model no saturation.");

  if (isLinearThroughout(p))
    return;  // return if the saturation fit is not used

  // The fitted curve has to give positive torque where the linear law hands over.
  const double joinTorque = p.saturation.c0 + p.saturation.c1 * p.ratedCurrent +
                            p.saturation.c2 * p.ratedCurrent * p.ratedCurrent;
  if (joinTorque <= 0.0)
    throw std::runtime_error(tag + "the saturation fit is not positive at ratedCurrent (" +
                             std::to_string(joinTorque) + " N*m), so ratedCurrent is below the "
                             "range the curve was fitted to.");

  // The fitted curve must still be rising at the driver's current limit.
  if (p.saturation.c2 < 0.0) {
    const double peakCurrent = -p.saturation.c1 / (2.0 * p.saturation.c2);
    if (peakCurrent < p.driverCurrentLimit)
      throw std::runtime_error(tag + "saturation fit peaks at " + std::to_string(peakCurrent) +
                               " A, inside the driver current limit of " +
                               std::to_string(p.driverCurrentLimit) + " A.");
  }

  // Above the rating more current must still mean more torque.
  if (!(maxRotorTorque(p) > ratedTorque(p)))
    throw std::runtime_error(tag + "saturation fit is not increasing above the rated point.");
}

/*
 * THE VOLTAGE MODEL
 *
 * Under field-oriented control with i_d = 0, a PMSM in steady state satisfies
 *
 *   v_d = -we * Ls * i          v_q = Rs * i + we * flux
 *
 * where we is the electrical velocity, polePairs * rotorVelocity. Squaring and
 * adding gives a quadratic in current:
 *
 *   |v|^2 = impedanceSq * i^2 + crossTerm * i + backEmfSq
 *
 * The inverter can only supply |v| <= maxPhaseVoltage, so the reachable current
 * is the interval between the two roots.
 *
 */
struct VoltageTerms {
  double impedanceSq = 0.0;  ///< Rs^2 + (we*Ls)^2, multiplies i^2
  double crossTerm   = 0.0;  ///< 2*Rs*flux*we,     multiplies i
  double backEmfSq   = 0.0;  ///< (flux*we)^2,      present even at i = 0
};

inline VoltageTerms voltageTerms(const ActuatorParameters &p, double rotorVelocity) {
  const double electricalVelocity = p.polePairs * rotorVelocity;
  const double resistance = p.phaseResistance;
  const double inductance = p.phaseInductance;
  const double flux = fluxLinkage(p);

  VoltageTerms terms;
  terms.impedanceSq = resistance * resistance +
                      electricalVelocity * electricalVelocity * inductance * inductance;
  terms.crossTerm = 2.0 * resistance * flux * electricalVelocity;
  terms.backEmfSq = flux * flux * electricalVelocity * electricalVelocity;
  return terms;
}

/// For logging and reward calculation, clipping operates in reachableTorqueBounds()
inline double requiredPhaseVoltage(const ActuatorParameters &p,
                                   double rotorTorque,
                                   double rotorVelocity) {
  const VoltageTerms terms = voltageTerms(p, rotorVelocity);
  const double current = torqueToCurrent(p, rotorTorque);
  /// |v| = √(impedanceSq·i² + crossTerm·i + backEmfSq)
  return std::sqrt(std::max(0.0, terms.impedanceSq * current * current +
                                 terms.crossTerm * current + terms.backEmfSq));
}

/// Solve the voltage constraint for the reachable current interval in rotor
/// space, clamp it to the driver, then convert it to torque.
inline TorqueBounds reachableTorqueBounds(const ActuatorParameters &p,
                                          double rotorVelocity,
                                          double supplyVoltage,
                                          CurrentBounds *reachedCurrent = nullptr) {
  const double maxPhaseVoltage = std::max(0.0, supplyVoltage) / sqrt3;
  const VoltageTerms terms = voltageTerms(p, rotorVelocity);
  const double offset = terms.backEmfSq - maxPhaseVoltage * maxPhaseVoltage;

  double lowerCurrent, upperCurrent;
  if (terms.impedanceSq <= 1.0e-12) {
    lowerCurrent = -p.driverCurrentLimit;
    upperCurrent = p.driverCurrentLimit;
  } else {
    const double discriminant =
        terms.crossTerm * terms.crossTerm - 4.0 * terms.impedanceSq * offset;
    if (discriminant >= 0.0) { // the supply reaches this speed: two real roots
      const double root = std::sqrt(discriminant);
      lowerCurrent = (-terms.crossTerm - root) / (2.0 * terms.impedanceSq);
      upperCurrent = (-terms.crossTerm + root) / (2.0 * terms.impedanceSq);
    } else { // past no-load: no current satisfies it, so collapse to the vertex
      lowerCurrent = upperCurrent = -terms.crossTerm / (2.0 * terms.impedanceSq);
    }
  }

  const double maxCurrent = p.driverCurrentLimit;
  lowerCurrent = std::clamp(lowerCurrent, -maxCurrent, maxCurrent);
  upperCurrent = std::clamp(upperCurrent, -maxCurrent, maxCurrent);

  if (reachedCurrent) *reachedCurrent = CurrentBounds{lowerCurrent, upperCurrent};

  // Guards against the torque-current curve stepping down at ratedCurrent
  double upperTorque = currentToTorque(p, upperCurrent);
  double lowerTorque = currentToTorque(p, lowerCurrent);
  const double linearPeak = p.torqueConstant * p.ratedCurrent;
  if (upperCurrent > p.ratedCurrent && lowerCurrent < p.ratedCurrent)
    upperTorque = std::max(upperTorque, linearPeak);
  if (lowerCurrent < -p.ratedCurrent && upperCurrent > -p.ratedCurrent)
    lowerTorque = std::min(lowerTorque, -linearPeak);

  return TorqueBounds{lowerTorque, upperTorque};
}

/// Intersect a reachable-torque interval with the URDF limits of the joint.
inline TorqueBounds intersectWithURDFLimits(const TorqueBounds &bounds,
                                            double jointMin, double jointMax) {
  const double lower = std::min(bounds.lower, bounds.upper);
  const double upper = std::max(bounds.lower, bounds.upper);

  const TorqueBounds clipped{std::max(lower, jointMin), std::min(upper, jointMax)};
  if (clipped.lower <= clipped.upper)
    return clipped;

  // Empty intersection, so the envelope sits wholly on one side of the joint.
  const double nearest = (upper < jointMin) ? jointMin : jointMax;
  return TorqueBounds{nearest, nearest};
}

//============================================================================//
// Part 1.5. Battery water-filling — motorPower(i) as a function of rotor      //
// current, exactly piecewise-quadratic (linear-torque region + saturation-   //
// fit region each give an exact quadratic once multiplied through), so both  //
// the range and the inverse can be solved analytically, per segment, rather  //
// than by numerical search. Not part of the reference codebase — new design  //
// (2026-08-10, corrected 2026-08-11) redistributing the pack's shared        //
// current/power budget across all 12 joints (see waterFillPower() below —    //
// deliberately no pre-exclusion of already-clipped joints). Called from      //
// raibotController::advance()'s action-level clip, once per control step —   //
// NOT from the substep-level clip (trainManager.hpp's simulate() only runs   //
// the per-joint reachableTorqueBounds() clip below, no water-filling).      //
//============================================================================//

/// motorPower(i) = rotorTorque(i)*rotorVelocity + copperLoss(i) is exactly A*i^2 + B*i + C
/// within whichever of the three currentToTorque() branches contains i (i <= -ratedCurrent,
/// -ratedCurrent < i < ratedCurrent, i >= ratedCurrent) — mirrors currentToTorque()'s own
/// branching exactly, so pass an `i` already known to be inside the desired segment.
struct PowerQuadratic { double A = 0.0, B = 0.0, C = 0.0; };

inline PowerQuadratic motorPowerQuadraticAt(const ActuatorParameters &p, double i, double rotorVelocity) {
  const double copperCoeff = 1.5 * p.phaseResistance;  // electrical: copperCoeff * i^2, always present
  if (std::abs(i) <= p.ratedCurrent) {
    // rotorTorque(i) = torqueConstant * i (both signs, same formula)
    return PowerQuadratic{copperCoeff, rotorVelocity * p.torqueConstant, 0.0};
  }
  const SaturationFit &f = p.saturation;
  if (i > 0.0) {
    // rotorTorque(i) = c0 + c1*i + c2*i^2
    return PowerQuadratic{rotorVelocity * f.c2 + copperCoeff, rotorVelocity * f.c1, rotorVelocity * f.c0};
  }
  // i < -ratedCurrent: rotorTorque(i) = -(c0 + c1*|i| + c2*i^2) = -c0 + c1*i - c2*i^2  (|i|=-i here)
  return PowerQuadratic{copperCoeff - rotorVelocity * f.c2, rotorVelocity * f.c1, -rotorVelocity * f.c0};
}

inline double evalPowerQuadratic(const PowerQuadratic &q, double i) { return q.A * i * i + q.B * i + q.C; }

/// Sorted breakpoints of the piecewise segments within [iLo, iHi]: the interval's own ends, plus
/// whichever of +-ratedCurrent fall strictly inside (where the torque curve's own definition
/// changes). Adjacent pairs are each one exact-quadratic segment.
inline std::vector<double> powerSegmentBoundaries(const ActuatorParameters &p, double iLo, double iHi) {
  std::vector<double> pts = {iLo, iHi};
  if (-p.ratedCurrent > iLo && -p.ratedCurrent < iHi) pts.push_back(-p.ratedCurrent);
  if (p.ratedCurrent > iLo && p.ratedCurrent < iHi) pts.push_back(p.ratedCurrent);
  std::sort(pts.begin(), pts.end());
  return pts;
}

/// min/max of motorPower(i, rotorVelocity) over i in [iLo, iHi] — evaluates every segment's own
/// two endpoints plus its interior vertex (only when that vertex actually falls within that
/// segment), across all segments, and takes the overall min/max of that candidate set. Exact:
/// no grid search, no missed local extrema, handles the high-speed "range collapses to
/// negative-only, the max may not be at iHi anymore" case the same way as everything else, by
/// construction rather than a hand-picked special case.
struct PowerRange { double lower = 0.0, upper = 0.0; };

inline PowerRange motorPowerRange(const ActuatorParameters &p, double iLo, double iHi, double rotorVelocity) {
  const std::vector<double> bounds = powerSegmentBoundaries(p, iLo, iHi);
  PowerRange range;
  bool first = true;
  for (size_t s = 0; s + 1 < bounds.size(); s++) {
    const double segLo = bounds[s], segHi = bounds[s + 1];
    if (segHi <= segLo) continue;  // degenerate (breakpoint coincides with an end)
    const PowerQuadratic q = motorPowerQuadraticAt(p, 0.5 * (segLo + segHi), rotorVelocity);
    std::vector<double> candidates = {segLo, segHi};
    if (q.A > 1.0e-12) {
      const double vertex = -q.B / (2.0 * q.A);
      if (vertex > segLo && vertex < segHi) candidates.push_back(vertex);
    }
    for (double ic : candidates) {
      const double P = evalPowerQuadratic(q, ic);
      if (first || P < range.lower) range.lower = P;
      if (first || P > range.upper) range.upper = P;
      first = false;
    }
  }
  return range;
}

/// Solve motorPower(i, rotorVelocity) == target for i within [iLo, iHi]. Multiple roots can
/// exist (the piecewise-quadratic shape can dip through the same power level twice); of every
/// root found across every segment, returns the one with the smallest |i| — the current that
/// uses the least current to realize the same required power, per the project's own
/// current-is-the-real-constraint reasoning. Assumes target is already known to lie within
/// motorPowerRange()'s [lower, upper] for this same (p, iLo, iHi, rotorVelocity); if it somehow
/// isn't (float slop at the range's own boundary), falls back to the interval midpoint.
inline double solveCurrentForPower(const ActuatorParameters &p, double iLo, double iHi,
                                   double rotorVelocity, double target) {
  const std::vector<double> bounds = powerSegmentBoundaries(p, iLo, iHi);
  bool found = false;
  double best = 0.0;
  constexpr double kSegSlop = 1.0e-9;
  for (size_t s = 0; s + 1 < bounds.size(); s++) {
    const double segLo = bounds[s], segHi = bounds[s + 1];
    if (segHi <= segLo) continue;
    const PowerQuadratic q = motorPowerQuadraticAt(p, 0.5 * (segLo + segHi), rotorVelocity);
    auto considerRoot = [&](double root) {
      if (root < segLo - kSegSlop || root > segHi + kSegSlop) return;
      root = std::clamp(root, segLo, segHi);
      if (!found || std::abs(root) < std::abs(best)) { best = root; found = true; }
    };
    if (std::abs(q.A) < 1.0e-12) {
      if (std::abs(q.B) < 1.0e-12) continue;  // flat segment, no unique root
      considerRoot((target - q.C) / q.B);
      continue;
    }
    const double disc = q.B * q.B - 4.0 * q.A * (q.C - target);
    if (disc < 0.0) continue;
    const double root = std::sqrt(disc);
    considerRoot((-q.B - root) / (2.0 * q.A));
    considerRoot((-q.B + root) / (2.0 * q.A));
  }
  return found ? best : std::clamp(0.0, iLo, iHi);
}

/// Water-filling: allocate `targetTotal` across every entry of `desired`, each bounded by the
/// matching entry of `range`, minimizing sum((allocated_i - desired_i)^2). Stateless and general —
/// takes no stance on which motors, if any, were already individually clipped elsewhere; every
/// entry participates with its own genuine range, so an already-pinned motor can still be asked to
/// move further within that range if the shared budget needs it to (2026-08-11 — deliberately not
/// pre-excluding clipped motors from the pool, since doing so can force a small remaining subset to
/// absorb the whole adjustment even though a previously-pinned motor may have real room left to
/// help). KKT structure: allocated_i = clamp(desired_i - lambda, range_i.lower, range_i.upper) for
/// a single shared lambda, found by bisection.
inline std::vector<double> waterFillPower(const std::vector<double> &desired,
                                          const std::vector<PowerRange> &range,
                                          double targetTotal) {
  const size_t n = desired.size();
  double minDesired = desired[0], maxDesired = desired[0];
  double minLower = range[0].lower, maxUpper = range[0].upper;
  for (size_t i = 1; i < n; i++) {
    minDesired = std::min(minDesired, desired[i]);
    maxDesired = std::max(maxDesired, desired[i]);
    minLower = std::min(minLower, range[i].lower);
    maxUpper = std::max(maxUpper, range[i].upper);
  }
  double lambdaLo = minDesired - maxUpper - 1.0;  // f(lambdaLo) == sum(range_i.upper)
  double lambdaHi = maxDesired - minLower + 1.0;  // f(lambdaHi) == sum(range_i.lower)

  auto sumAt = [&](double lambda) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += std::clamp(desired[i] - lambda, range[i].lower, range[i].upper);
    return s;
  };

  double lambda = 0.5 * (lambdaLo + lambdaHi);
  for (int iter = 0; iter < 60; iter++) {
    lambda = 0.5 * (lambdaLo + lambdaHi);
    if (sumAt(lambda) > targetTotal) lambdaLo = lambda; else lambdaHi = lambda;  // sumAt is non-increasing in lambda
  }
  lambda = 0.5 * (lambdaLo + lambdaHi);

  std::vector<double> allocated(n);
  for (size_t i = 0; i < n; i++)
    allocated[i] = std::clamp(desired[i] - lambda, range[i].lower, range[i].upper);
  return allocated;
}

//============================================================================//
// Part 2. The model                                                          //
//============================================================================//

struct SeriesResistance {
  /// Ohm, the whole pack. S cells in series by P in parallel, each Rc, gives
  /// (S/P)*Rc -- so 20S6P of 60 mOhm cells is 0.200 Ohm, not 0.060.
  double cells = 0.0;
  /// Ohm, the main fuse at the pack output.
  double fuse = 0.0;

  double total() const { return cells + fuse; }
};

/// Battery or bench supply feeding every actuator.
struct PowerSource {
  double emf = 0.0;             ///< V, open-circuit voltage (this episode's sampled state of charge)
  SeriesResistance resistance;  ///< Ohm, see above; the model uses .total()
  double currentMin = 0.0;      ///< A, regeneration limit (negative)
  double currentMax = 0.0;      ///< A, discharge limit
  /// V, the pack's real fixed physical ceiling (fully charged) — the terminal-voltage clamp's
  /// upper bound. NOT the same as emf: emf tracks this episode's slowly-varying state of charge,
  /// while voltageMax is a fixed hardware rating. During regen (negative current), terminal
  /// voltage rises above emf via internal resistance and must be capped at this real ceiling
  /// instead, or it would either be clipped straight back down to emf (physically wrong — a real
  /// pack can accept charge above its present open-circuit voltage) or left unbounded (also wrong
  /// — no real pack accepts unlimited overcharge voltage).
  double voltageMax = 0.0;
};

/// What the actuators are drawing right now.
struct PowerState {
  double mechanical = 0.0;      ///< W, sum of jointTorque * jointVelocity
  double electrical = 0.0;      ///< W, copper loss
  double current = 0.0;         ///< A, drawn from the supply
  double terminalVoltage = 0.0; ///< V, at the supply terminals under load
};

class MotorModel {
 public:
  MotorModel(ArticulatedSystem* robot, size_t nActuators);

  /// Give every actuated joint the same motor.
  void setActuatorsUniform(const ActuatorParameters& params);

  /// Override one actuator, indexed 0 .. nActuators-1.
  void setActuator(size_t index, const ActuatorParameters& params);

  void setPowerSource(const PowerSource& source);

  /// Take a snapshot of the actuation limits raisim reports
  void configure();

  /// Clip the pending torque onto the operating region
  void applyTorqueLimits();

  /// Work out what the operating region would have done
  void evaluateOnly();

  /// Refresh the power state only
  void updatePower();

  size_t actuatorCount() const { return actuatorCount_; }
  const ActuatorParameters& actuator(size_t index) const;

  const PowerSource& powerSource() const { return powerSource_; }
  const PowerState& power() const { return power_; }

  /// Joint torque the controller asked for, before the MOR clipping
  const Eigen::VectorXd& requestedTorque() const { return requestedTorque_; }
  const Eigen::VectorXd& torqueBoundLower() const { return boundLower_; }
  const Eigen::VectorXd& torqueBoundUpper() const { return boundUpper_; }

  /// The same interval in rotor amperes
  const Eigen::VectorXd& currentBoundLower() const { return currentLower_; }
  const Eigen::VectorXd& currentBoundUpper() const { return currentUpper_; }

  /// Joint torque clipped
  const Eigen::VectorXd& removedTorque() const { return removedTorque_; }

  /// Phase voltage each actuator demanded before clipping
  const Eigen::VectorXd& requiredVoltage() const { return requiredVoltage_; }

  /// Rotor current asked for, and the rotor current that came out
  const Eigen::VectorXd& requestedCurrent() const { return requestedCurrent_; }
  const Eigen::VectorXd& deliveredCurrent() const { return deliveredCurrent_; }

  /// Actuation limits captured by configure(), in the joint frame
  const Eigen::VectorXd& jointTorqueMax() const { return jointTorqueMax_; }
  const Eigen::VectorXd& jointTorqueMin() const { return jointTorqueMin_; }

 private:
  void requireConfigured(const char* caller) const;
  Eigen::VectorXd requestedJointTorque() const;
  void evaluateOperatingRegion();
  void removeExcessTorque();

  ArticulatedSystem* robot_ = nullptr;
  size_t actuatorCount_ = 0;

  std::vector<ActuatorParameters> actuators_;
  bool hasActuators_ = false;

  PowerSource powerSource_;
  bool hasPowerSource_ = false;
  PowerState power_;

  Eigen::VectorXd jointTorqueMax_, jointTorqueMin_;
  Eigen::VectorXd requestedTorque_, boundLower_, boundUpper_;
  Eigen::VectorXd currentLower_, currentUpper_;
  Eigen::VectorXd removedTorque_, requiredVoltage_;
  Eigen::VectorXd requestedCurrent_, deliveredCurrent_;
};

//============================================================================//
// Part 3. Implementation                                                     //
//============================================================================//

inline MotorModel::MotorModel(ArticulatedSystem* robot, size_t nActuators)
    : robot_(robot), actuatorCount_(nActuators) {
  if (!robot_)
    throw std::runtime_error("[RAIBO_MOR] MotorModel needs a non-null ArticulatedSystem.");
  if (actuatorCount_ == 0)
    throw std::runtime_error("[RAIBO_MOR] MotorModel needs at least one actuator.");

  const size_t dof = robot_->getDOF();
  if (actuatorCount_ > dof)
    throw std::runtime_error("[RAIBO_MOR] nActuators (" + std::to_string(actuatorCount_) +
                             ") exceeds the robot DOF (" + std::to_string(dof) + ").");

  actuators_.resize(actuatorCount_);
}

inline void MotorModel::setActuatorsUniform(const ActuatorParameters& params) {
  validateActuator(params);
  std::fill(actuators_.begin(), actuators_.end(), params);
  hasActuators_ = true;
}

inline void MotorModel::setActuator(size_t index, const ActuatorParameters& params) {
  if (index >= actuatorCount_)
    throw std::runtime_error("[RAIBO_MOR] setActuator() index " + std::to_string(index) +
                             " is out of range.");
  validateActuator(params);
  actuators_[index] = params;
  hasActuators_ = true;
}

inline const ActuatorParameters& MotorModel::actuator(size_t index) const {
  if (index >= actuatorCount_)
    throw std::runtime_error("[RAIBO_MOR] actuator() index " + std::to_string(index) +
                             " is out of range.");
  return actuators_[index];
}

inline void MotorModel::setPowerSource(const PowerSource& source) {
  if (!(source.emf > 0.0) || !std::isfinite(source.emf))
    throw std::runtime_error("[RAIBO_MOR] power source emf must be positive and finite.");

  for (auto [name, value] : {std::pair<const char*, double>{"cells", source.resistance.cells},
                             {"fuse", source.resistance.fuse}})
    if (!(value >= 0.0) || !std::isfinite(value))
      throw std::runtime_error(std::string("[RAIBO_MOR] series resistance '") + name +
                               "' must be non-negative and finite.");
  if (!(source.currentMin < source.currentMax))
    throw std::runtime_error("[RAIBO_MOR] power source needs currentMin < currentMax.");
  if (!(source.voltageMax > 0.0) || !std::isfinite(source.voltageMax))
    throw std::runtime_error("[RAIBO_MOR] power source voltageMax must be positive and finite.");
  if (!(source.emf <= source.voltageMax))
    throw std::runtime_error("[RAIBO_MOR] power source emf must not exceed voltageMax.");

  powerSource_ = source;
  hasPowerSource_ = true;

  // Start from a rested battery
  // first step sees the full open-circuit voltage, every later one sees the sag the previous step left behind.
  power_ = PowerState{};
  power_.terminalVoltage = source.emf;
}

inline void MotorModel::configure() {
  if (!hasActuators_)
    throw std::runtime_error("[RAIBO_MOR] configure() requires setActuatorsUniform() or "
                             "setActuator() first.");

  const VecDyn& upper = robot_->getActuationUpperLimits();
  const VecDyn& lower = robot_->getActuationLowerLimits();
  if (static_cast<size_t>(upper.size()) < actuatorCount_ ||
      static_cast<size_t>(lower.size()) < actuatorCount_)
    throw std::runtime_error("[RAIBO_MOR] the robot reports fewer actuation limits than the "
                             "configured actuator count.");

  jointTorqueMax_ = upper.e().tail(actuatorCount_);
  jointTorqueMin_ = lower.e().tail(actuatorCount_);

  for (size_t i = 0; i < actuatorCount_; i++) {
    if (!(jointTorqueMin_[i] < jointTorqueMax_[i]))
      throw std::runtime_error("[RAIBO_MOR] actuator " + std::to_string(i) +
                               " has an empty actuation range. Check the URDF effort tag.");
  }

  requestedTorque_.setZero(actuatorCount_);
  currentLower_.setZero(actuatorCount_);
  currentUpper_.setZero(actuatorCount_);
  boundLower_.setZero(actuatorCount_);
  boundUpper_.setZero(actuatorCount_);
  removedTorque_.setZero(actuatorCount_);
  requiredVoltage_.setZero(actuatorCount_);
  requestedCurrent_.setZero(actuatorCount_);
  deliveredCurrent_.setZero(actuatorCount_);
}

inline void MotorModel::requireConfigured(const char* caller) const {
  if (!hasActuators_)
    throw std::runtime_error(std::string("[RAIBO_MOR] ") + caller + "() requires actuator parameters.");
  if (!hasPowerSource_)
    throw std::runtime_error(std::string("[RAIBO_MOR] ") + caller + "() requires setPowerSource().");
  if (static_cast<size_t>(jointTorqueMax_.size()) != actuatorCount_)
    throw std::runtime_error(std::string("[RAIBO_MOR] ") + caller + "() requires configure().");
}

/// The torque the controller is asking for
inline Eigen::VectorXd MotorModel::requestedJointTorque() const {
  Eigen::VectorXd request =
      robot_->getFeedForwardGeneralizedForce().e().tail(actuatorCount_);
  if (robot_->getControlMode() != ControlMode::PD_PLUS_FEEDFORWARD_TORQUE)
    return request;

  const VecDyn &gc = robot_->getGeneralizedCoordinate();
  const VecDyn &gv = robot_->getGeneralizedVelocity();
  Eigen::VectorXd pGain, dGain;
  robot_->getPdGains(pGain, dGain);
  Eigen::VectorXd posTarget(gc.size()), velTarget(gv.size());
  robot_->getPdTarget(posTarget, velTarget);

  const size_t gcOffset = gc.size() - actuatorCount_;
  const size_t gvOffset = gv.size() - actuatorCount_;
  for (size_t i = 0; i < actuatorCount_; i++)
    request[i] += pGain[gvOffset + i] * (posTarget[gcOffset + i] - gc[gcOffset + i]) +
                  dGain[gvOffset + i] * (velTarget[gvOffset + i] - gv[gvOffset + i]);
  return request;
}

inline void MotorModel::evaluateOperatingRegion() {
  // Battery voltage from the previous step. This step's is not known yet. Clamped to voltageMax
  // (the pack's real fixed ceiling), not emf (this episode's own state-of-charge voltage) — during
  // regen, terminalVoltage can genuinely sit above emf (see PowerSource::voltageMax's comment); this
  // clamp is mostly defensive (updatePower() already bounds terminalVoltage to [0, voltageMax]).
  const double supplyVoltage = std::clamp(power_.terminalVoltage, 0.0, powerSource_.voltageMax);

  const VecDyn generalizedVelocity = robot_->getGeneralizedVelocity();
  const Eigen::VectorXd jointVelocity =
      generalizedVelocity.e().tail(actuatorCount_);
  requestedTorque_ = requestedJointTorque();

  for (size_t i = 0; i < actuatorCount_; i++) {
    const ActuatorParameters& p = actuators_[i];
    const double rotorVelocity = jointVelocity[i] * p.reductionRatio;
    const double rotorTorque = requestedTorque_[i] / p.reductionRatio;

    requiredVoltage_[i] = requiredPhaseVoltage(p, rotorTorque, rotorVelocity);
    requestedCurrent_[i] = torqueToCurrent(p, rotorTorque);

    // Intersect with the URDF's limit - voltage and driver current are already in these bounds
    CurrentBounds reachedCurrent;
    const TorqueBounds rotorBounds =
        reachableTorqueBounds(p, rotorVelocity, supplyVoltage, &reachedCurrent);
    currentLower_[i] = reachedCurrent.lower;
    currentUpper_[i] = reachedCurrent.upper;
    const TorqueBounds bounds = intersectWithURDFLimits(
        TorqueBounds{rotorBounds.lower * p.reductionRatio,
                     rotorBounds.upper * p.reductionRatio},
        jointTorqueMin_[i], jointTorqueMax_[i]);
    boundLower_[i] = bounds.lower;
    boundUpper_[i] = bounds.upper;

    removedTorque_[i] =
        requestedTorque_[i] - std::clamp(requestedTorque_[i], boundLower_[i], boundUpper_[i]);
  }
}

inline void MotorModel::removeExcessTorque() {
  // Subtract, not overwrite.
  // friction and the PD term share this channel and have to survive
  Eigen::VectorXd feedForward = robot_->getFeedForwardGeneralizedForce().e();
  feedForward.tail(actuatorCount_) -= removedTorque_;
  robot_->setGeneralizedForce(feedForward);
}

inline void MotorModel::updatePower() {
  requireConfigured("updatePower");

  // Read back from the robot, so this is the torque actually applied whether or not the clip run
  const VecDyn generalizedVelocity = robot_->getGeneralizedVelocity();
  const VecDyn generalizedForce = robot_->getGeneralizedForce();
  const Eigen::VectorXd jointVelocity =
      generalizedVelocity.e().tail(actuatorCount_);
  const Eigen::VectorXd jointTorque =
      generalizedForce.e().tail(actuatorCount_);

  power_.electrical = 0.0;
  for (size_t i = 0; i < actuatorCount_; i++) {
    const ActuatorParameters& p = actuators_[i];
    deliveredCurrent_[i] = torqueToCurrent(p, jointTorque[i] / p.reductionRatio);
    power_.electrical += copperLoss(p, deliveredCurrent_[i]);
  }

  power_.mechanical = jointTorque.dot(jointVelocity);

  const double demand = power_.mechanical + power_.electrical;
  const double emf = powerSource_.emf;
  const double resistance = powerSource_.resistance.total();

  if (resistance > 1.0e-12) {
    // demand = (emf - I*R) * I, so R*I^2 - emf*I + demand = 0
    const double discriminant = emf * emf - 4.0 * resistance * demand;
    power_.current = (discriminant >= 0.0)
                         ? (emf - std::sqrt(discriminant)) / (2.0 * resistance)
                         : emf / (2.0 * resistance);
  } else { // ideal power supply
    power_.current = demand / emf;
  }

  // Clamped to voltageMax (the pack's real fixed physical ceiling), not emf — during regen
  // (power_.current < 0), -current*resistance is positive, so terminal voltage genuinely rises
  // above this episode's own emf via internal resistance (standard battery behavior); the real
  // limit that matters is the pack's fixed overcharge ceiling, not the episode's sampled state of
  // charge. See PowerSource::voltageMax's comment.
  power_.terminalVoltage = std::clamp(emf - power_.current * resistance, 0.0, powerSource_.voltageMax);
}

inline void MotorModel::applyTorqueLimits() {
  requireConfigured("applyTorqueLimits");
  evaluateOperatingRegion();
  removeExcessTorque();
  updatePower();
}

inline void MotorModel::evaluateOnly() {
  requireConfigured("evaluateOnly");
  evaluateOperatingRegion();
  updatePower();
}

}  // namespace mor
}  // namespace raisim
