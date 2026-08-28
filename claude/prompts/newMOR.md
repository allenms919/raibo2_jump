# New MOR: implemented architecture (2026-08-10, corrected 2026-08-11)

This file previously held a design proposal for a substep-resolution `basic_MOR` reward, written
2026-08-07/08 and explicitly flagged as not implementation-ready. That proposal was superseded
before it was ever built — the project instead pursued the torque-command deployment architecture
it was blocking on. This is a full rewrite, documenting what is now actually implemented:
`raisim::ControlMode::FORCE_AND_TORQUE`, a physics-based motor+battery model ported from a
reference "backflip" codebase, **two separate clip layers** (an action-level one and a
substep-level one — this split was corrected 2026-08-11 from an initial, wrong first attempt that
put everything at substep resolution, see §4), and a reward term built on the same model.
Everything below reflects the current, working code — not a proposal.

---

## 1. Control mode: `FORCE_AND_TORQUE`, not `PD_PLUS_FEEDFORWARD_TORQUE`

**Why the switch was needed.** RaiSim's own implicit-PD mechanism (`Kp·(target−pos) − Kd·vel`,
computed internally and added to whatever feedforward torque is set) only runs under
`ControlMode::PD_PLUS_FEEDFORWARD_TORQUE`. To clip a *physically accurate* torque boundary at
substep resolution, the actual applied torque has to be something this project computes and sets
explicitly every substep, not something RaiSim adds automatically once per `integrate()` call
behind the scenes. `FORCE_AND_TORQUE` bypasses RaiSim's internal PD entirely — `setGeneralizedForce()`
sets the *exact* total torque, full stop.

**Where it's set** (`raibotController.hpp`):
- `create()`: right after `setPdGains()` — which unconditionally forces
  `ControlMode::PD_PLUS_FEEDFORWARD_TORQUE` as a side effect (confirmed against this project's
  installed raisim, `ArticulatedSystem.hpp:1159/1178` — the default mode before any `setPdGains()`
  call is actually already `FORCE_AND_TORQUE`, per `ArticulatedSystem.hpp:1798`) — so the mode has
  to be explicitly restated *after* that call.
- `advance()`: restated every call, defensively, matching the reference codebase's own pattern.
- `Environment.hpp`'s constructor: restated too, purely so the line doesn't read misleadingly (it's
  moot either way, since `raibotController::create()` runs after it and re-forces the mode anyway).

**What this means for the PD gains** (`jointPGain_`/`jointDGain_`, still 100/0.5, unchanged):
they're no longer given to RaiSim via `setPdGains()` for any *functional* purpose — RaiSim ignores
them under `FORCE_AND_TORQUE` regardless of what's stored. Instead, `trainManager::simulate()`
computes the same PD formula explicitly, in this project's own code, every substep:

```cpp
gc_ = robot_->getGeneralizedCoordinate().e();
gv_ = robot_->getGeneralizedVelocity().e();
torqueFeedForward_.tail(nJoints_) =
    jointPGain_.tail(nJoints_).cwiseProduct(pTarget_.tail(nJoints_) - gc_.tail(nJoints_)) +
    jointDGain_.tail(nJoints_).cwiseProduct(vTarget_.tail(nJoints_) - gv_.tail(nJoints_));
```

`pTarget_`/`vTarget_` are `trainManager`'s own members, synced from `raibotController` once per
control step via the pre-existing `atAction()` → `robot_->getPdTarget(pTarget_, vTarget_)` call
(this worked unchanged; `setPdTarget()`/`getPdTarget()` are plain state accessors, verified
control-mode-agnostic against the installed raisim headers). Position/velocity are read fresh
every substep, so the computed torque tracks the *live*, evolving state under a target held fixed
for the whole control step.

---

## 2. Two clip layers — action-level (every control step) and substep-level (every substep)

The project has **two independent clips**, not one, doing different jobs at different rates. Both
use the same underlying physics (`robot/Raibo_MOR.hpp`'s `reachableTorqueBounds()`), but only the
action-level one also handles the battery pack's current budget.

### 2a. Action-level clip — `raibotController::advance()`, unconditional

Runs every control step, **regardless of `simulate_motor_specs`** — this is the only place battery
current is ever judged. Operates on the *expected* torque a joint would produce at its current
decision-time position/velocity (not on anything actually applied to the robot yet):

1. **Per-joint new-MOR clip.** For each joint: `rotorVelocity = jointSpeed × reductionRatio`,
   `reachableTorqueBounds(actuator, rotorVelocity, supplyVoltage)` gives the true achievable joint-
   torque interval at this speed and the current supply voltage (`motor_->power().terminalVoltage`,
   clamped to `[0, emf]` — the sagged voltage left over from the end of the *previous* control
   step, same convention the substep clip uses). The raw expected torque
   (`Kp·(pTarget12 − pos) − Kd·vel`) is clamped into that interval.
2. **Battery water-filling**, only if the demand implied by step 1's result actually violates the
   pack's current limits (`demand = Σ(τᵢ·velᵢ + copperLoss(currentᵢ))` outside
   `[demand(currentMin), demand(currentMax)]` at this episode's fixed EMF). Water-fills the clipped
   total demand across **all 12 joints, with no pre-exclusion** — see §3 for why this matters.
3. `pTarget_` is back-solved once, against whatever step 1 or 1+2 ultimately decided each joint's
   torque should be, and that's what `setPdTarget()` stores for `trainManager` to read.

`raibotController` reads the shared `MotorModel` (owned by `trainManager`) through a `const
mor::MotorModel*` pointer, wired once from `Environment.hpp`'s constructor
(`controller_.setMotorModel(manager_.getMotorModel())`, right after `manager_.create()` has
actually constructed it) — mirroring the existing `controller_` pointer `trainManager` already
holds in the opposite direction. `advance()` only ever calls `actuator()`/`powerSource()`/`power()`
on it — read-only, never mutates `trainManager`'s `MotorModel` state.

**`rawDemandTorque_`/`rawDemandSpeed_`** are captured *before* either stage runs — the raw,
pre-any-clip PD-implied demand, unaffected by the clip. This is what `basic_MOR`'s reward reads
(§5) — not the clipped result.

### 2b. Substep-level clip — `trainManager::simulate()`, gated by `simulate_motor_specs`

Runs every physics substep, against the torque that's *actually about to be applied* (computed
fresh each substep from `pTarget_`, which by this point has already been through 2a once for the
whole control step — this substep clip re-checks it as the live state evolves within the step):

```cpp
if (envFlags_["simulate_motor_specs"]) motor_->applyTorqueLimits();  // per-joint clip only
else                                   motor_->evaluateOnly();       // same physics computed, nothing applied
```

**No water-filling here at all** — that was the 2026-08-10 design's mistake, corrected 2026-08-11
(see §4). This is per-joint `reachableTorqueBounds()` only, exactly like 2a's stage 1, just
re-evaluated against live substep state instead of decision-time state.
`MotorModel::applyTorqueLimits()` clips the actually-applied torque in place (via its own
`setGeneralizedForce()` call, `removeExcessTorque()`) and refreshes `motor_->power()` for the next
substep's voltage equation; `evaluateOnly()` does the same power/voltage bookkeeping without
clipping, so the motor model stays live for diagnostics (`basic_MOR`, `debug.py`) even with the
clip disabled. Both branches still pay `evaluateOperatingRegion()`'s full cost regardless — the
flag only gates whether the result is *applied*, not whether it's computed.

---

## 3. Battery water-filling: the algorithm, and why it includes every joint

**The physics.** `motorPower(i) = τ(i)·rotorVelocity + copperLoss(i)` is *exactly* quadratic in
rotor current `i` within each of the torque curve's piecewise segments (linear region, positive/
negative saturation) — even the saturation fit's own `c0+c1·i+c2·i²` stays quadratic once
multiplied through by a fixed velocity. `Raibo_MOR.hpp`'s `motorPowerRange()` (min/max of
`motorPower` over a joint's achievable current interval, via candidate evaluation — both endpoints
plus each segment's own interior vertex, only when it falls inside that segment) and
`solveCurrentForPower()` (the inverse: exact per-segment quadratic-formula root-finding, returning
the smallest-`|i|` root among however many are found — current is the real hardware constraint
everywhere in this model, so using less of it to realize the same power is the principled choice,
not an arbitrary tie-break) are both solved analytically, no numerical search.

**`waterFillPower(desired, range, targetTotal)`** — stateless, general: minimize
`Σ(allocatedᵢ − desiredᵢ)²` subject to `Σ allocatedᵢ = targetTotal` and
`allocatedᵢ ∈ [rangeᵢ.lower, rangeᵢ.upper]`. KKT gives `allocatedᵢ = clamp(desiredᵢ − λ, lower,
upper)` for a single shared `λ`, found by bisection.

**Why no pre-exclusion (corrected 2026-08-11).** The first version of this algorithm excluded any
joint the per-joint clip had already pinned to its own individual ceiling, reasoning that a pinned
joint has "no slack left." That reasoning was wrong: a joint's desired power landing outside its
own achievable range doesn't mean the range itself is exhausted — it still has its *entire*
`[lower, upper]` interval available to be reassigned a *different* value by water-filling. Excluding
it entirely can force a small remaining subset of joints to absorb the *whole* budget adjustment,
producing wildly unrealistic values, even while the excluded joints had real room to help.
Demonstrated concretely: 4 joints pinned at their own ~1239W ceiling, 8 comfortable at ~619W each,
target the pack's 45A discharge limit (~3079W total) — excluding the 4 pinned joints forces the
remaining 8 down to **−234W each** (a swing into regen, from a starting point of +619W). Including
all 12 (no exclusion) hits the same target exactly, with the 4 previously-pinned joints moving down
to ~669W and the 8 others only needing to drop to ~50W each — a far more balanced, physically
sensible result. `MotorModel::applyBatteryWaterFilling()` (the exclusion-based method, substep-level
only) was deleted entirely once this was understood — superseded by `waterFillPower()`, called from
§2a instead.

---

## 4. What was removed, in order

1. **The old-curve action clip** (added 2026-08-06, removed 2026-08-10): `raibotController::
   advance()` used to back-solve `pTarget_` against the *old* flat-80Nm/taper curve
   (`motor::getSaturatedTorqueAtMotorSpeed()`), once per control step, at decision-time state. Once
   the new substep-resolution pipeline existed, this became a real problem: the old curve was still
   shaping the target the new pipeline read, before the new-MOR clip ever ran. Removed; `advance()`
   briefly did zero clipping of its own (see step 2).
2. **The substep-only design** (2026-08-10, corrected 2026-08-11): with the old-curve clip gone,
   the *first* attempt put everything — per-joint new-MOR clip *and* battery water-filling — at
   substep resolution only, in `trainManager::simulate()`, with `advance()` doing no clipping at
   all. This was itself a misunderstanding of the original design intent: battery current was
   supposed to be judged at the *action* level (once per control step, via a real back-solve on
   `pTarget_`), unconditionally, separately from the substep-level per-joint clip. Corrected to the
   two-layer split in §2. `motor::getUpperTorqueBoundAtSpeed()`/`getSaturatedTorqueAtMotorSpeed()`
   (the old curve) are unused anywhere in the live pipeline either way, from step 1 onward —
   confirmed via grep, only historical comments reference them; not deleted, kept for reference.

---

## 5. Reward-side use of new MOR: `basic_MOR`

Also switched 2026-08-10 (`trainManager.hpp`'s `updateReward()`) from the old curve to
`reachableTorqueBounds()` — **this is a soft reward penalty, not a physical clip**:

```cpp
rotorVelocity = spd * reductionRatio;
[rotorLower, rotorUpper] = reachableTorqueBounds(actuator, rotorVelocity, supplyVoltage);
[jointLower, jointUpper] = [rotorLower, rotorUpper] * reductionRatio, intersected with URDF limits;
violation = max(0, tau - jointUpper, jointLower - tau);
raw = 0.1 * violation;   // slope 0.3->0.1 this session
```
`tau`/`spd` come from `controller_->getRawDemandTorque()`/`getRawDemandSpeed()` — the raw,
pre-any-clip decision-time PD-implied demand (§2a), unaffected by either clip stage or their
2026-08-11 correction. `supplyVoltage` uses the same `motor_->power().terminalVoltage` (clamped to
`[0, emf]`) convention as both clip layers.

The old curve's hand-derived driving/braking-quadrant split (flat 80 braking boundary, tapered
driving boundary) is gone entirely — `reachableTorqueBounds()`'s voltage equation already produces
the correct, not-necessarily-symmetric asymmetry on its own, no separate case needed.

**Coefficient**: `basic_MOR`'s cfg coefficient (`-0.7`) is carried over unchanged from the old
curve — not retuned against either the new boundary or the new slope (0.3→0.1).

---

## 6. Battery EMF randomization

`reset_env()` (`trainManager.hpp`) samples this episode's EMF once, fresh every episode:
```cpp
double emf = uniformSamplerUnderCurriculum(77.5, {72.0, 83.0}, curriculums_->operator[]("correction"));
motor_->setPowerSource(mor::PowerSource{emf, batteryResistance_, batteryCurrentMin_, batteryCurrentMax_});
```
Same idiom this project already used for terrain friction (`c_f_`) — starts exactly at 77.5V at
curriculum factor 0, widens toward the full `[72, 83]` range as the `correction` curriculum
advances. `setPowerSource()` also resets `power_.terminalVoltage` back to this fresh EMF (a
"rested battery" at episode start) rather than carrying over whatever voltage sag the previous
episode's last step left behind. `debug.py`'s torque-speed graphs read this same value
(`env.get_motor_emf()`, captured once at episode start) to draw the correct, per-episode new-MOR
reference boundary — see that file's own comments.

---

## Open items, not addressed this session

- `basic_MOR`'s demand source is still decision-time-only (§5) — a real, known gap relative to how
  often the clips themselves now run, not a bug.
- No coefficients (`basic_MOR`'s `-0.7`, or anything else) have been retuned against the generally
  tighter torque/current budget this architecture produces relative to the old curve.
- `battery_current_min`/`battery_current_max` (read into cfg, consumed by §2a's actual enforcement)
  are not consumed by any reward term yet — reserved for future work, same as the reference
  codebase's own (unported) `barrier_battery_reward_coeff`.
- `urdf_velocity_limit` (31.5 rad/s) was left unchanged — considered raising it to let the robot
  genuinely reach higher speeds and see if training could cope with the resulting leg flare, but
  the session's actual decision was to instead strengthen `basic_joint_speed`'s penalty
  (`-2.0 → -4.0`) to more actively discourage high-speed ranges, not to widen the physical range
  itself.
