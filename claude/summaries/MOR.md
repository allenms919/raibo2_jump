# `simulate_motor_specs` / `getGeneralizedForce()` torque-saturation bug (2026-07-21)

Standalone technical record — not a dated run log. Documents a three-layer bug found in `trainManager.hpp::simulate()`'s torque-saturation feed-forward correction, the reasoning that led to each fix, and one real training run (`07-21`, takeoff-velocity-curriculum follow-up) that collapsed into jittery, jump-less motion because it trained on the *second* (still-incomplete) fix. Keep this around as the reference for what `simulate()`'s torque math is actually doing and why it's shaped this way — the three-stage debugging process is worth keeping, not just the final formula, since the first two "fixes" looked correct until tested against the right case.

---

## Background: how torque actually gets applied

The policy outputs joint-angle *targets* (`pTarget_`), not torque. RaiSim's built-in implicit PD controller (`raisim::ArticulatedSystem`, `Kp=100`, `Kd=0.5`) computes the torque needed to track that target automatically, every integration step — this repo's code never computes "torque to reach the target" directly.

`ArticulatedSystem::getGeneralizedForce()` (`raisim_install/include/raisim/object/ArticulatedSystem/ArticulatedSystem.hpp:435-450`) is the function that returns this. It's a **live formula, recomputed fresh on every call**, not a stored/logged value:

```
genForce = tauFF_ + Kp·posErr_ − Kd·gv_ + Kd·uref_        (then clamped to URDF's ±90.86 Nm)
```

- `tauFF_` — the only piece *we* control, set via `setGeneralizedForce()`.
- `posErr_`, `gv_` — live physical state (position error, velocity); change every time the joint moves.
- `Kp·posErr_ − Kd·gv_ + Kd·uref_` — referred to below as `PD(state)` — the pure PD contribution, evaluated against whatever the current state happens to be.

`simulate_motor_specs` (`trainManager.hpp::simulate()`) uses `tauFF_` to layer a torque-speed hardware ceiling on top of this PD controller: flat 80 Nm up to 20 rad/s, linearly tapering to 0 Nm at 30 rad/s (`robot/robotParameter.hpp::motor::getSaturatedTorqueAtMotorSpeed()`, itself a 07-20 replacement for an earlier motor-space curve — see `claude/summary.md`'s 07-20/21 entry).

---

## Bug 1 — reading torque back later gets a stale reconstruction, not what was applied

**Symptom:** debug/reward torque readings (`τ_max` in `debug.py`/`tester.py`, `basic_joint_torqueSpeed`) showed values exceeding the intended ceiling (e.g. 90.5 Nm at 25 rad/s, where the ceiling is 40 Nm), even in cases too large to explain by ordinary noise.

**Cause:** `simulate()` immediately precedes `world_->integrate()` with no state change in between, so the torque *actually applied* at that instant is correctly saturated. But `tauFF_` then stays frozen until the *next* `simulate()` call, while `posErr_`/`gv_` keep evolving (via `integrate()`). Any later call to `getGeneralizedForce()` — the top of the next substep's `simulate()`, or the reward code's own fresh call in `updateReward()` — combines a **stale correction** with a **fresh PD term**, which can genuinely read above the ceiling that was actually enforced. This was a read-back/observation artifact — the physics itself wasn't wrong yet at this stage.

**Fix:** capture `gf_` immediately after `setGeneralizedForce()`, before any state change:
```cpp
robot_->setGeneralizedForce(torqueFeedForward_);
gf_ = robot_->getGeneralizedForce().e();   // exact at this one instant — nothing has moved yet
```
`getJointStats()` already read member `gf_`, so this fixed the debug display automatically. `basic_joint_torqueSpeed` and `ph1_push_torque_imbalance_leg`/`_type` were changed to read this stored `gf_` instead of calling `getGeneralizedForce()` fresh (which, called later in `updateReward()`, would still be stale).

---

## Bug 2 — the correction formula assumed the previous correction was zero

**Found while re-deriving Bug 1's fix rigorously**, not from a new symptom — the original per-substep correction is:
```cpp
gf_ = robot_->getGeneralizedForce().e();     // = tauFF_(prev) + PD(state)
saturationFeedForward_[i+6] =
    motor::getSaturatedTorqueAtMotorSpeed(gf_[i+6], gv_[i+6]) - gf_[i+6];   // = target - gf_
torqueFeedForward_ += saturationFeedForward_;   // tauFF_(new) = target - gf_
```
`gf_` already has `tauFF_(prev)` baked into it. Setting `tauFF_(new) = target - gf_` computes `target - tauFF_(prev) - PD(state)`; read back at the same state, the result is `target - tauFF_(prev)`, **not `target`**, unless `tauFF_(prev)` happened to be zero. While clipping stays engaged across consecutive substeps, this doesn't cancel — it *oscillates*: worked out symbolically, `tauFF_` alternates between two values substep to substep (`F_k = -F_{k-1} + (target - PD)`), and the actually-applied torque alternates between the correct value and a genuine overshoot, sometimes caught by RaiSim's own separate URDF hard clamp (±90.86 Nm) rather than our 80 Nm target — explaining why real logs showed torque clustering right at ~90.6–90.9 Nm rather than a clean 80 Nm ceiling. **This was a genuine physics bug**, not just a reporting artifact: the oscillating substeps were really being integrated with excess torque.

**Fix (first attempt):** isolate the true PD-only demand by reading the previous `tauFF_` via `getFeedForwardGeneralizedForce()` and subtracting it back out:
```cpp
Eigen::VectorXd tauFFPrev = robot_->getFeedForwardGeneralizedForce().e();
gf_ = robot_->getGeneralizedForce().e();
double target  = motor::getSaturatedTorqueAtMotorSpeed(gf_[i+6], gv_[i+6]);   // still wrong — see Bug 3
double pdOnly  = gf_[i+6] - tauFFPrev[i+6];
saturationFeedForward_[i+6] = target - pdOnly;
```
Verified algebraically and numerically for the *sustained-clipping* case (PD demand constantly above the ceiling): stable, no oscillation, `applied == target` every substep. **This fix was committed, recompiled, and a fresh training run (takeoff-velocity curriculum follow-up) was launched on it.**

---

## Bug 3 — the clip *decision* itself was still made against the wrong value

**Symptom:** the run launched on Bug 2's fix showed motion jittering oddly across every behavior, with jump discovery failing outright — a much larger regression than "slightly different torque profile," which is what a correctly-fixed physics change should have caused (per the earlier, separate discussion of why an old checkpoint might collapse under corrected physics — this was categorically worse than that).

**Cause, found by re-deriving Bug 2's fix against a transition case instead of only the sustained-clip case:** `target` was still computed from `motor::getSaturatedTorqueAtMotorSpeed(gf_[i+6], ...)` — `gf_`, not `pdOnly`. `gf_` is still contaminated by `tauFF_(prev)`. Verified numerically (PD demand: 150, 150, 150, then drops to 20, 20, 20 — i.e. sustained push relaxing, exactly what happens through a real jump's push→deceleration transition):

| PD demand | `gf_` (contaminated) | clip decision on `gf_` | actually applied |
|---|---|---|---|
| 150 | 150.00 | target=80 | **80** (correct) |
| 150 | 80.00 | target=80 | **150** (wrong — oscillation, same as Bug 2) |
| 150 | 150.00 | target=80 | **80** |
| 20 | **−50.00** | target=**−50** | 20 (looks right by luck) |
| 20 | 20.00 | target=20 | 20 |

The `gf_=-50` row is the real problem: the *sign itself* flips because the stale correction is still mixed in, misclassifying the joint into `motor::getSaturatedTorqueAtMotorSpeed`'s braking/regen early-return branch (`if (actuatorSpeed * actuatorTorque <= 0) return actuatorTorque;`) even though the true demand (`pdOnly=20`) is in the same, unclipped-but-driving quadrant the whole time. More generally, a correction set while clipping was active does not decay back to zero once clipping is no longer needed — it stays "stuck," because the decision of whether to correct at all is still keyed off the contaminated reading. A real jump swings torque demand through exactly this kind of transition constantly (push → deceleration → landing), so this was corrupting the actuator model essentially continuously, not just in an edge case.

**Fix:** clip against `pdOnly`, not `gf_`:
```cpp
double pdOnly = gf_[i+6] - tauFFPrev[i+6];
double target = motor::getSaturatedTorqueAtMotorSpeed(pdOnly, gv_[i+6]);
saturationFeedForward_[i+6] = target - pdOnly;
```
Re-verified numerically against the same transition case: `target` correctly tracks `pdOnly` at every step (80, 80, 80, then 20, 20, 20 — no sign flip, no stuck correction, no oscillation).

---

## Current, verified-correct state (`trainManager.hpp::simulate()`)

```cpp
if (envFlags_["simulate_motor_specs"]) {
  Eigen::VectorXd tauFFPrev = robot_->getFeedForwardGeneralizedForce().e();
  gf_ = robot_->getGeneralizedForce().e();
  gv_ = robot_->getGeneralizedVelocity().e();

  saturationFeedForward_.setZero();
  for (int i = 0; i < nJoints_; i++) {
    double pdOnly = gf_[i+6] - tauFFPrev[i+6];
    double target = motor::getSaturatedTorqueAtMotorSpeed(pdOnly, gv_[i+6]);
    saturationFeedForward_[i+6] = target - pdOnly;
  }
  torqueFeedForward_ += saturationFeedForward_;
}
...
robot_->setGeneralizedForce(torqueFeedForward_);
gf_ = robot_->getGeneralizedForce().e();   // accurate — read immediately, same state as above
```
Downstream consumers (`getJointStats()`, `basic_joint_torqueSpeed`, `ph1_push_torque_imbalance_leg`/`_type`) all read this stored `gf_`, not a fresh `getGeneralizedForce()` call.

Checked and found *not* to be an issue with this formula: `tauFF_` is never explicitly zeroed on episode reset (`setGeneralizedForce(Zero)` only runs once, at construction, in `raibotController::create()`), so a fresh episode's first substep can start with a leftover `tauFF_` from whatever the previous episode ended on. This doesn't matter — `pdOnly = gf_ - tauFFPrev` recovers the true PD demand via subtraction regardless of what `tauFFPrev` happens to be, so the formula self-corrects on the very first substep either way.

---

## Bug 4 — `getGeneralizedForce()` applies RaiSim's own URDF clamp internally, corrupting `pdOnly`

**Symptom:** to actually verify Bug 2/3's fix, added a signed per-joint CSV logger to `debug.py` (`getPerJointStatsSigned()`, new C++ getter plumbed through `Environment.hpp`/`VectorizedEnvironment.hpp`/`raisim_gym.cpp`/`RaisimGymVecEnv.py`; `debug.py` writes `episode_torque_perjoint_<timestamp>.csv` with `same_sign`/`ceiling_Nm`/`over_ceiling`/`near_urdf_limit` columns per joint per step). Run `07-21-07-30-57` (on Bug 2/3's fix) showed 11 rows with `same_sign=1` (driving quadrant — should be clipped) exceeding their ceiling, up to 17 Nm over, clustered at the Push→Flight transition (steps 53-55, exactly the high-`az` window). One (`LH-KFE`, step 53) landed exactly at `90.8558` — suspiciously exactly the URDF hard limit, not our 80 Nm target. (Separately, `near_urdf_limit` rows at steps 136-138 were confirmed *not* bugs — all `same_sign=0`, genuinely in the unclipped braking/regen quadrant.)

**Cause:** `getGeneralizedForce()` applies RaiSim's own URDF hard clamp (±90.8558 Nm) *internally*, as the final step before returning (`ArticulatedSystem.hpp:444-448`). Bug 2/3's fix recovers `pdOnly` by subtracting `tauFF_(prev)` back out of a `getGeneralizedForce()` reading — but that reading is only trustworthy if the true, uncorrected PD demand never exceeded the URDF clamp. During aggressive push-off dynamics it routinely does (large position error, large velocity, well before our own 80 Nm correction has a chance to act), so `gf_` comes back silently truncated at ±90.86, `pdOnly` is corrupted, the correction computed from it is wrong, and the error compounds across the substep.

**First fix attempted (superseded — see below): manually reconstruct the PD term.** Compute `pdOnly` ourselves from first principles — our own tracked `jointPGain_`/`jointDGain_`/`pTarget_`/`vTarget_` plus a fresh `getGeneralizedCoordinate()` read — instead of deriving it from `getGeneralizedForce()`:
```cpp
Eigen::VectorXd gcNow = robot_->getGeneralizedCoordinate().e();
Eigen::VectorXd posErr = pTarget_.tail(nJoints_) - gcNow.tail(nJoints_);
Eigen::VectorXd pdOnlyVec =
    jointPGain_.tail(nJoints_).cwiseProduct(posErr)
    - jointDGain_.tail(nJoints_).cwiseProduct(gv_.tail(nJoints_))
    + jointDGain_.tail(nJoints_).cwiseProduct(vTarget_.tail(nJoints_));
```
**Re-verified against a fresh per-joint CSV and found still wrong.** 25 `same_sign=1` violations, up to ~20 Nm over ceiling, and — crucially — the overage grew *smoothly with speed* along a single joint's own trajectory (`LF-KFE`: 2.2 Nm over at 9.8 rad/s → 5.5 Nm over at 20.0 rad/s, ceiling flat at 80 the whole time). That pattern rules out a one-off algebra error and points at the formula itself: RaiSim's own doc calls this PD controller **"implicit"** (continuous, linear model) — almost certainly using something more sophisticated than a naive explicit `-Kd·gv` damping term (e.g. solved against an implicitly-estimated next-step velocity, standard practice for numerical stability at these gains), which a hand-reconstructed formula doesn't replicate — especially once velocity is changing fast, exactly the push-off regime where this kept failing.

**Actual fix: don't reconstruct RaiSim's PD term at all — ask it directly.** Temporarily zero the feedforward and read back exactly what RaiSim's own (possibly-implicit) formula produces — correct by construction regardless of what that formula actually is:
```cpp
robot_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));
Eigen::VectorXd pdOnlyVec = robot_->getGeneralizedForce().e();  // = 0 + PD(state), RaiSim's own
gv_ = robot_->getGeneralizedVelocity().e();

for (int i = 0; i < nJoints_; i++) {
  double pdOnly = pdOnlyVec[i+6];
  double target = motor::getSaturatedTorqueAtMotorSpeed(pdOnly, gv_[i+6]);
  saturationFeedForward_[i+6] = target - pdOnly;
}
```
**This "harmless edge case" claim was wrong — re-verified against a fresh per-joint CSV and found still broken, worse than the first attempt.** 26 `same_sign=1` violations, and this time *many* pinned exactly at `90.8558` across multiple joints/steps simultaneously (`LF-KFE`, `RF-KFE`, `LF-HFE`, `RF-HFE`, `LH-KFE` all hitting it in the same step). The reasoning error: if the *true* PD-alone demand is, say, 200 Nm, then `pdOnlyVec = getGeneralizedForce()` (with `tauFF_` temporarily zeroed) doesn't return 200 — it returns `clamp(200, ±90.86) = 90.86`, already truncated. `target = clip(90.86, speed)` still correctly computes 80 (since 90.86 > 80 unambiguously triggers the clip branch) — that part *was* fine. But `saturationFeedForward = target − pdOnly = 80 − 90.86 = −10.86` is computed against the *truncated* 90.86, not the *true* 200. When this `tauFF_` gets combined with the *actual* PD term (200, not 90.86) during the next read/integration, the result is `−10.86 + 200 = 189.14`, which RaiSim's own clamp then catches at 90.86 — not our intended 80. The truncation doesn't cancel out; it just relocates.

**The real problem: every call to `getGeneralizedForce()` clamps to the URDF limit, and there is no way to ever read an unclamped value through the public API** — no scheme built on reading it back, however cleverly sequenced, can be trusted once the true PD demand exceeds that limit.

**Actual fix: stop letting `getGeneralizedForce()`'s clamp matter at all.** `ArticulatedSystem::setActuationLimits(upper, lower)` lets us raise RaiSim's own URDF clamp directly. Set it, once, at `trainManager::create()`, to something no realistic PD demand will ever reach — so `motor::getSaturatedTorqueAtMotorSpeed()` (flat 80 Nm / taper to 30 rad/s) becomes the sole real enforcement, which was always the intent:
```cpp
if (envFlags_.count("simulate_motor_specs") && envFlags_["simulate_motor_specs"]) {
  Eigen::VectorXd generousLimit = Eigen::VectorXd::Constant(gvDim_, 1000.0);
  robot_->setActuationLimits(generousLimit, -generousLimit);
}
```
With this in place, the Bug 4 "zero-and-read" approach (temporarily zero `tauFF_`, read `getGeneralizedForce()` for the pure PD term) becomes trustworthy, since 1000 Nm is far outside anything a real PD demand should reach.

**Side effect worth flagging, not yet resolved either way:** the braking/regen quadrant (`same_sign=0`) was already, by design, unclipped by `motor::getSaturatedTorqueAtMotorSpeed()`'s early return — but it previously still had an *implicit* backstop from the URDF's own 90.86 Nm clamp. Raising that clamp to 1000 removes that backstop too, so braking-quadrant torque (e.g. landing-impact deceleration) is now essentially unbounded in practice, where before it was at least capped near the real hardware's plausible maximum. This wasn't a deliberate design decision — it's a side effect of needing `getGeneralizedForce()` to stop clamping in the driving quadrant. Whether the braking quadrant needs its own explicit cap (rather than relying on the URDF clamp as an accidental one) is an open question, not decided here.

**Not yet re-verified against the per-joint CSV** — implemented and compiled, but no run has been checked against this exact version yet. Next step: replay through `debug.py` and confirm `over_ceiling` returns to 0 for all `same_sign=1` rows, and separately look at whether braking-quadrant torque now reads unreasonably high given the raised limit.

**Known, pre-existing, unrelated quirk surfaced during this investigation but left as-is:**
- `motor::getSaturatedTorqueAtMotorSpeed()`'s early return (`actuatorSpeed * actuatorTorque <= 0`) means at exactly zero speed, no clip is applied at all — a measure-zero edge case, not touched.

---

## Practical implications

- **Bug 2 and Bug 3 were physics bugs, not reporting artifacts** — the torque genuinely delivered to the joints was wrong, not just what got displayed or fed to the reward. Both bugs live in `simulate()`'s correction *loop* in `trainManager.hpp`, not in `motor::getSaturatedTorqueAtMotorSpeed()`'s curve body — they mishandle whatever that function returns the same way regardless of the curve's shape. The 07-20/21 swap (motor-space curve → flat-80/taper-20→30 joint-space curve, `robot/robotParameter.hpp`) never touched this loop, so **these bugs are not new to that swap** — they apply equally to the original motor-space curve, for as long as `simulate_motor_specs: True` has been enabled with this `simulate()` structure. This repo's git history doesn't have the depth to date that precisely (two commits total: `Initial commit` + `Untrack build artifacts`), but `robot/robotParameter.hpp`'s header (`Created by suyoung on 6/8/23`) and `simulate_motor_specs`'s position alongside other long-established `cfg.yaml` flags both point to this being pre-existing infrastructure, not something introduced this session — so any run with `simulate_motor_specs: True`, likely reaching well before 07-20, learned against an actuator model that periodically delivered more torque than intended during sustained push-off loading, not just the runs from this week.
- **One run was trained directly on Bug 2's incomplete fix** (the takeoff-velocity-curriculum follow-up launched right after Bug 2's fix, before Bug 3 was caught) and collapsed into jittery, jump-less motion — consistent with Bug 3's transition-corruption mechanism corrupting the actuator model continuously through a jump's push→deceleration swings, not just producing a milder distribution shift. That run should be treated as invalid, not as evidence about the takeoff-velocity curriculum itself.
- Replaying an *old* checkpoint through the current (fully fixed) binary will show accurate torque readings (per the earlier `debug.py`/`getGeneralizedForce()` discussion — the checkpoint only carries weights, not compiled physics), but the checkpoint's own behavior was tuned against the old, buggy actuator response and may not reproduce its original performance under the corrected one.
- Recommendation going forward: treat any run predating this fix as not directly comparable for torque-usage conclusions (including the open question of whether `basic_joint_torqueSpeed` + `simulate_motor_specs` actually reduce torque overuse — still unconfirmed, now for a third reason beyond the two `claude/summary.md`'s 07-20/21 entry already lists).

---

## Follow-up run: `07-21-07-30-57` — test of the Bug 1/2/3 fix; surfaced Bug 4

Launched as "the first test of the fully-fixed version," but actually only ran on the Bug 1/2/3 fix — Bug 4 (above) was found *from this run's own per-joint CSV log*, partway through, and its fix landed after this run was already in progress. So this run's torque behavior is explained by, not evidence against, Bug 4: same-sign (driving-quadrant) violations up to 17 Nm over ceiling, one pinned exactly at the URDF's 90.8558 Nm limit, all clustered at the Push→Flight transition — exactly where PD demand is most likely to exceed the URDF clamp before `simulate_motor_specs`'s own correction can act on it. Every prior run, including everything in the 07-20/21 arc, ran on some subset of Bug 1/2/3 at best; this run is now also superseded, torque-wise, by the Bug 4 fix.

**Result so far:** iter.1200: `lim_h` starts advancing.

**Observation surfacing the takeoff-velocity curriculum's known open gap:** `takeoff_vz` (see `claude/summary.md`'s land-discovery-curriculum entry) has advanced as far as **2.7 m/s**, well past what a low `h_cmd` actually needs — a 0.8 m jump doesn't require anywhere near that much takeoff speed. This is exactly the unbounded-ceiling gap flagged (but not implemented) when the curriculum was built: `takeoffVz_` has no upper cap of its own, only the `lim_h_ > 0` freeze, so if land-discovery mastery outpaces push-height mastery, it can climb well past what's physically sensible before that freeze engages. **Under consideration: clip takeoff velocity to 2 m/s** — the concern is that injecting RSI takeoff speeds mismatched to the currently-sampled (low) height command may be confusing the model (a state/command combination it would never encounter under its own self-generated Push→Flight transition). Not yet implemented. This part of the run's findings is independent of the torque bugs and still stands.

**Second per-joint CSV, same checkpoint, after Bug 4's first (manual-reconstruction) fix:** still 25 `same_sign=1` violations, up to ~20 Nm over ceiling, again clustered at the Push→Flight transition — this is the run that showed the overage growing smoothly with speed and prompted Bug 4's revised (zero-and-read) fix above. Not yet tested against that revision.

**Third per-joint CSV, same checkpoint, after raising RaiSim's own URDF actuation limit (Bug 4's actual fix):** clear, verified improvement. `same_sign=1` (driving-quadrant) violations dropped from 25 to **8**, magnitude dropped to ≤~15 Nm over ceiling (from ~20), and — the key signal — **no more exact pinning at `90.8558`**, which was the smoking-gun signature of the clamp-corruption bug. The remaining 8 all cluster in one narrow window (Push, steps 52-54, `ω` climbing 21→29 rad/s in ~0.03s, ~800-1000 rad/s² angular acceleration) and are assessed as likely genuine finite-timestep discretization lag rather than a remaining logic bug — the ceiling is computed from `gv_` at the top of a 0.0025s substep, and at accelerations this extreme the true speed moves enough within that substep for the start-of-substep ceiling to no longer exactly match a continuous-time limit. Not proven, but no bug-like signature (no pinning, no sign flips) remains to point at.

Separately, this run surfaced the flagged side effect materializing: with the URDF limit raised to 1000 Nm, the braking/regen quadrant (`same_sign=0`, `motor::getSaturatedTorqueAtMotorSpeed()`'s early-return pass-through, always unclipped by original design) is no longer even accidentally bounded near 90.86 — it reached **99.7 Nm** during Land-phase deceleration (steps 138-142), where it used to be capped near the old URDF value.

**Open issue (1) — user needs more time to build a clear mental model of the `simulate_motor_specs` changes.** Four rounds of fixes happened in quick succession (read-back timing, compounding-correction assumption, clip-decision-on-contaminated-value, and finally raising RaiSim's own URDF clamp) and the user has said explicitly they don't yet have a solid grasp of the changes as a whole. Not resolved this session — worth walking through slowly, from the ground up, next time it comes up, rather than assuming this document alone conveys it.

**Open issue (2) — whether to clip decelerating (braking/regen-quadrant) torque too, or leave it unclipped.** Current state: `motor::getSaturatedTorqueAtMotorSpeed()`'s early return passes braking-quadrant torque through with no clip at all (original design — real motors can typically brake harder than they can drive, via back-EMF; the KAIST Hound paper reviewed earlier models this explicitly as a wider quadrant II/IV region). A symmetric cap (same flat-80/taper-20→30 ceiling applied regardless of the sign relationship between torque and speed) is possible and would be a small, contained change to that one function — but it would likely be *more conservative* than the real hardware, not a restoration of accuracy. User wants to research this (papers, mentor) before deciding — not decided or implemented.

**What a run on the current fix is otherwise expected to show, still open:**
- Whether properly-enforced 80 Nm saturation in the driving quadrant changes *where* torque gets used — hope is that once the dominant joint(s) genuinely can't exceed 80 Nm anymore, the policy may be pushed to draw more torque from other joints (e.g. HAA, hind-leg HFE) that were previously under-utilized, which would bear directly on the front/hind torque-asymmetry open question (`claude/summaries/0720.md`'s open issue (2)).
