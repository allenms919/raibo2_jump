# Raibo2 Jump Training — Running Summary

---

## Pre-history (2026-03-25 through 2026-04-06) — Framework establishment, early failures, current V3 design

The first run where the robot actually jumped and landed was `04-08-00-37-26`. Everything below is a condensed record of what was built and learned before that point.

### Framework established (0325–0327)
- 4-phase forward-only FSM (prep/push/flight/land) with `enterPhase()` / `RSFATAL_IF` regression guard.
- Jump phase one-hot (4-dim) appended to actor observation (`obDim_` 45→49); wired through `Environment.hpp` via `setJumpPhase()` / `getJumpPhase()`.
- `atAction()` calls `robot_->getPdTarget()` to sync `pTargetSequence_` — fixes smoothness always being zero.
- `done_success` / `done_fall` at coeff `1e-4` (not 0.0) so they appear in wandb.
- All reward terms named `ph{N}_*` / `basic_*`.

### V2: 5-phase design (0330) — abandoned
- Added explicit crouch phase. Produced three bugs: (1) crouch reward not gated on foot contact → free-fall exploit, (2) asymmetric terminal penalties → cheap Ph1 entry then fall, (3) Ph1→2 threshold unreachable early in training.
- Key lesson: **terminal penalties must be flat (−10) across all phases** — asymmetry creates phase-entry incentives.

### debug.py (0404)
- Created single-env visualizer (`train/debug.py`). Uses `phX_active` reward indicators (coeff `1e-4`) for phase detection. Bug: used source cfg not checkpoint cfg (fixed 0426).

### Major bugs diagnosed (0405)
- **Kernel suppression failure:** Exponential torque/speed formulas at operating range were ~4000× weaker than squared-norm → twitching not suppressed. Penalty magnitudes must be calibrated against positive rewards.
- **Curriculum clock failure:** Single `correction` curriculum reached ~57% strength by iter 200 → large smoothness penalty during first push attempt → kernel collapse → zero gradient → policy couldn't learn push. Fix: dedicated `near_zero_start` curriculum for smoothness (implemented 0419).

### V3: Current 4-phase design established (0406)
- Reverted to 4-phase (prep/push/flight/land). Ph1→2 transition: ≤1 foot in contact (retained from V2).
- HFE dead zone [20°, 60°], KFE dead zone [−120°, −40°], exponential torque/speed risk formulas.
- `cmd_angular: 1.5>>1.5` active in jump mode — provides nonzero `positiveSum` across all phases (required for multiplicative kernel gradients on negative-only phases).
- `ph2_flight_increment` tracks per-step peak height progress (not one-time).
- Jump not yet found at this point due to penalty miscalibration.

---

## 2026-04-07 — Coefficient analysis and bifurcation diagnosis

### What was attempted
Analyzed per-phase reward logs from behavior.md to understand jump-height progression and the iter.400→500 regression cliff.

### What was changed
- No code changes. Manual cfg.yaml tuning by user.
- Proposals discussed: `ph1_push_vertical_vel: 8>>4`, `ph2_flight_ascend/descend: 20>>10`, `ph2_flight_increment: 400>>200`.

### Outcome
Key finding: iter.300–400 locked into "big jump" mode (1.3 m peak, 47% ascent). Between iter.400→500, sharp mode switch to "small hop" — bifurcation, not gradual degradation. Decreasing push curriculum removes incentive faster than policy can improve. First proposal (`6>>4` push) failed: smaller start delayed jump discovery. Second proposal (`8>>4`) being tested.

### Open issues from this session
- Whether `8>>4` start is high enough for early jump discovery while maintaining late-training incentive.

---

## 2026-04-09 — Jump confirmed; backflip exploit; velocity cap and orientation factors

### What was attempted
Jump + landing confirmed with `8>>4` push. Diagnosed excessive jump height (>1.8 m) and backflip behavior. Tested orientation gating on push reward.

### What was changed
- `trainManager.hpp`: `ph1_push_vertical_vel` progressed through 5 versions: piecewise (0.1× above 3 m/s) → hard clamp at 3 m/s → strict orientation (exp(−45.6)) → loose orientation (exp(−5.17)) → **no orientation factor** (current). Final form: `vz_clamped = min(max(0, vz), 3.0); rewards_->record("ph1_push_vertical_vel", vz_clamped)`.

### Outcome
Jump and landing working. Orientation factors caused reward sparsity — too sparse at 10° threshold, still fails at 30°. Removing orientation factor allowed earlier jump discovery. Reward cap ≠ velocity cap: robot still jumped higher than 3 m/s target despite clamped reward.

### Open issues from this session
- Jump height still excessive. Penalty-based approach (torque/velocity/joint position) identified as correct path forward rather than reducing positive incentives.

---

## 2026-04-13 — vert_vel split into low/high domains; pitch penalty added

### What was attempted
Redesigned push reward into exclusive-domain split to control jump height without removing motivation to jump.

### What was changed
- `trainManager.hpp`: `ph1_push_vertical_vel` (single clamped) split into:
  - `ph1_push_vert_vel_low`: active only when vz ≤ 3 m/s, raw = vz
  - `ph1_push_vert_vel_high`: active only when vz > 3 m/s, raw = 3.0 (constant)
  Two domains are exclusive (low gives 0 when vz > 3, high gives 0 when vz ≤ 3).
  Bug fixed during implementation: initial version gave 3.0 for low when vz > 3 (used min instead of conditional).
- Added `ph1_push_pitch_penalty`: dead-zone quadratic on body tilt angle, threshold 5°.
- `cfg.yaml`: `ph1_push_vert_vel_low: 60.0 >> 5.0`, `ph1_push_vert_vel_high: 1.0 >> 0.3`, `ph1_push_pitch_penalty: -1.0 >> -3.0`.

### Outcome
Jump discovered around iter 700 with this split. Jump height ~0.385 m peak CoM gain. Pitch penalty showed zero during push (robot stays upright during push; backflip angular velocity accumulates during push but is only visible in flight). Backflip still occurred stochastically.

### Open issues from this session
- Pitch angle penalty is not the right signal for backflip — need pitch angular velocity penalty during push. (resolved 0419)
- High velocity reward rarely triggered (vz rarely exceeds 3 m/s). Split itself acts as height regulation.

---

## 2026-04-16 — Basic penalty redesign (dead zones, exponential parameters, new prep/push rewards)

### What was attempted
Full redesign of basic penalty functions: sharper torque/speed limits, dead zones for HFE/KFE joint positions, added prep nominal pose reward and push orientation reward.

### What was changed
- `trainManager.hpp`:
  - `basic_joint_torque`: new parameters `torque_scale=26.3, torque_alpha=0.00552` (raw=1.0 at 60 Nm, f(60)/f(50)=5×).
  - `basic_haa_joint_pos`: inward weight 2.0 → 3.0.
  - `basic_hfe_joint_pos`: replaced exponential-from-nominal with dead-zone quadratic `[20°, 60°]`. Raw=1.0 at 0° (below) and 90° (above). Mean over 4 legs.
  - `basic_kfe_joint_pos`: replaced with dead-zone quadratic `[-120°, -40°]`. Both sides: range 40°, coeff=1/(40°)². Mean over 4 legs. (Allows deep crouch and push-off extension.)
  - `basic_joint_speed`: redesigned and activated — `vel_scale=9.6, vel_alpha=0.01320` (raw=1.0 at 20 rad/s, f(20)/f(16)=5×).
  - Added `ph1_push_orientation: exp(-46.0 * (1 - base_z_world))`.
  - Added `ph0_prep_nominal_pose: exp(-5.0 * ||q - q_nom||² / nJoints)` — active only in Ph0, reverse curriculum (starts high, decays). Restores nominal standing force after dead zones removed restoring torque.
  - Disabled `ph1_push_pitch_penalty` (replaced by orientation reward).
- `cfg.yaml`: `basic_joint_torque: 0.0 >> -2.0`, `basic_haa: 0.0 >> -3.0`, `basic_hfe: 0.0 >> -3.0`, `basic_kfe: 0.0 >> -3.0`, `basic_joint_speed: 0.0 >> -2.0`, `ph1_push_orientation: 0.5 >> 2.0`, `ph0_prep_nominal_pose: 3.0 >> 0.3` (later tuned), `ph1_push_pitch_penalty: 0.0 >> 0.0`.

### Outcome
Dead zones allow push-off extension without excessive KFE penalty. `ph0_prep_nominal_pose` addresses standing instability. Key finding: nominal pose coefficient must not end too small (0.3 caused late-training standing collapse).

### Open issues from this session
- Shank lies flat on ground during crouch before push-off (KFE approaching or exceeding dead zone lower limit -120°). Known physical issue.
- Optimal `ph0_prep_nominal_pose` start/end coefficients still being tuned.

---

## 2026-04-16 (part 2) — 60° directional jump experiment (one-off, reverted)

### What was attempted
Tested whether projecting velocity onto a 60° direction (xz plane) would produce directional jumping.

### What was changed
- `trainManager.hpp`: Temporarily replaced vertical velocity with `v60 = cos60° × gv_[0] + sin60° × gv_[2]`. Reward terms renamed `ph1_push_60_vel_low/high`. **Reverted after experiment.**
- `cfg.yaml`: Temporary name changes, reverted.

### Outcome
Robot jumped and landed at ~60° around iter 700. Projection-only reward does not strictly enforce direction (a robot jumping at higher speed in a different direction can achieve the same reward). Reverted to vertical jump.

### Open issues from this session
- Projection-only reward insufficient for strict directionality. Options: perpendicular velocity penalty, soft gate `v_proj × exp(-k × v_perp²)`, hard cone gate. Future work.
- Long-term plan: `jump_effort` + `jump_angle` command conditioning via curriculum. Stage 1 (current): reliable vertical jump. Stage 2: expand command distribution.

---

## 2026-04-18 — Joint penalty v3/v4, prep diagnosis, ph3 nominal pose, angular velocity penalties

### What was attempted
Two more iterations on torque/speed penalty parameters, diagnosed prep local optimum vs. push exploration tradeoff across ~15 experimental runs, added push angular velocity penalties.

### What was changed
- `trainManager.hpp`:
  - v3 penalties: `torque_scale=32.7, torque_alpha=0.0357`; `vel_scale=12.2, vel_alpha=0.0730` (raw=0.333 at 50 Nm / 16 rad/s — steeper above design point).
  - v4 penalties: added per-joint `std::min(10.0, ...)` clip before averaging. Max raw value = 10.0 per joint.
  - `ph3_land_nominal_pose`: changed from quadratic penalty to same exponential reward as `ph0_prep_nominal_pose`.
  - **Replaced** `ph1_push_pitch_penalty` (angle-based) with `ph1_push_pitch_vel` (raw = ω_pitch²) and `ph1_push_roll_vel` (raw = ω_roll²).
- `cfg.yaml`: `ph1_push_pitch_vel: -10.0 >> -5.0`, `ph1_push_roll_vel: -10.0 >> -5.0` (later tuned to 0.0 >> 0.0 pending further testing). `ph3_land_nominal_pose: 2.0 >> 2.0`.

### Outcome
v3 penalties too steep — same 150>>5 setting that produced a jump with v2 failed with v3. v4 (clipped) restores jump discovery. Key insight: jump discovery is stochastic — same settings can produce or miss a jump. Promising settings should be run ≥2–3 times. Nominal pose sweet spot: `≥5.0>>1.0` allows fast standing convergence; ending at 1.0 (not 0.3) prevents late-stage instability.

### Open issues from this session
- Prep local optimum tension: nominal pose large enough for fast convergence also deepens the well. Separate per-reward curriculum rates needed. (addressed 0419)
- Angular velocity penalty coefficients `-10.0 >> -5.0` may suppress push exploration too much.

---

## 2026-04-19 — Stand/near_zero_start curricula, smoothness analysis, push angular velocity penalties

### What was attempted
Added dedicated curriculum rates per reward type: `stand` for nominal pose (fast convergence), `near_zero_start` for smoothness (starts near zero to avoid kernel collapse during push exploration).

### What was changed
- `cfg.yaml`:
  - `stand: [0, 0.1, 0.9732]` (~99% by iter 200) added to curriculum section.
  - `near_zero_start: [0, 0.001, 0.993]` added.
  - `ph0_prep_nominal_pose: 2.0 >> 1.0` wired to `stand` in `curriculumUpdate()`.
  - `basic_smoothness: 0.0 >> -1.0` and `basic_smoothness2: 0.0 >> -1.0` wired to `near_zero_start`.
  - `ph1_push_pitch_vel: 0.0 >> 0.0`, `ph1_push_roll_vel: 0.0 >> 0.0` (disabled pending tuning — large values suppressed push).
- `trainManager.hpp`: `curriculumUpdate()` updated for new curriculum wiring.

### Outcome
With `near_zero_start`, robot IS jumping at iter 100–300 even with `100>>5` vert vel low start (confirmed from logs). But robot never enters Phase 3 — legs flail during flight due to HAA/HFE penalties. Backflip originates at push phase (angular velocity accumulation), not flight. Angular velocity penalty not yet well-tuned.

### Open issues from this session
- HAA/HFE penalties during flight cause flailing — may need suspension or flight nominal pose reward.
- `ph1_push_pitch_vel` / `ph1_push_roll_vel` disabled — need value that suppresses backflip without blocking push. (current cfg has 0.0 >> 0.0)
- `vel_explore` curriculum idea (slower decay for vert_vel) discussed but not implemented. (partially addressed 0426 via `push` curriculum)

---

## 2026-04-26 — Push curriculum, debug.py cfg-mismatch fix, 1000>>5 experiment

### What was attempted
Added `push` curriculum specifically for vert_vel rewards (faster convergence than `correction`), fixed debug.py to always use checkpoint cfg, and ran experiments with `1000>>5` start coefficient.

### What was changed
- `cfg.yaml`: `push: [0, 0.1, 0.9820]` (~99% by iter 300) added. Various coefficients tested for 'ph1_push_vert_vel_low'.
- `trainManager.hpp`: `curriculumUpdate()` updated to wire vert_vel rewards to `push` curriculum.
- `train/debug.py`: Fixed to always use `weight_dir/cfg.yaml` (not source cfg) for environment construction. Added `-p` flag for direct port specification (port resolution order: `-p` → `-c` cfg → saved cfg).

### Outcome
Due to a **forgotten recompile**, the first experimental run (`04-26-02-36-16`) used the old compiled binary — vert_vel was still on `correction` curriculum. Despite this, robot DID jump (vert_vel_low dropped to zero around iter 200, meaning vz exceeded 3 m/s → vert_vel_high took over). This effectively tested `300>>1` with `correction` curriculum.
04-26-02-58-12: properly recompiled. The robot doesn't jump for '300>>5' with push curriculum.
04-26-03-07-11: Also properly recompiled. The robot doesn't jump for '1000>>5' with push curriculum.
A push curriculum that reaches 100% by iter.200 doesn't work even for extremely large starting coefficients.

### Open issues from this session
- Properly-compiled `1000>>5` with `push` curriculum did not work. 'push' curriculum that reaches goal quickly fails to make jump pattern, even for large starting coefficient.
- `ph1_push_pitch_vel` and `ph1_push_roll_vel` currently `0.0 >> 0.0` — re-enable if backflip reappears.
- Shank contact with ground during crouch: `basic_kfe_joint_pos` dead zone lower limit or shank contact penalty needs investigation.

---

## COMPACTED HISTORY (2026-04-07 through 2026-04-28)

### 04-07: Bifurcation analysis (pre-jump)
Analyzed reward logs from a run that found large jumps (~1.3 m peak at iter 300–400) but then collapsed to small hops at iter 400–500. Root cause: push curriculum decaying incentive faster than the policy could consolidate. Smaller start (`6>>4`) delayed discovery; `8>>4` proposed as next test.

### 04-09: First confirmed jump and landing (`04-08-00-37-26`)
`8>>4` vert_vel (single term, clamped at 3 m/s) produced the first run where the robot jumped and landed. Jump height was excessive (>1.8 m); backflip occurred. Tested orientation gating on push reward (exp(−45.6) and exp(−5.17)) — both caused reward sparsity and blocked discovery. Removed orientation factor entirely. Conclusion: height control via penalties is better than gating positive rewards.

### 04-13: vert_vel split into low/high exclusive domains
Single clamped vert_vel replaced with two exclusive terms:
- `ph1_push_vert_vel_low`: raw = vz when vz ≤ 3 m/s, else 0
- `ph1_push_vert_vel_high`: raw = 3.0 when vz > 3 m/s, else 0

`cfg.yaml`: `low: 60>>5`, `high: 1>>0.3`. Added `ph1_push_pitch_penalty` (dead-zone quadratic on tilt angle, 5° threshold) — but pitch angle is wrong signal since backflip angular velocity accumulates during push and is only visible in flight.

### 04-16: Dead zones, ph0 nominal pose, push orientation
- HFE dead zone [20°, 60°]; KFE dead zone [−120°, −40°] — allows deep crouch and full push-off extension without penalizing useful range.
- `ph0_prep_nominal_pose`: exponential reward `exp(-5 * ||q-q_nom||²/nJoints)`, wired to `stand` curriculum (decays from start to end). Addresses standing instability after dead zones removed restoring force toward nominal. Ending value must be ≥1.0 — ending at 0.3 caused late-training standing collapse.
- `ph1_push_orientation`: `exp(-46 * (1 - base_z_world))`, curriculum `correction`.
- Pitch angle penalty disabled (superseded by orientation reward).

### 04-16 (part 2): 60° directional jump experiment (reverted)
Replaced vz with `v_proj = cos60° × vx + sin60° × vz`. Robot jumped at ~60° by iter 700. Projection-only reward is insufficient for strict directionality (higher speed in wrong direction can match reward). Reverted to vertical jump. Future direction: perpendicular velocity penalty or soft cone gate.

### 04-18: Penalty v3/v4, angular velocity penalties, stochasticity confirmed
- v3 penalties (steeper exponential params) failed — same 150>>5 that worked with v2 no longer found a jump.
- v4: added per-joint clip at 10 before averaging → restores jump discovery.
- `ph3_land_nominal_pose` changed from quadratic penalty to exponential reward (same form as ph0).
- `ph1_push_pitch_vel` and `ph1_push_roll_vel` added (raw = ω²); at coefficients `−10>>−5` they suppressed push entirely → set to `0>>0`.
- **Key insight confirmed:** jump discovery is stochastic — identical settings can succeed or fail across seeds.

### 04-19: Stand / near_zero_start curricula
- `stand: [0, 0.1, 0.9732]` (~99% by iter 200) — for ph0_prep_nominal_pose.
- `near_zero_start: [0, 0.001, 0.993]` — for smoothness/smoothness2; keeps penalties near zero during early push exploration to avoid kernel collapse.
- With near_zero_start, robot found jump at iter 100–300 even with `100>>5` vert_vel_low — but never entered Ph3 due to leg flailing in flight (HAA/HFE penalties active during flight).
- `ph1_push_pitch_vel` / `ph1_push_roll_vel` left at `0>>0`.

### 04-26: push curriculum, debug.py fix, fast-curriculum failure
- `push: [0, 0.1, 0.9820]` (~99% by iter 300) added — dedicated faster curriculum for vert_vel rewards.
- `debug.py` fixed to always load checkpoint cfg (not source cfg).
- **Finding:** fast push curriculum (99% by iter ~200–300) failed for both `300>>5` and `1000>>5` — even a very large start coefficient cannot compensate for the incentive decaying before the policy learns to jump.

### 04-27/28: Basic penalties v5, vert_vel_aligned, flight nominal pose
- **v5 penalties:** unified all four basic penalties (torque, speed, smoothness, smoothness2) under `near_zero_start` curriculum + global `min(15.0, ...)` clip. `smoothness2` corrected to `−0.5`. Run `04-28-03-00-32`: **first v5 success** — jumps and lands, no backflip, Ph3 at iter 600–700.
- **Stochasticity confirmed:** identical baseline (150>>5) failed in a repeat run → near the edge of the discovery basin; single-run conclusions unreliable. `200>>5` found jump but had backflip until ~iter 500.
- **`ph1_push_vert_vel_aligned` added** (`vz_clipped × exp(-5 × (1 - base_z_world))`; `push` curriculum): rewards fast upright push, additive to `vert_vel_low`. Run `04-29-00-56-21` (`low: 200>>5`, `aligned: 200>>5`) — no backflip; Ph3 at iter ~1400; correct standing iter 1800. `ph3_land_foot_contact` disabled — orientation+nominal_pose-only landing produces better recovery posture than foot-contact reward.
- **`ph2_flight_nominal_pose: 2.0 >> 2.0` added** (same `exp(-5 * ||q-q_nom||² / nJoints)` formula; `correction` curriculum) to address flight twitching.
- **Coefficient tuning for aligned-dominant late training:** multiple combinations attempted (`low` floor ~0–1, `aligned` floor 10). `04-29-03-52-49` (`low: 250>>1`, `aligned: 250>>10`) first to find a jump (~iter 300). Still in progress.
- **Open issues:** body height drops to 0.14 m during crouch (shank ground contact; need body height penalty); lateral drift during jump (unknown cause); aligned term's backflip suppression unconfirmed; faster push curriculum (pow=0.9820) untested with v5 penalties.

### 04-29: vert_vel tuning, stochasticity confirmed, issues identified, joint penalty redesign

**Runs:** 6 runs all with `low:500>>0.3`, `aligned:30>>5` (push ver3 curriculum `[0,0.1,0.976]`). 2/6 succeeded (04-29-14-07-39, 04-29-21-17-13). Confirms jump discovery is stochastic at these settings — single-run conclusions unreliable.

**Issues found in 04-29-21-17-13 (full_1400.pt, 1.7 m jump):**
1. **Shank ground contact:** body drops to ~0.14 m at peak crouch; KFE reaches −145° to −147.5° (4–6° from URDF hard stop −151.4°). Plan: body height floor penalty.
2. **HAA inward splay:** HAA goes inward during push/flight; shanks nearly collide. Likely cause: passive inward dynamics from deep-crouch geometry + no lateral stability signal. Plan: support polygon reward.
3. **Excessive height + drift:** 1.7 m peak, lands 0.6 m behind start. Plan: command conditioning on desired height and landing position (Stage 2).

**Joint position penalty redesign (implemented 2026-04-30):**
- **HAA:** dead zone [0°,20°] outward, asymmetric weights → symmetric [−10°,+10°], equal weight, raw=1.0 at ±30°; aggregation sum→mean over 4 legs.
- **KFE:** dead zone [−120°,−40°] → [−100°,−47°]; asymmetric inv2: raw=1.0 at −140° (lower, 40° from edge) and −30° (upper, 17° from edge). Tighter bounds penalize observed crouch depth ~3× harder.
- **Curriculum:** HAA/HFE/KFE moved from `correction` to `near_zero_start` — eliminates large joint-pos penalties during early random-policy flight (correction gave coeff ≈ −0.96 at iter 100 vs near_zero_start −0.098).

**Open issues:**
- Body height penalty not yet implemented.
- Support polygon reward not yet implemented.
- Command conditioning (height, landing position) deferred to Stage 2.

### 04-30: Basic penalties ver6 — best run to date

**What changed (ver6):**
- **KFE dead zone tightened:** [−120°,−40°] → [−100°,−47°]; lower inv2 unchanged (raw=1 at −140°), upper inv2 steeper (raw=1 at −30°, 17° from edge). Penalises observed deep-crouch depth ~3× harder.
- **HAA redesigned:** symmetric dead zone [−10°,+10°], equal weight, raw=1 at ±30°; aggregation sum→mean.
- **near_zero_start initial factor:** 0.1 → 0.01 (all basic + joint-pos penalties now start at ~1% strength instead of ~10%).

**Benchmark run: 04-30-03-02-04** (`low:500>>0.3`, `aligned:30>>5`, push ver3 curriculum):
- Minimum CoM at deep crouch: **0.22 m** (shank no longer contacts ground; previously 0.14 m).
- Peak CoM at flight: **1.27 m** (reasonable; vz briefly exceeds 3 m/s but orientation stays upright).
- Land phase first explored at **iter ~200** — fastest discovery in the project to date.
- Progressive motion improvement from the start: robot discovers small jumps first and grows them, rather than overshooting and correcting.
- Lateral drift: ~0.3 m in y (leftward); unresolved, deferred to Stage 2 command conditioning.

**Open questions:**
- Whether iter-200 land discovery is v6 effect or stochastic luck — need ≥2 more seed runs.
- Lateral drift exists.

---

### 05-01/02: Flight reward analysis, kVzTarget change, prep instability diagnosed

**Theory:** Flight-phase rewards are push-shaping signals — CoM trajectory is ballistically determined at takeoff. Height and vertical velocity rewards are equivalent encodings of v_z0. Discussed ballistic trajectory-based rewards and cleaner flight-entry condition (0-foot contact).

**Code changes:**
- `updateJumpPhase`: Ph1→Ph2 transition changed from ≤1-foot to all-feet-airborne (0.02 s gate kept). Confirmed not deterring jump discovery.
- `kVzTarget`: 3.0 → 2.0 for both `vert_vel_low/high` split and `aligned` clip.

**Runs:**
- `05-02-03-21-10`: Starts backflipping, `aligned` reward self-corrects to upright jump. Finds land at iter ~1500. Confirms aligned reward shapes orientation without explicit anti-backflip penalty.
- `05-02-04-44-36` (kVzTarget=2.0): Robot jumps *higher* than before. Flight rewards (ascend, increment) dominate and pull policy toward extreme height regardless of push cap. Confirms: removing push incentive above threshold does not cap jump height.
- `05-02-05-05-37` (aligned zeroed above 2 m/s): Robot loses orientation incentive → side-flip. Aligned reward is necessary even above the velocity target.
- `05-02-05-28-41`: vert_vel_high restored 1>>0.3, aligned clipped at 2 m/s, flight_ascend 50>>5, flight_orientation 2>>2. iter 300: weak jump. iter 500: random exploration. iter 600: aligned low-height jump. iter 900: push local optimum (bouncing without entering flight). Landing not found.

**Prep instability — root cause confirmed:** Comparing full_1400.pt (working) and full_1500.pt (collapsed) logs from `04-29-04-01-47`: between iter 1400 and 1500 the policy reduced crouch depth (`basic_hfe_joint_pos` dropped from −0.103 to −0.011; `ph0_prep_nominal_pose` increased from +0.438 to +0.472). `ph0_prep_nominal_pose` rewards proximity to *standing* pose, creating a gradient that fights against the crouch. Over ~100 iters this gradient won, the push ran from a wrong configuration, and penalties exploded (torque 30×, speed 53× worse). Flight was 6 steps; land never reached.

**Open issues:**
- Prep reward redesign is priority. `ph0_prep_nominal_pose` actively fights the crouch needed for jumping. Need a signal that rewards the crouching posture — options: define a target crouch pose
- Consider renaming prep phase to "crouch."

---

### 05-02: ph0_prep_crouch_pose introduced; kVzTarget tuning

**Code changes:**
- `ph0_prep_nominal_pose` → `ph0_prep_crouch_pose`: target changed from standing pose (`gc_init_`) to designated crouch pose (`gc_crouch_`: HAA=0, HFE=1.36 rad, KFE=−2.0 rad, all legs). Coefficient `2.0>>1.0` → `5.0>>3.0`. `gc_crouch_` defined as a member in `trainManager.hpp`, initialized in `create()`.
- `kVzTarget`: 2.0 → 1.5 (both low/high split and aligned clip), tested in `17-08-50`.

**Runs:**
- `05-02-05-28-41` (kVzTarget=2.0, flight_ascend 50>>5)
- `05-02-06-09-48` (kVzTarget=2.0, flight_ascend 50>>8): vibrating push at nominal around iter 1000, land not found.
- `05-02-16-09-58` (first crouch pose run, kVzTarget=2.0, flight_ascend 50>>8): land found at iter ~1400. Issues: (1) landing position not nominal — Ph3 does not recover to standing; (2) discovery latency ~1400 iters vs. ~200 iters in best prior run `04-30-03-02-04`.
- `05-02-17-08-50` (kVzTarget=1.5, crouch pose): prep local optimum by iter ~300 — policy stays in prep, does not push off.

**Open issues:**
- kVzTarget=1.5 caused prep local optimum.

---

### 05-04/05: ph2_flight_vel_tracking, max_height command, orientation gate

**Code changes:**
- **Obs layout 49→50:** command block expanded to 4-dim `[max_height, vx, vy, yaw]` at `obs[0:4]`; GRU input shifts to `obs[4:46]` (42 dims, unchanged); phase one-hot at `obs[46:50]`. `model.py` CMD_DIM 3→4; PHASE_DIM stays 4.
- **`ph2_flight_vel_tracking`:** `exp(-2*(vz − sqrt(2g*(kMaxHeight_−z)))²)`, ascending only. `cfg.yaml`: `50.0 >> 10.0`, correction curriculum. Replaces uncapped `ph2_flight_ascend` as height controller; `flight_ascend` kept at `50.0 >> 1.0` for discovery.
- **Height command system:** `height_command` block in `cfg.yaml` (fixed/randomize/min/max). `trainManager` reads `kMaxHeight_` from cfg, exposes `getMaxHeight()`; `Environment::updateInputs()` syncs it to `controller_.setMaxHeight()` every reset. Randomization flag wired but not yet active (Stage 2).
- **Orientation gate on flight rewards:** `ph2_flight_vel_tracking`, `ph2_flight_ascend`, `ph2_flight_descend` multiplied by `exp(-17.2*(1−base_z_world))` — gives 0.1 at 30° tilt. Prevents mid-air roll-flip exploit from collecting flight rewards. k=46 was tried first but killed gradient during normal flight noise.
- `kVzTarget` restored to 2.0 in both push blocks.

**Runs:**
- `05-04-16-44-25` (vel_tracking, flight_ascend=0>>0): policy fails to jump — no flight discovery signal.
- `05-04-17-14-29` (flight_ascend=50>>1, max_height=1.27): **first vel_tracking success** — peak exactly 1.27m; tracking mean reward 4.95 confirms correct shaping.
- `05-02-20-03-34` (max_height=0.8, no gate): policy discovers 0.8m jump but exploits mid-air roll-flip; terminates on back until ~iter.1400, then falls into prep local optimum.
- `05-05-03-25-03` (k=46 gate): twitches in flight, jump not found — k=46 too steep.
- `05-05-03-55-17` (k=17.2 gate, ongoing): land found by iter.700 at 0.8m. Promising.

**Outcome:** `05-05-03-55-17` confirmed successful — clean 0.8m vertical jump with no shank contact.

---

### 05-05/06: flight_linear_vel, crouch pose revision, flip terminal condition, CommandCurriculum

> **Retraction (2026-05-09):** All runs in this section used a broken crouch pose that deepened the prep local optimum and prevented Phase 3 discovery. The findings below could not be confirmed independently of that issue and should be treated as unvalidated. The only clear takeaway from this session is that the crouch pose definition is critical — the "new" crouch pose tested here was wrong.

**Code changes:**
- **Flip terminal condition:** `rot_.e()(2,2) < 0` (tilt > 90° in any direction) → fall terminal (−10.0).
- **`CommandCurriculum` (`command_curriculum.hpp`):** replaces `height_command` cfg section. Implements 4-quadrant ellipsoid command space for directional velocity, independent per-axis quality-gated advancement, 5/45/50 bimodal sampling at 80% split point, quality window=4000 episodes, 95% threshold. Design documented in `claude/prompts/0505/command_curriculum.md`. Currently `randomize: false` (fixed command mode for testing).
- **`cfg.yaml`:** `height_command:` → `command:` with `fixed_h/vx/vy`, `h_start`, `xy_start`, quality params.
- **`debug.py`:** per-episode command printed at episode header; obs[0:3] reverse-normalized using `env.mean`/`env.var` to display raw command values.

**Key findings:**
- `flight_linear_vel` at 2>>2 with fixed cmd [0.5, 0.0] is compatible with jumping (`05-05-15-03-04` jumps with near-zero drift).
- `flight_increment` is not necessary — robot still jumps without it (`05-05-16-27-50`).
- Flip terminal confirmed working (`05-05-22-10-07`).
- HAA sway in flight observed — `flight_nominal_pose` increased to 3>>3 to address.
- New crouch pose does lead to jump, but robot seems to deviate to prep local optimum more frequently. `05-05-23-11-21`, `05-06-03-12-19`, `05-06-04-11-27`, `05-06-04-59-13` had various settings, but the real problem could be crouch pose. We go back to original crouch pose at `05-06-11-04-51`.
- Following findings are not certain due to effect of crouch pose. They still need confirmation.
  -> Giving xy command from iter.0 (before vert jump is learned) causes robot to learn forward jumping without landing (`05-05-23-11-21`) — confirms quality-gated curriculum is necessary.
  -> `flight_linear_vel` at 4>>4 appears too dominant: two runs (`05-06-03-12-19`, `05-06-04-11-27`) both fail to land and fall into prep local optimum at iter ~1300. Reducing back to 2>>2 in ongoing run `05-06-04-59-13`.

**Open issues:**
- Finding the appropriate crouch pose (resolved in 05-06 — see below)

---

### 05-06 (cont.) — Crouch pose confirmed; CommandCurriculum bug fixed; lim_h stall identified

**Crouch pose resolved (05-06-11-04-51):**
- Crouch target restored to HFE=1.36 rad, KFE=−2.0 rad (original 05-02 design). Land phase first found at iter.800 vs ~iter.1300 with the broken pose; no prep local optimum collapse. Crouch pose issue considered closed.

**CommandCurriculum bug fixed (05-06-13-47-25, 05-06-14-33-21):**
- Root cause: rollout-boundary `env.reset()` calls at each PPO update injected `jumpDoneReason_=0` false entries into the quality buffer, capping the true-pass rate at ~60–75% even when every complete episode succeeded. Fix: `if (jumpDoneReason_ != 0)` guard in `reset_env()` before `recordEpisodeDone()`.
- 05-06-13-47-25: fix compiled; no jump (stochasticity).
- 05-06-14-33-21: clean jump, no lateral drift, max CoM height 0.71 m. Every debug.py episode visually meets the quality conditions. Fix confirmed working at the motion level.

**Open issue:** `lim_h_` does not advance past h_start=0.7 in 05-06-14-33-21 despite visual success. Need to verify: (1) whether `quality_window_=4000` has been filled given episodes per rollout; (2) whether `jumpDoneReason_==1` (success, not fall) on most episodes; (3) whether `|maxBodyHeightAchieved_ − h_cmd_| < 0.1` is actually satisfied (h_cmd=0.7, peak=0.71 gives 0.01 — should pass, but CoM height vs. height above ground needs checking).

---

### 05-08 — CommandCurriculum shared buffer; timeout detection

**Root cause of lim_h stall identified and fixed:**
- Per-env analysis: each env had its own `CommandCurriculum` with its own `buf_h_`. Each env accumulated ~2 episodes per PPO iteration → needed ~2000 iterations to fill `quality_window=4000`. The buffer was simply never full.
- Fix: made quality buffers and limits `inline static` (shared across all 200 envs). All 200 envs now contribute to a single `buf_h_`. With ~400 episodes per iteration and `quality_window=20000`, the buffer fills in ~50 iterations.
- Thread safety: `buf_mutex_` (static `std::mutex`) added to protect buffer writes in `recordEpisodeDone()`, which is called from OpenMP parallel context.
- `update()` call gate: `curriculumUpdate()` is called 200 times per iteration (once per env). Gate `++update_call_count_ % num_envs_ != 0` ensures limits advance exactly once per iteration.

**XY buffer independence fixed:**
- Previously: `vx_cmd_ > 0` gate meant zero-command episodes never populated `buf_px_`/`buf_nx_` → XY buffers could never fill when `lim_px_=0` (chicken-and-egg). Workaround bootstrapped XY from height quality, coupling all four axes.
- Fix: `>` → `>=` and `<` → `<=`. When `vx_cmd_=0`, both `buf_px_` and `buf_nx_` receive an entry checking `|mean_vx| < thresh` (zero-drift evidence). XY buffers now fill during all-vertical training. Bootstrap in `update()` removed; all five quantities (h, px, nx, py, ny) advance independently from their own buffers.

**Timeout episodes now recorded (`trainManager.hpp`):**
- Previously: episodes that ran to `max_time=6s` had `jumpDoneReason_=0`, indistinguishable from mid-episode rollout cuts. Both silently unrecorded.
- Fix: added `episodeTimer_` (incremented in `afterStep()`) and `max_time_` (read from cfg). In `reset_env()`: if `jumpDoneReason_==0` and `episodeTimer_ >= max_time_ - 0.5*control_dt_`, set `jumpDoneReason_=3` (timeout). Mid-episode cuts have shorter timer and remain at 0 (not recorded). Timeouts push `false` to quality buffer.
- Episode outcome codes: 1=success, 2=fall, 3=timeout, 0=mid-episode cut (not recorded).

**Open issue:** `quality_rate=0.95` may be too strict: pass rate = P(success) × P(height within thresh). If training success rate is ~85–90%, `lim_h_` may never advance even with perfect height tracking. Modified to 0.8 and being tested.

---

### 05-09/10 — Eval-only CommandCurriculum; two local optima observed

**Full CommandCurriculum redesign** (see `claude/summaries/command_curriculum_0509.md` for complete design doc):
- Advancement moved to eval-only (greedy policy). `update()` removed; `clearBuffers()` called before `evaluate()`; `advanceLimits()` called after. Training-rollout contamination fully eliminated.
- Two-gate advance: `eval_success_rate >= success_threshold (0.90)` first, then per-axis `passRate >= quality_rate (0.80)`. Pass rate denominator = total eval episodes.
- Buffers grow freely (no size cap); cleared before each eval so only greedy-policy episodes count.
- `setLimits()` added for debug.py checkpoint restoration.
- `isTerminalState()` in `trainManager.hpp` now includes timeout check (`episodeTimer_ >= max_time_`). Root cause of `eval_total=0` in evaluate(): without this, envs never self-terminated in the evaluate loop which has no Python-level resets.
- `command_limits.csv` written to run directory after each eval. `debug.py` reads it and restores limits matching the checkpoint iteration before the main loop. Missing file → warning + all-zero fallback.
- `eval_every_n`: 100 → 50. `quality_window` removed. `success_threshold: 0.90` added.
- runner.py eval log: each axis on its own line (`h_rate / lim_h`, `px_rate / lim_px`, etc.).

**Training runs:**
- `05-10-00-30-52`: Robot jumps higher than `h_cmd` by 1.1m — flight rewards large enough to incentivize exceeding the command height. Fix: flight_vert_vel end coefficients increased 10 → 15.
- `05-10-04-25-33`: Land local optimum — policy oscillates in Phase 3, never collects success terminal. Per-step Phase 3 rewards over many steps dominate +5 terminal. Decided to ignore (not found reliably enough to prioritize).
- `05-10-05-47-04`: Full-stack test of all redesigned components. lim_h advanced to 0.1 in iter.2150 and 0.2 in iter.2300. Stayed at 0.2 until iter.4950 with h_rate 0.647.

---

### 05-10 — Runner eval ordering, CSV rates, command quantization

**Root cause of lim_h stall in `05-10-05-47-04`:** after lim_h advanced 0.1→0.2 at iter 2300, continuous sampling introduced ~100 novel height commands simultaneously. Policy could not adapt across remaining ~2650 iterations; h_rate stayed at 0.647.

**Code changes (`runner.py`):**
- **Eval block moved to bottom of loop.** `full_N.pt` now saved after iter N's `ppo.update()` — checkpoint number matches the iteration that produced it. Previously, `full_N.pt` was saved before iter N's gradient step (i.e., after N−1 updates).
- **Printed limits now show pre-advancement values.** `pre_stats` read before `advance_curriculum_limits()`; console uses `pre_stats` (limits eval ran at). CSV and wandb use `post_stats` (advanced limits). Example: eval at lim_h=0.1 now prints `h_rate / lim_h: 0.984 / 0.10` not `0.984 / 0.20`.
- **CSV expanded to 11 columns.** Added `h_rate, px_rate, nx_rate, py_rate, ny_rate` alongside limits; all columns from `pre_stats` for a consistent per-eval snapshot. Format: `iteration, lim_h, lim_px, lim_nx, lim_py, lim_ny, h_rate, px_rate, nx_rate, py_rate, ny_rate`.

**Code change (`commandCurriculum.hpp`):**
- **Commands quantized to 2 decimal places.** `std::round(x * 100) / 100` applied to `h_cmd_`, `vx_cmd_`, `vy_cmd_` at end of `sampleCommand()`. Each `advance_delta_h=0.1` step now introduces exactly 10 new height commands instead of ~100. Fixed-command branch unaffected (returns early before rounding).

**Open issues:**
- Whether 10-command granularity is fine enough for the policy to generalize smoothly between steps
- Jumping to higher heights than commands is a real issue. Such manner appears frequently enough, so that we can't ignore it.

---

### 05-11/12 — GRU reset analysis, eval fixes, first CommandCurriculum success, descend_pose

**Root cause of 83.3% eval success rate diagnosed and fixed:**
- evaluate() ran 1200 steps (~6 episodes per env) without resetting ht. With ~200-step episodes, episode 6 started with ht accumulated from 1000 steps — outside the training distribution (training resets ht every 600-step rollout). Episode 6 always failed → 5/6 = 83.3%.
- Fix 1 (`model.py`): reset ht at episode boundaries inside evaluate() by zeroing `ht[:, terminal.astype(bool), :]` after each `env.step()`.
- Fix 2 (`runner.py`): call `env.reset()` before evaluate(). Without this, envs carried mid-training-episode physical state into evaluate(); ht=0 on the first episode clashed with mid-episode robot state → first episode always failed → still 83.3%.

**IMPORTANT — GRU reset during training is wrong and was reverted:**
An intermediate implementation reset `actor.hidden` at episode boundaries during training rollout collection. This was incorrect. The PPO update processes the full 600-step rollout as one sequence with ht=0 at rollout start, carrying ht across episode boundaries. Resetting ht during collection but not during the PPO update mismatches the hidden states used to collect actions vs. those used to recompute log-probabilities — corrupting the gradient. The correct behavior (carry ht within rollout, reset only at rollout boundary via `actor.update()`) is consistent with the PPO update and was restored.

**Command mismatch bug fixed (`Environment.hpp`):**
`reset_cmd()` was called before `reset_env()`. `recordEpisodeDone()` inside `reset_env()` read `h_cmd_` — which had already been overwritten by `sampleCommand()` — and compared peak height against the *next* episode's command. Fixed by swapping order: `reset_env()` first, then `reset_cmd()`.

**Other changes:**
- `command_limits.csv` expanded to 12 columns; `success_rate` added.
- `ph2_flight_nominal_pose` split into `ph2_flight_ascend_pose` (vz ≥ 0, k=5, nominal pose, 2>>2) and `ph2_flight_descend_pose` (vz < 0, k=20, descent pose HAA=0/HFE=0.4/KFE=−0.82 rad, 4>>4). Motivation: no prior signal shaped leg position during descent; robot arrived at ground in arbitrary configuration. Not yet tested.

**Training runs:**
- `05-11-12-44-14`: before fixes; success_rate 0.833, lim_h stuck for 5000 iters.
- `05-11-20-34-48`: runner.py GRU reset reverted but env.reset() not yet added; success_rate still 0.833.
- `05-12-01-17-04`: env.reset() added; push/land too stochastic, no curriculum advancement.
- `05-11-03-36-02`: h_start=0.6, flight_vert_vel=50>>20, land_foot_contact=0.5>>0.5. **First successful CommandCurriculum run.** success_rate ~1.0 at iter 550; lim_h advanced up to 2.3 at iter.4950.

**Open issues:**
- Whether fast land discovery in `05-11-03-36-02` is h_start=0.6 effect or stochastic — needs repeat runs.
- `ph2_flight_descend_pose` implemented but not yet tested.

---

### 05-12/13 — ph2_flight_descend_pose k tuning; suspension landing confirmed

**Diagnosis:** Per-phase reward log showed `ph2_flight_descend_pose = 0.022` at iter 700 with k=20. Back-calculation: robot was ~25° RMS from descent target; at that deviation k=20 gives `exp(-20×0.191) ≈ 0.022` — negligible gradient, cannot shape behavior. Same robot was ~24° from nominal pose, but k=5 gave `exp(-5×0.168) ≈ 0.43` for ascend_pose — healthy gradient. Root cause: k=20 is too steep to provide gradient from the robot's actual operating point.

**Fix:** Changed descend_pose exponential k from 20 → 5 (matching all other pose rewards: ascend_pose, crouch_pose, land_nominal_pose). Coefficient increased from 4>>4 → 10>>10 to maintain sufficient weight relative to flight_vert_vel (50>>20).
Having large descend pose reward motivates the robot to enter land phase as lately as possible. To avoid, this reduced to 3>>3.

**Run `05-13-04-22-11`** (k=5, coeff 10>>10, h_start=0.6): land phase found at iter ~550; `lim_h` advanced to 0.7 at iter ~1000, continued advancing, and **reached 1.7 at end of training** — furthest curriculum advancement to date.

**Key finding:** k=5 is the correct steepness for all pose rewards used as shaping signals. k=20 is only appropriate for a reward meant to be active only once the policy is already near the target (which is not the case here).

**Suspension landing:** Observed in early-to-mid training (robot extends legs during descent to absorb impact). Weakens as training progresses — `ph3_land_nominal_pose` (3>>3) dominates once Ph3 begins, causing robot to snap to standing rather than sustaining the suspension motion. Still visible at high commanded heights. Root cause: no reward bridges descend pose to gradual standing recovery across Ph3.

---

### 05-13 — debug.py tooling (TensorBoard, height input, per-step print); open issues

**debug.py additions (C++ + Python):**
- `getJointStats()`: new C++ method on `trainManager` reading `gf_.tail(nJoints_).cwiseAbs().maxCoeff()` and `gv_.tail(nJoints_).cwiseAbs().maxCoeff()`. Wired through Environment → VectorizedEnvironment → pybind → RaisimGymVecEnv.py. Called after every `env.step()`.
- `setFixedCommand(h, vx, vy)`: new C++ method on `CommandCurriculum` that sets `randomize_=false` and overrides fixed values. Same wiring chain. Used to apply per-episode height overrides from keyboard.
- **TensorBoard:** `SummaryWriter` writes `debug/max_joint_torque_Nm`, `debug/max_joint_speed_rad_s`, `debug/phase` every step with `writer.flush()`. Directory: `runs/debug_iter_{N}/`. Access via SSH port forward on 8082.
- **Height command input:** between episodes, cbreak-mode digit accumulator accepts typed height (e.g. `0.8` + Enter). SPACE skips. Calls `env.set_fixed_command()` before next `env.reset()`.
- **Per-step output:** removed `\r` overwrite — each step prints on its own line. Fixes terminal-width corruption and makes all steps visible.

**Open issues:**
1. **Linear velocity testing:** XY CommandCurriculum limits (`lim_px/nx/py/ny`) have never been exercised. Need to verify policy tracks nonzero velocity commands and XY quality buffers advance correctly.
2. **Crouch reward design:** `ph0_prep_crouch_pose` uses a static target; optimal crouch depth may depend on commanded jump height.

---

### 05-13/14 — ph2_flight_vel redesign; ph3_land_start; first XY curriculum advancement

**Code changes:**
- `ph2_flight_vert_vel` + `ph2_flight_linear_vel` → unified `ph2_flight_vel`: `exp(-2*||v_world − v_req||²) * orient_gate`, world frame, ascending only (vz ≥ 0 gate). `v_req` = ballistic `sqrt(2g*(h_cmd−z))` for vz, `command_[0/1]` for vx/vy. coeff `50>>20`, `correction` curriculum.
- `ph3_land_start: 50` — one-time event reward at flight→land entry (`ph3LandStartPending_` pattern).
- debug.py: h/x/y`<val>`+Enter to set per-axis command override; Space after value = confirm+continue; bare SPACE = random.

**Runs:**
- `05-13-20-15-05`: First flight_vel run (ascending+descending both rewarded). Land at iter ~1300; lim_h→0.5 at iter ~1700. Confirmed height command tracking works.
- `05-13-22-49-27`: Robot drags feet upward/sideways during descent to delay landing and extend Ph2 flight reward. Diagnosed as descending velocity reward creating incentive to stay airborne. Fix: gate flight_vel to vz ≥ 0 only.
- `05-14-00-17-16`: Ascending-only flight_vel + ph3_land_start applied. Land phase not discovered — cause unknown (local optimum or stochastic failure).
- `05-14-01-19-08`: Land discovered. Robot jumps to ~0.8 m despite h_cmd=0.6 m — 0.8 m appears to be a policy fixed point. **First XY curriculum advancement: lim_px→1.3 by iter ~2800**, other axes also advancing. h_rate oscillates ~50% but policy returns to 0.8 m. Stopped at iter.3000 with following results: 0.0000,1.3000,1.1000,1.0000,0.8000 for lim_h,lim_px,lim_nx,lim_py,lim_ny.

**Open issues:**
- Robot systematically exceeds commanded height (0.8 m vs 0.6 m command). Root cause unknown.
- Land phase discovery remains stochastic.
- When repeated termination before enterring land phase, robot moves its feet upwards or sideways, deviating from descend pose, to avoid early termination.
- XY advancement confirmed; actual motion-level tracking of nonzero vx/vy not yet visually verified.

---

### 05-19/20 — Reference motion design; debug.py ref_trajectory and play modes

**Motivation:** Jump discovery is stochastic and shaping rewards are ineffective because the 500>>0.3 `vert_vel_low` reward dominates all other signals. Decision: introduce a temporary reference motion imitation reward to bootstrap Phase 1 discovery, then let the existing reward structure take over.

**Reference motion**
- Reference source: existing RL run already in simulation — no trajectory optimization needed.
- Reference quality: cleanup not required. `near_zero_start` keeps penalties near zero during the same window the reference is active. Only requirement: reference must complete all 4 phases without triggering the fall terminal.

**debug.py changes (implemented):**
- `--mode ref_trajectory`: records the policy's **normalized action vector** (12 floats) per step; writes to `weight_dir/ref_traj_YYYYMMDD_HHMMSS.csv` on each SPACE press (overwrites same file every episode within one session).
- `--mode play --ref <csv>`: loads the CSV and sends each row directly as the action; policy not called. Reproduces original PD targets and thus original torque profile.
- **Key finding:** initial implementation recorded `obs[10:22]` (actual joint positions), which caused play mode to fail completely — robot tilted back and crashed. Root cause: PD torque = Kp×(pTarget − q); during jumping pTarget leads q by a large margin; replaying q as pTarget → near-zero torque. Fix: record the action vector instead. `joint_friction_rand: True` also means friction differs per episode, so play is not perfectly deterministic relative to the original recording.

---

### 05-23/24/25: Reference motion attempts (reverted); domain randomization run

**Reference motion (05-23-23-56-15, 05-24-00-24-50, 05-24-00-36-22):** Implemented `ref_traj_init` exponential reward (`exp(-5*||q-q_ref||²/nJoints)`, coeff `100>>100`, `stand` curriculum) + changed Ph0→1 transition to include `vzPosDuration_ >= 0.1` and `phaseTimer_ >= 0.3`. All three runs failed. Everything reverted to backup `20260523_203241`. Key technical note: `Yaml::Node` has no `HasKey()` — use `!node["key"].IsNone()`.

**DR flag wiring:** `terrain_friction_rand`, `joint_friction_rand`, `simulation_dt_rand`, `simulate_sudden_slip` all wired to `near_zero_start` curriculum (previously applied at full magnitude immediately or via `terrain` curriculum).

**Run 05-25-02-04-42** (`terrain_friction_rand`, `joint_friction_rand`, `simulation_dt_rand`, `simulate_sudden_slip` all True): advanced to `lim_h=1.5` at iter ~2150 — furthest height advancement to date. No HAA flare, no shank contact. But: (1) nonzero yaw drift; (2) abrupt motion overall; (3) `basic_joint_torque` mean = −8 at push (joint friction forces higher torques); (4) from iter ~2150, height commands >1.0 m not tracked — robot jumps ~0.6 m regardless.

**Open issues:** reward and crouch/land phase redesign for smoother motion; height command generalization above 1.0 m; yaw drift; `simulation_dt_rand` foot penetration (tail events from exponential distribution); `joint_friction_rand` tradeoff (probably contributes to improveing posture but inflates torque penalties).

---

### 05-25/26 — Augmented obs space; prep phase removed; crouch initial state

**Motivation:** Pivot toward teacher-student framework. First step: build a teacher with privileged observations (body velocity, body height, foot GRF). Also address prep local optimum.

**Code changes:**
- **Asymmetric obs cleanup:** `asymObsDim_` 4→0. Air time, stance time, height scans removed (locomotion-only or redundant on flat terrain). Critic now sees actor obs only. `updateAsymObservation()` assignment commented out.
- **Actor obs expanded 50→58:** `bodyLinVelWorld_` [50:53], `bodyHeightAboveGround_` [53], `footGRFVertical_` [54:58] added to end of `obDouble_`. GRF computed per foot by summing contact impulses (rotated to world frame via contact frame rotation matrix), dividing by sim dt, averaged over sub-steps. `raibotController.hpp` `obDim_` 50→58; `Environment.hpp` `updateInputs()` pushes new signals from manager to controller.
- **Prep phase removed:** `jumpPhase_` initialised to 1 in `reset_env()`. Phase 0 FSM and reward code kept as dead code. Episode starts directly in push.
- **Crouch pose updated:** HFE 1.36→0.9599 rad (55°), KFE −2.0→−1.9199 rad (−110°), HAA=0. Shallower crouch, better aligned with observed jump mechanics.
- **Reset state changed:** `gc_ = gc_init_` → `gc_ = gc_crouch_`. Each episode starts in crouch pose.
- **`debug.py`:** `_vob_scale_*` indices updated to direct actor obs indices [50,51,53]; flight cmd-tracking reads from actor obs directly.

**Runs:**
- `05-26-04-28-57`: Augmented obs, phase 0 start, nominal reset. **No jump.** GRF signal creates strong association "GRF→0 = fall terminal"; policy suppresses push-off to keep feet loaded.
- `05-26-04-43-24`: Augmented obs, phase 1 start, nominal reset. **No jump.** Crouch does not emerge from push reward alone when starting standing.
- `05-26-06-00-47`: Augmented obs, phase 1 start, **crouch reset**, `simulation_dt_rand: True`. **Jumps.** Starting in crouch pose bypasses the need to discover the crouch, enabling immediate push-off. Also: `quality_threshold_h: 0.1→0.01`, `quality_rate: 0.90→0.80` for slower/cleaner curriculum advancement.

**Open issues:** Whether `simulation_dt_rand` is responsible for HAA flare suppression (confounded with `joint_friction_rand` in prior run);  teacher-student framework (architecture, student loss, training loop) not yet implemented.

---

### 05-27/28 — sim_dt_rand confirmed; 3D GRF; HAA redesign; torque/speed redesign; flight pose split

See `claude/summaries/0527.md` for full detail.

| Run | Change | Outcome |
|---|---|---|
| 05-27-05-09-56 | sim_dt uniform ±0.0005 s | No penetration/stuttering. **1.5 m jump.** HAA flare persists. |
| 05-28-02-01-48 | 3D body-frame GRF, obDim_ 58→66; h_max 1.5→1.2 | **1.2 m jump.** No suspension landing. HAA flare persists. |
| 05-28-04-35-14 | HAA penalty: no dead zone, `2^(|θ|/10°)−1`, inward 2× | **HAA flare gone** (confirmed iter.550, stopped early). |
| 05-28-04-56-20 | Torque/speed penalty: mean→max over 12 joints | Hind shank collision during descent, but land found. **1.2 m advanced.** |
| 05-28-07-38-15 | ph2_flight_pose = ext_norm × sim_factor × f_area | Triple product near zero — negligible gradient. Failed. |
| 05-28-08-30-59 | ph2_flight_pose + ph2_flight_area (separate) | HAA no flare, foot heights aligned, legs extend in descent. **Land-phase avoidance exploit**: robot moves shanks forward to delay Ph3 entry and maximise Ph2 rewards. No land discovery until iter.3800. Stopped. |

**Open issues:** Land-phase avoidance exploit (policy avoids Ph3 entry to stay in Ph2 indefinitely); hind-shank collision during descent; land absorption (ph3_land_nominal_pose snaps to standing, no damping reward).

---

### 06-02/03 — Backup; summary housekeeping; GRU/MLP obs split fix

See `claude/summaries/0602.md` for full detail.

- **Backup:** full repo (excl. `data/`) copied to `~/backup/0602/` via rsync; build-ready.
- **GRU/MLP split corrected:** obs was expanded 50→66 in session 05-28 but `model.py` was not updated. GRU was receiving `ob[4:62]` — incorrectly including phase one-hot and only 8/12 GRF dims. Fix: reordered C++ obs to place phase one-hot at `[4:8]` (after commands), shifting proprioception to `[8:50]`; body/GRF block `[50:66]` unchanged. GRU now receives `ob[8:66]` (58-dim contiguous slice: proprioception + body extras + full GRF). MLP-only: commands `[0:4]` + phase `[4:8]`. Build confirmed clean.

**Open issues:** Land-phase avoidance exploit; land absorption.

---

### 06-24/25 — Code fixes, reward cleanup, HAA shank collision debugging (13 runs)

See `claude/summaries/0624.md` for full code-change detail. This section records the training run results from the Notion debug log.

**Code changes made this session (before runs):**
- `randomizeObservation()` index bug fixed (phase one-hot [4:8] was getting orientation noise + renormalization)
- `ph2_flight_vel` exponent tightened: k=−2 → k=−4
- Removed 10 active and 6 commented-out reward terms; associated state variables cleaned up
- `basic_haa_joint_pos` set to `−3.0 >> −3.0` (always full strength, no warmup)
- Terminal penalty: −10 → −15

**Run results (06-24-16-49-36 through 06-25-00-49-13):**

- **06-24-16-49-36:** kVzTarget=1.0 for low/high split still produces 0.8m jump. `ph1_push_vert_vel_aligned` dominates; low/high terms are near-zero.
- **06-24-17-02-10:** Zeroed `vert_vel_low` and `vert_vel_high` (0>>0) — jump discovery still succeeds. **Confirmed these terms are unnecessary.**
- **06-24-17-17-39/28-37:** Tested aligned clip at kVzTarget=1.0 → 0.9m; kVzTarget=0.5 → 1.0m. Robot overshoots more with smaller clip.
- **06-24-17-48-59:** k=−5, all ph2 rewards except vel zeroed, h_start=0.55. Too sparse — flight vel gives near-zero signal at 0.55m, robot fails to jump.
- **06-24-18-03-57:** k=−3, kVzTarget=1.0 → 0.75m jump with flight twitch.
- **06-24-18-16-50:** k=−4, kVzTarget=0.8, h_start=0.65 → 0.7m jump. Robot lingers in push phase when aligned clips at 0.8m. Reaches peak then twitches and fails.
- **06-24-18-57-33:** h_start=0.70, `ph2_flight_pose/area` re-enabled (2>>2).
- **06-24-19-35-31:** kVzTarget=1.5, h_start=0.80 → jumps well to 0.8m but **hind leg shank intersection** at peak → termination.
- **06-24-20-42-24:** terminal=−15, `ph2_flight_vel` 50>>10, pose+area enabled → front leg shank intersect before iter.1500, then falls into push local optimum.
- **06-24-23-51-04:** `basic_haa_joint_pos` moved to `correction` curriculum, inward weight 20× (was 2×), coeff −3>>−3 → haa shank intersect persists.
- **06-25-00-04-27:** `ph2_flight_vel` fixed at 10>>10 → **HFE kicks backward**, different self-collision type, terminate. Suggests the peak instability is not HAA-specific but a general "random motion at peak" problem.
- **06-25-00-49-13:** Extended `ph2_flight_vel` and `ph2_flight_nominal_pose` (renamed from ascend_pose) to cover full flight (ascending + descending), using `vz_req = sign(vz)*sqrt(2g*(h_cmd−z))`. Disabled pose/area. → iter.300: hind legs collide during ascent, continues to iter.900. iter.1000: push local optimum. Training oscillates, never reaches peak through iter.4950. **Failed.**

**Key findings:**
- `ph1_push_vert_vel_low/high` confirmed redundant; `ph1_push_vert_vel_aligned` alone sufficient.
- Shank collision at peak is not specifically HAA — HFE also kicks randomly. Root cause is absence of stable pose incentive throughout full flight.
- Extending flight rewards to descent (06-25-00-49-13) caused earlier shank collision (now during ascent, not just peak) and push local optimum. The full-flight formulation creates conflicting incentives early in training.

**Open issues:** Shank self-collision at or before peak remains unresolved. Push local optimum re-emerged with extended flight rewards. Need a formulation that (1) prevents random limb motion throughout flight without (2) creating early-training local optima.

---

## 2026-06-29 — Self-collision fix; MLP-only architecture (abandoned); per-episode GRU reset

### Run 1 — Self-collision fix (06-29-17-37-33)
`isSelfCollision()` is broken in this RaiSim build for non-adjacent cross-leg contacts — returns false for LF_SHANK↔RF_THIGH etc. Fix: `contact.getPairObjectIndex() == robot_->getIndexInWorld()`. Self-collision no longer terminates episodes; `basic_self_collision: -5>>-20` provides gradient signal. Debug chain added (`lastTerminalBodyName_` saved at moment of terminal, exposed to Python). Flip terminal changed to reason=4.

Result: land discovery at iter ~700, reached 1.2m at iter ~2250. Shank posture more vertical before push. Landing ~0.12m behind start. Full detail: `claude/prompts/0629_self_collision.md`.

### Run 2–3 — MLP-only architecture (abandoned)
Switched actor to `MLPActorNetwork` with 8-frame history stacking (528-dim input, frames `{0,2,5,10,20,40,60,80}`). Two runs: (1) HAA at `-3>>-3` → HAA dominated at −18181/step flight, mean reward −13400, no jump. (2) HAA at `0>>-3` near_zero_start → still no jump at iter ~400.

Root cause: random MLP policy produces raw HAA ~1275/step in flight at iter 50. Even at near_zero_start coefficient (~-0.117 at iter 50), flight HAA penalty (-1640 total) is 54× the push reward (+30.6). The coefficient would need to be ~-0.002 to equalize — effectively disabled. GRU finds the jump reliably because recurrent memory enables faster within-episode HAA control learning. **MLP-only abandoned; requires RSI or phase-specific HAA gating to overcome this trap.**

### Run 4 — GRU with per-episode hidden state reset (06-29-21-56-58, completed)
Reverted to GRU. Implemented per-episode hidden state reset consistently in both collection (`actor.reset_hidden_for_dones(dones)` after each `ppo.step()`) and PPO update (`forward_with_episode_resets()` step-by-step loop). Also changed `ph1_push_vert_vel_aligned` orientation gate k: 8.20 → 13.0; confirmed to suppress flip motion earlier in training. 5× slowdown (2s→10s/iter) from 600-step Python loop in update pass.

**Results:** iter ~750 land phase first reached (trot behavior); iter ~1950 stable landing learned; iter ~2350 reaches 1.2 m; iter ~3450 reliably tracks 1.2 m. **Regression at iter ~3500+**: policy reduces jump height to avoid `basic_self_collision` penalty (push phase requires ~90 Nm torques → up to −20 penalty/step; policy learns to jump lower instead).

### Open issues (as of 06-29)
- Late-training push regression: `basic_self_collision: -5>>-20` end coefficient too large; ~90 Nm push torques generate up to −20/step, causing policy to prefer low jumps after iter ~3500
- Trot behavior during land-phase learning (policy bounces repeatedly rather than stopping)
- Suspension landing not yet shaped
- Stand / crouch / jump command conditioning not yet implemented (Stage 2)
- Slight yaw rotation at high jump heights
- Random external force interruptions for landing robustness not yet implemented
- RSI not yet implemented

---

## 2026-06-30 — HAA curriculum, vert_vel_aligned k=17.2, land position reward (4 runs)

See `claude/summaries/0630.md` for full detail.

**Changes made this session:**
- `basic_haa_joint_pos` curriculum: `near_zero_start` → `correction` (reaches 99% by ~iter 200 instead of ~iter 400)
- `ph1_push_vert_vel_aligned` k: −13.0 → −17.2 (tighter orientation gate suppresses flip/tumble earlier)
- Added `ph3_land_position: 3.0 >> 3.0`: `exp(−69.3 × d²)` where d = horizontal drift from XY at Ph3 entry; raw=1.0 at d=0, 0.5 at d=0.1 m
- Disabled `ph3_land_orientation` and `ph3_land_foot_contact` (both 0>>0)
- Removed `ph2_flight_pose` and `ph2_flight_area` (were 0>>0; dead code cleanup)
- GRU hidden state: confirmed per-iteration reset is sufficient; reverted from per-episode (5× slowdown, no quality gain)

**Run results:**
- **06-30-16-37-15**: HAA correction + k=17.2 → **iter 150 land discovery (fastest ever)**; trot at iter 450+
- **06-30-17-03-32**: Ph3 foot_contact tripled (0.5→1.5) → iter 300 land; trot persists (foot reward alone insufficient)
- **06-30-17-33-42**: Added `ph3_land_position` → iter 200 land; **trot eliminated, no drift** — position anchor is the correct fix
- **06-30-17-51-04**: Disabled Ph3 orientation + foot_contact → **1.2 m clean jump, no HAA flare, no shank intersection**

**Open issues:**
- Self_collision regression at high iterations not yet retested with new land formulation
- Suspension landing not yet shaped
- Command conditioning (Stage 2), yaw, external force robustness, RSI all pending

---

## 2026-07-03 — RSI Push-phase crouch mixing; ph2_flight_increment; flight/land pose → quadratic penalty

See `claude/summaries/0703_0705.md` for full detail. Session continues the V2 (MLP/RSI) architecture work from 0702.

**Changes made this session:**
- `gc_crouch_` renamed → `gc_push_`; pose redefined with flared HAA (LF/LH +10°, RF/RH −10°, HFE 55°, KFE −110°)
- RSI Push-phase-start episodes now mix poses: 70% standing (`gc_init_`), 30% `gc_push_` — testing whether crouch-start exposure teaches spontaneous crouching in the 70% standing-start episodes
- Added `ph2_flight_increment`: per-step height gain reward, ascent-only (clamped, after an initial symmetric version produced negative mean reward from penalizing descent), active only while `gc_[2] < 2.5` m fixed target
- `ph2_flight_nominal_pose` / `ph3_land_nominal_pose`: exponential reward → quadratic penalty (`||q−q_target||²/nJoints`, coefficients flipped negative); scale is no longer bounded like the exponential form, coefficients not yet retuned
- Several hand-tuning passes on `ph1_push_vert_vel_aligned`, `ph2_flight_vel` (re-enabled/disabled), `ph3_land_orientation` (re-enabled), `basic_haa_joint_pos` (outward weight 1.0→0.5, curriculum correction→near_zero_start)

**Run results (07-04-02-44-19 through 07-05-04-01-10):**
- HAA outward weight 0.5 + near_zero_start → HAA pinned near zero, jump <0.8m, no crouch
- Raising `ph1_push_vert_vel_aligned` alone (100>>50) did not raise jump height (max 0.9m) — bottleneck is elsewhere
- Re-enabling `ph2_flight_vel` with an intentionally excessive `fixed_h=2.5` target still only produced 0.9m — flight-phase reward sparsity is not the limiting factor either
- RSI crouch-mixing run: 1m jump, but no spontaneous crouch in standing-start episodes, and flight/land pose still equals nominal — likely because the policy has never needed to crouch to reach its current (low) height, not necessarily a failure of the RSI transfer idea itself
- With `ph2_flight_vel` disabled, the push vertical-velocity incentive was smaller than the joint-torque cost of producing it, so the policy simply stopped pushing hard and collected orientation/pose reward passively during flight instead

**Open issues:** push-phase torque penalty vs. push incentive balance unresolved (policy will drop push effort if it isn't worth the torque penalty); flight/land nominal-pose reward not yet meaningfully exercised (robot hasn't left nominal pose); RSI crouch-mixing hypothesis untested at a height where crouching would actually help; `ph2_flight_increment` and the two quadratic pose penalties all carry placeholder coefficients needing calibration against each other and against the push/torque terms.

---

## 2026-07-05 — Unified `basic_pose` term replaces per-phase nominal-pose rewards

See `claude/summaries/0703_0705.md` for full detail.

**Changes made this session:**
- `basic_haa_joint_pos` / `basic_hfe_joint_pos` / `basic_kfe_joint_pos` disabled (`0.0 >> 0.0`)
- `ph0_prep_crouch_pose`, `ph2_flight_nominal_pose`, `ph3_land_nominal_pose` retired (commented out in both cfg and code)
- New unified `basic_pose` reward: one quadratic penalty active every step, computed against a phase-specific target (Stand→`gc_init_`, Push→`gc_push_`, Flight→`gc_flight_`, Land→`gc_land_`); `correction` curriculum; `cfg.yaml: 0.0 >> -40.0`
- Design iteration: first tried RMS (`sqrt(squaredNorm/nJoints)`, coeff `-8.0`) to fix the old terms' too-weak small-deviation penalty, then reverted to plain quadratic (coeff scaled to `-40.0` instead) after realizing RMS blunts the fast growth needed to punish extreme deviations — the role the retired HAA/HFE/KFE terms used to serve
- Clarified (no code change): in `debug.py`, the pose Unity shows right after an episode ends is the RSI start pose of the *upcoming* episode, not the terminal pose of the one that just finished — `env.reset()` only fires after the user confirms continuing, and RaisimUnity mirrors world state continuously rather than on explicit render calls

**Run `07-05-15-54-46`** (analysis based on `full_2100.pt`; behavior collapses to no-crouch or crouch-then-early-termination after this point): RSI push-phase mixing (70% stand / 30% crouch) is **confirmed effective** — it does induce spontaneous stand→crouch→push behavior in standing-start episodes, resolving the open question from `07-05-03-09-40`. But the induced motion is extremely abrupt: `τ_max` pins at the 90.9 Nm hard limit for the first ~11 steps of Push. The per-step reward trace shows why it doesn't survive training: strongly negative during the torque-saturated drop into crouch (`basic_pose`+torque penalty), briefly positive during the push itself, then strongly negative again as joint speed peaks near 30 rad/s right as the feet leave the ground — net penalty-dominated end to end, so there's no gradient pressure to smooth the motion, only to abandon it (which happens by iter ~4000). Three behavior patterns observed: (1) stand→no-crouch→push→0.9 m, (2) RSI-crouch-init→push→0.9 m, (3) stand→self-initiated-crouch (~7° HAA flare)→push→1.3 m — only pattern 3 reaches height; counter to expectation, the RSI-provided crouch start (2) never converts into a higher jump despite available HAA leverage. Pattern-3 (1.3 m) episodes never succeed at landing (always crash) — plausibly because that behavior was never reward-rich enough to survive in training long enough to also learn landing from that height.

**Open issues:** `basic_pose`'s coefficient isn't simply "too strong" in the abstract — the specific emergent crouch-and-push motion nets negative because of two saturating penalty spikes (torque-limited drop-in, joint-speed spike at liftoff) around a brief positive push window, so the transition itself likely needs reward shaping (not just a lower coefficient) to survive training. RSI crouch-init still doesn't yield a higher jump despite available HAA leverage; landing from ~1.3 m has never been learned.

---

## 2026-07-06 — debug.py fixes, RSI redesign (gc_takeoff_), pose-penalty restructure, vert_vel squared, prep→stand rename

See `claude/summaries/0706.md` for full detail.

**Changes made this session (see `claude/summaries/0706.md` §1–10 for full detail):**
- Fixed two `debug.py` bugs: (1) timeout auto-reset missed by one step due to floating-point drift against a strict `>=` check; (2) terminal-step phase/joint-stats/contact-info misattribution from `VectorizedEnvironment`'s auto-reset firing inside `env.step()` before Python reads it — fixed via a `last*` snapshot pattern (`lastJumpPhase_`, `lastMaxTorque_/Speed_`, etc.) mirroring the existing `lastJumpDoneReason_`. Also removed `debug.py`'s redundant second `env.reset()`.
- `basic_pose` retired, replaced by `basic_haa_pos`/`basic_hfe_pos`/`basic_kfe_pos` (mean over 4 legs, `0.0>>-3.5` each; HFE/KFE use a dead-zone instead of a fixed target during Push); later given a **10x weight specifically in Stand** to stop the policy pre-loading a crouch in anticipation of the jump command.
- New RSI pose `gc_takeoff_` for Flight-start episodes (HAA 7° flare, HFE 15°, KFE −30°); takeoff velocity settled at `U(2,4)` m/s. Land-start now uses `gc_flight_` with **zero velocity** (final choice, after trying `U(-5,-2)`/`U(-3,-1)`) so it isolates land→stand recovery from impact absorption, which is instead learned via Flight-start episodes falling under real gravity. `jump_command` delay settled at `[0.3, 2.0]`s. `rsi.phase_ratio` settled at `[0.20,0.50,0.20,0.1]`. Push-phase RSI stand/crouch mix `0.7/0.3 → 0.6/0.4`.
- Added **no-jump episodes**: `noJumpEpisode_` sampled once per episode (`jump_command.no_jump_prob`, currently `0.0` pending re-verification) whenever RSI starts in Stand or Land — when true, `jumpCommandDelay_` is pushed past `max_time_` so Stand→Push structurally can't fire; excluded from `CommandCurriculum` bookkeeping.
- `gc_push_`/`gc_flight_`/`gc_land_` HAA flare `10°→7°`; `gc_flight_`/`gc_land_` front-leg HFE `20°→25°`.
- `ph1_push_vert_vel_aligned` squared (`vz_clipped² * exp(...)`); end coefficient walked `8.0→4.0→3.0→4.0` across runs as jump height grew.
- All `ph0_prep_*` renamed to `ph0_stand_*`; orientation unified into `basic_orientation` (four per-phase terms commented out, not deleted). Deleted outright: `nominal_joint_pos`/`haa_joint_pos` locomotion-era comments, dead `haaJointNominalScore_`/`nominalJointPosWeight_`, `basic_pose`, `ph0_prep_crouch_pose`, `ph2_flight_nominal_pose`/`ph3_land_nominal_pose`. Also commented out (not deleted): `basic_smoothness2`, `basic_self_collision`, `ph2_flight_vel`.
- User hand-tuned `cfg.yaml` directly at several points: `basic_orientation → 3.0>>3.0`, `ph0_stand_foot_contact`/`ph3_land_foot_contact` turned on, `jump_command.delay_max → 2.0`.

**Run results (chronological, read from Notion):**
- `07-06-16-58-19`: stand→crouch→push emerges but flips sideways and terminates; `vert_vel_aligned` still rewards the flip, so it persists. Reliable pattern is only stand/crouch→0.8m.
- `07-06-17-54-20`: genuine 1.2–1.3m stand→crouch→jump episodes exist at iter.1000 but pay ~5–7 net-negative push steps from torque saturation; by iter.8200 the policy converges onto a cheap ~0.65–0.75m jump that's reward-positive every step, landing safely from extreme heights only when RSI-injected into Flight, never when self-initiated.
- `07-06-22-31-20`: iter.1100 — first genuine **self-initiated** stand→crouch→**1.5m** jump (motion not clean, landing not found yet); by iter.2100 the jump grows excessive to ~2m with a distorted, HAA-flared-inward crouch.
- `07-06-23-23-19`: jump-from-crouch side-flips; run failed. Not yet confirmed whether this is stochastic bad luck or caused by that run's specific config (narrower takeoff velocity, lower `vert_vel_aligned`, Land-start/no_jump re-enablement).
- `07-07-03-17-23` — **best run to date** (tracked to iter.14900): iter.1000–8000 stuck in a push-phase local optimum (no jump, or only a flipping 1.5m jump from crouch-pose init); jump exploration resumes at iter.9000 (~1m); grows to 1.3m at iter.10000 and 1.8m at iter.12000 (both from Stand/Push-with-standing-pose init); final policy at iter.14900 converges to a self-initiated stand→crouch→**1.7m** jump. Five open problems noted at the time (1 and 5 downgraded since — see follow-up below): (1) after a successful Land-start→Stand→Push cycle, the robot doesn't switch fully to nominal standing pose during Stand, staying in a pose close to nominal but with HAA slightly flared (similar to the Land pose); (2) at 1.7m, joint torque *and* speed both hit hard limits on nearly every joint — a hardware-safety concern; (3) crouch depth reaches only ~2cm body height, unrealistically low for real hardware; (4) front/hind leg asymmetry — hind-leg HFE joints show consistently less torque activation than front-leg HFE; (5) the ~8000-iteration push-phase local optimum at the start of training wasted a large fraction of the run before jump exploration resumed.

**Open issues:** rein in torque/speed saturation and the ~2cm crouch depth at 1.7m (likely needs a body-height floor or crouch-depth constraint, plus rebalancing `vert_vel_aligned` now that it can exceed what the hardware can safely execute); address the front/hind HFE torque asymmetry (4); re-run `07-06-23-23-19`'s settings to determine if the side-flip was stochastic. (Problem 5 is resolved by iter.14900; problem 1 still exists in the final policy but is deprioritized as a non-issue — see follow-up below.)

**Follow-up (2026-07-07) — `tester.py` + `debug.py` diagnostics on `full_14900.pt`:** built `tester.py`, a free-running policy-playback tool (keyboard-forced phase transitions, success terminal and the randomly-timed jump command both disabled so a human decides when Push fires, phase-colored torque/speed/time plots logged to TensorBoard) and used it alongside `debug.py`'s per-joint torque-speed grid to inspect the final iter.14900 checkpoint directly:
- **Problem 5's push-phase local optimum does not describe `full_14900.pt`:** the converged policy jumps correctly and reliably every time Push is triggered (via tester.py's manual phase override, independent of the trained jump-command timing) — it does not stand still or refuse to push against a jump command. The local optimum in problem (5) was strictly an iter.1000–8000 phenomenon of this run's training history; by iter.14900 the policy has fully moved past it.
- **Problem 1 still present in `full_14900.pt`, but downgraded to a non-issue:** the Stand-phase pose after landing still doesn't fully return to nominal — it settles into a pose close to nominal stand but with HAA slightly flared, similar to the Land pose. tester.py testing (many repeated Push triggers from this state) confirms the robot jumps well regardless, so this residual pose deviation doesn't need fixing right now. Worth revisiting later by adjusting `gc_push_`/`gc_land_`'s pose definitions, but not currently a priority.
- **Problem 4 confirmed and localized to HFE:** the per-joint grid shows HAA and KFE saturating at the 90 Nm limit symmetrically across all four legs during Push, but only the front legs' HFE pin at the limit — hind-leg HFE tops out around 60–70 Nm and never saturates. The asymmetry is specifically a front/hind HFE effort split, not a general front/hind difference.
- **Land is a second torque-saturation source, not just Push:** the torque-vs-speed and torque-vs-time traces show Land-phase torque climbing toward the 90 Nm limit almost as often as Push — landing-impact absorption is nearly as demanding as push-off, which Problem 2's original push-centric framing didn't capture.
- **Flight-phase speed spikes are a landing-contact artifact, not free-air flailing:** the speed-vs-time trace shows Flight repeatedly spiking to 32–38 rad/s (over the 28.5 rad/s limit) with low accompanying torque. This is **not** limb-flailing in the air — the feet are already touching the ground for the last step or two before the phase officially switches to Land, because `updateJumpPhase()`'s Flight→Land transition requires 0.02s (2 control steps) of persistent foot contact before firing. Those last couple of real-landing-impact steps still carry the Flight label, so the velocity spike belongs to landing dynamics, not flight.

---

## 2026-07-07 — tester.py tool, new termination conditions, Push RSI crouch-depth curriculum, vert_vel_aligned reward scaling

See `claude/summaries/0707.md` for full detail, including two abandoned attempts (an external-force crouch perturbation, and a binary height gate on the push reward) not elaborated here since neither is still in the code.

**Lasting changes this session:**
- Built `tester.py`: free-running policy-playback tool with keyboard phase overrides, success/jump-command terminals disabled, no auto-reset on fall/timeout, and per-episode phase-colored torque/speed TensorBoard plots. New C++ support: `setDisableSuccessTerminal`, `setDisableAutoJumpCommand`, `forceJumpPhase`, `getLiveJumpDoneReason`, `VectorizedEnvironment::setAutoReset`.
- Removed dead commented-out reward terms (`basic_joint_accel`, `basic_smoothness2`, `basic_self_collision`, four per-phase `*_orientation` terms) and their now-unused `preJointVel_` member; `ph2_flight_vel` deliberately left commented out.
- Removed the Push-phase-only dead zone from `basic_hfe_pos`/`basic_kfe_pos` — all four phases now use the same phase-target quadratic deviation.
- Added two new terminal conditions in `isTerminalState()`, both at the existing flat terminal penalty: crouch-too-low floor (0.2m, any phase, `reason=5`) and Push-phase timeout (1.5s, `reason=6`, a backstop against the stand-still-in-Push local optimum — confirmed not a complete fix by itself).
- Push RSI now samples a continuous crouch depth (HFE 50% full crouch / 50% uniform between nominal and crouch, KFE always `-2×HFE`, HAA interpolated) instead of the old binary 60/40 stand/crouch pick — settled at 50/50 after a 30/30/40 split was found to let episodes converge back to small, safe jumps by iter.2000.
- Flight RSI takeoff velocity lower bound widened from 2 to 1 m/s, for gentler landing exposure.
- `ph1_push_vert_vel_aligned`'s velocity clip lowered from 5 to 4 m/s, and it now scales continuously (1.0 at ≤0.3m running-minimum body height this Push visit, 0.5 at nominal ~0.54m, linear between) rather than via a hard gate — the final design after the external-force and binary-gate attempts both failed empirically.

**Status:** a training run combining all of the above started at the end of the session; results pending, to be recorded in a follow-up entry.

**Follow-up (`07-07-23-26-35`, full run) — 1.3m jump, push-avoidance local optimum resolved:** iter.9000 showed a new push-avoidance pattern (stand-init episodes briefly lift feet then touch down immediately, skipping push to reach Land fast); by iter.10000 the policy learns to intentionally deepen the crouch from both stand- and crouch-RSI starts, and the avoidance pattern is gone. Final policy (iter.14900): 1.3m jump, HAA <50Nm, HFE/KFE mostly <70Nm, hind-leg HFE <60Nm (front/hind HFE torque asymmetry from `07-07-03-17-23` persists at these lower torque levels). New symptom: front feet tuck slightly inward at this height, opposite the flared-outward `gc_push_`/`gc_flight_` RSI design — not previously seen at this severity, needs follow-up.

---

## 2026-07-08/09 — Down-up strategy decision; vert_vel/flight-reward reversion cycle; roll_pitch penalty

See `claude/summaries/0708.md` for full detail.

**Strategic context (important, easy to lose):** a max-height jump policy is easy; a height-*commanded* policy is hard but mandatory (real hardware can't survive an always-maximal jump). Three paths considered: (1) retrain a max-jump policy into a command-follower afterward — not guaranteed, risks ruining the max-jump policy; (2) up-down — build max jump first, then reduce commanded height via curriculum in the same training (the intent through 07-07); (3) down-up — start at a low commanded height, learn to land reliably, then increase height via curriculum. Down-up was avoided originally on the belief it would just make a small-jump policy push harder without changing technique (an inefficient big jump). That belief reversed after re-examining `07-07-03-17-23`: that run was *intended* as up-down but its actual trajectory was an emergent down-up (extreme crouch jumps early → collapsed to mini-jumps → slowly regrew to a genuine 1.5–1.8m self-initiated jump) — since down-up produced a real jump there, not a scaled-up inefficient one, the team switched deliberately to a down-up design starting 07-08.

**What changed (by topic, not chronological — see 0708.md for the full run-by-run trail):**
- `ph1_push_vert_vel_aligned`: toggled repeatedly between the squared+crouch-height-scaled form and the older plain-linear form, with clip values from 1.5 to 3.4, searching for a combination that discovers a jump under the new down-up framing. Mostly negative results (no jump / converges to no jump / flips) — unresolved by session end. Two partial positive signals: a reliable but sub-threshold mini-jump (`07-08-23-58-49`, flagged as worth revisiting for a deliberate small→big design), and a clean-orientation crouch jump at iter.550 that collapsed back to non-jumping by iter.1200 (`07-09-03-30-58`).
- `ph2_flight_increment` retired, `ph2_flight_vel` restored: `flight_increment` pays out highest at the very start of Flight regardless of orientation, so it doesn't penalize twirling/flipping ascents and can't act as a max-height regulator; `flight_vel` (orientation-gated ballistic velocity tracking) doesn't have either problem.
- New `basic_roll_pitch` penalty added — linear (not quadratic) on `|roll_rate|+|pitch_rate|` — specifically to suppress flipping directly; judged effective where tested, though not yet part of a run that held a stable jump.
- Penalty curriculum wiring flip-flopped between `correction` and `near_zero_start` for the basic penalty terms (joint torque/speed/smoothness, then haa/hfe/kfe pos too); settled on `near_zero_start` for all of them by session end.
- RSI/CommandCurriculum: height/vx/vy quality recording now gated to Stand-start episodes only (Push/Flight/Land-start RSI no longer inflates the buffers); Push-phase crouch RSI ratio raised 50/50 → 70/30 toward full-crouch; Flight-start takeoff velocity moved from a fixed range, to a deterministic ballistic formula tied to the commanded height, to a uniform range up to that ballistic value; `h_start`/`quality_threshold_h` settled at 1.0/0.1; haa/hfe/kfe pos penalties gained a 5x weight in Flight (on top of the existing 10x in Stand).

**Status:** run `07-09-04-55-55` (combining all of the above) is ongoing; results pending. `basic_joint_torque`/`basic_joint_speed`'s underlying penalty functions are explicitly deferred as a mentor-consult item, not attempted this session.

---

## 2026-07-09/10 — Push-oscillation exploit closed; 1.8m jump achieved; torque-reduction loop (in progress)

See `claude/summaries/0709.md` for full detail.

**Push-oscillation pattern diagnosed and closed:** through most of 07-09, the policy kept learning to crouch-and-briefly-push but never converting that into a stable jump — diagnosed as Land's high sustained per-step reward (>4/step for ~100 steps) making a quick, shallow non-jump more attractive than risking a real push. Two changes together broke it in run **`07-09-21-42-06`**: `kPushPhaseTimeout_` tightened `1.5s→1.25s` (closes the oscillate-in-Push-forever loophole) plus reverting `ph1_push_vert_vel_aligned` to its squared form (`8.0>>4.0`). Result: landing learned by iter.2750, **1.8m jump reached by iter.6150 and held through iter.14950** — the first time this crouch→collapse cycle (documented since 04-07) resolved without regressing. This is now the reference/best checkpoint.

**Torque-reduction loop (mentor-requested, in progress):** with a working max-height policy in hand, focus moved to reducing joint-torque usage. `basic_joint_torque`'s curve was retuned (`raw=1.0@60Nm→10.0@80Nm`, clip `10→15`) but at coefficient `-0.5` this didn't stop the policy pinning at the 90.9Nm hard limit (`07-10-04-41-21`). Raising the coefficient to `-1.0` (alongside lowering `ph1_push_vert_vel_aligned`'s clip to 2.0 m/s and `h_start` to 0.8) worked initially — torque usage visibly dropped while still landing a 0.8m jump — but once `lim_h` advanced past ~1.05m the policy abandoned height-tracking entirely and `lim_h` stopped advancing (`07-10-05-51-46`): `-1.0` was too strong for the higher-height regime. Coefficient corrected to `-0.8` in `07-10-07-32-51`: **best torque result so far** — `lim_h` advanced to `2.5` by iter.2150 then plateaued for the rest of training, and at the resulting ~1m jump, torque/speed stayed in the safe zone throughout (max torque <70Nm, vs. the repeated 90.9Nm pinning at `-0.5`). Open question: whether `-0.8`'s `lim_h` plateau at `2.5` is the same "penalty too strong past some height" ceiling seen at `-1.0` (just further out), or a different bottleneck — and whether a policy exists that reaches both the 1.8m reference height and this <70Nm torque profile, or whether these currently trade off directly. See `claude/summaries/0709.md` §4-5 for full detail.

**Incidental additions (not part of the torque loop):** a world-fixed tick-marked height ruler (`visualize_height_ruler` cfg flag, `Environment.hpp`) and a `tester.py --height` command override, both added for visually reviewing checkpoints on a mentor's request.

---

## 2026-07-10 — Mentor feedback (meeting held 07-10, reviewing checkpoint `07-09-21-42-06`)

Feedback from the mentor meeting, evaluated against the `07-09-21-42-06` checkpoint (the 1.8m self-initiated jump). Since training has continued since that checkpoint was reviewed, some points may not perfectly match the current code state — cross-check against the live code before acting on any item below.

- **Overall approach validated:** switching the actor to MLP (history-stacked obs), the height-command + CommandCurriculum design, and using RSI to aid early motion discovery are all considered sound / standard practice.
- **Jump phase should not be in the actor observation.** Real hardware has no ground-truth phase signal, so the actor shouldn't rely on one — recommendation is to move it to critic-only (privileged) observation. This also means the state estimator (for inferring phase from proprioception) becomes unnecessary.
- **Phase encoding should be continuous, not binary bits.** Current 2-bit Gray code phase encoding (see `raibotController.hpp` `stateRaw_[0:2]`) should be replaced with a continuous representation (e.g. cos/sin-based) so phase transitions don't cause reward/gradient discontinuities — smoother transitions should make learning more stable.
- **Consider shortening the history input.** Once jump phase is out of the actor observation (previous point), the actor likely doesn't need as long a history window as it currently has — worth trying a much shorter, contiguous lookback instead of the current sparse 7-frame `historySelected_ = {0,1,2,4,8,16,30}` (`raibotController.hpp`).
- **RSI should be phased out once the jump motion is established.** Useful for initial motion discovery, but later in training, Push/Flight/Land-phase RSI starts contribute little — should fix RSI to Stand-only initialization once the jump is reliably found.
- **Consider adjusting the nominal pose that actions are sampled around.** Actions currently center on the standing nominal pose (`actionMean_ = gc_init_.tail(12)` in `raibotController.hpp`); shifting this (e.g. HAA biased 7° outward) might speed up discovery of the desired motion. Mentor clarified this should be a single fixed adjustment, not phase-dependent nominal poses.
- **Add a reward encouraging balanced torque usage across HAA/HFE/KFE joint types.** E.g. KL divergence between the three joint-type torque distributions, or narrowing the gap between their means; alternatively a simpler reward that just encourages more HAA usage. Not guaranteed to produce the optimal motion, but worth trying to address the torque imbalance (front/hind HFE asymmetry has already been identified as an open issue — see 07-06/07-07 entries above).
- **Inspect `obs_mean`/`obs_var` values.** Check the actual distribution of values entering the observation space — e.g. a dimension with mean near 0 but variance over 10 needs an explanation. Verify observations are populated correctly and that each input is actually necessary.
- **Previous action must remain in the history input** for motion smoothness — confirms the existing `prevaction(12)` block in `stateRaw_` should stay.
- **wandb mean/std plots are the sanity check for "is this working."** A healthy run should show action mean growing from small to large and std shrinking from large to small over training; this shape is the evidence needed to argue the methodology is working.

**Follow-up (2026-07-10) — `obs_mean`/`obs_var` inspection (per the mentor's item above), no code changes:**

Checked `obs_mean`/`obs_var` from the `07-09-21-42-06` checkpoint's `scale/` directory against the actor obs layout (312-dim: 4 cmd + 7 history frames × 44-dim state).

- **KFE joint velocity: mean ≈ 0.02, std > 13 rad/s — judged not a problem.** HAA and HFE are much more moderate (HFE std ≈ 4). Reasoning: `basic_joint_speed`'s own calibration (`raw=1.0` at 20 rad/s, clip ~28.5 rad/s) already assumes KFE regularly operates in this range; push-off drives KFE through ~1.4 rad (crouch → extension) in well under a second, and landing absorption adds a second, separate source of large excursions (previously documented reaching 32–38 rad/s, see 07-06 entry above); `rsi.phase_ratio` seeds 70% of episodes directly into Push/Flight/Land, so these aren't a thin outlier tail — they're a large fraction of the sampled distribution. Mean ≈ 0 is consistent with KFE flexion (crouch) and extension (push/land-recovery) being roughly symmetric contributions. HAA/HFE's much smaller std supports this being a KFE-specific, physically-explained effect rather than a general obs-space bug.
- **`vx`/`vy`/`yaw` command dims (`obs[1:4]`) are effectively stale/dead: std ≈ 0.** Current `cfg.yaml` has `command.vx_override: true`, which pins `vx_cmd`/`vy_cmd` to `fixed_vx`/`fixed_vy` (both 0.0) every episode regardless of curriculum state, and yaw is never driven at all in jump mode. **Decision: leave them in the obs space as-is.** They only cost 3 of 312 dimensions, unlikely to measurably affect current performance, and removing them now would mean re-adding (and re-validating) them later if/when directional or long-distance jump commands are introduced — leaving them in place keeps that door open at near-zero cost today.

**Next steps (planned, session close-out 2026-07-10) — in order:**

1. **Once `lim_h` starts advancing again** under the changes above, drop RSI for Push/Flight/Land and fix RSI to Stand-only initialization (`rsi.phase_ratio` in `cfg.yaml`, currently `[0.3, 0.35, 0.25, 0.1]`) — per mentor feedback that once the jump motion is established, non-Stand RSI starts stop contributing much to training.
2. **Bias `actionMean_`'s HAA entries 7° outward**, instead of the current pure-nominal-standing pose. `actionMean_ = gc_init_.tail(nJoints_)` at `raibotController.hpp:71` currently has HAA=0 for all four legs; change it to the same flare pattern already used for `gc_push_`/`gc_flight_`/`gc_land_`/`gc_takeoff_` in `trainManager.hpp`'s `create()` (LF/LH +7°, RF/RH −7°). Single fixed adjustment applied to the one `actionMean_`, not phase-dependent — per the mentor's clarification (see feedback above).
3. **Add a torque-imbalance reward** encouraging more even torque usage across HAA/HFE/KFE joint types (and possibly front/hind or left/right), per mentor's suggestion — e.g. KL divergence between the three joint-type torque distributions, or a term narrowing the gap between their means. Goal: address the front/hind HFE torque asymmetry identified in the 07-06/07-07 entries above, without necessarily claiming this produces the optimal motion. Must be added to both `trainManager.hpp` (`record()` in the active branch, `0.f` in the inactive branch if phase-gated) and `cfg.yaml` per the two-places rule in `CLAUDE.md`.
4. **Replace the binary jump-phase encoding with a continuous signal, and move it out of the actor's observation into critic-only (privileged) observation.** Currently `stateRaw_[0:2]` (`raibotController.hpp`) is a 2-bit Gray code fed into the actor's stacked history; per mentor feedback this should (a) become continuous (e.g. cos/sin-based, so phase transitions don't create input discontinuities) and (b) only be visible to the critic, not the actor — real hardware has no ground-truth phase signal. Implementation touches: `raibotController.hpp` (`stateRaw_`/`PHASE_DIM`/`STATE_DIM`, removing phase from the actor-visible block), `trainManager.hpp` (`asymObsDim_`/`updateAsymObservation()`, adding the continuous phase signal to the critic-only tail), and `model.py`/`cfg.yaml` net input dims. Also removes the need for a state estimator, per mentor's note. **User flags this as the most likely of the five to degrade performance** — removing phase from the actor obs entirely is a substantial change to what the policy can condition on, not a simple retune.
5. **After (2), try shortening the history input** from the current sparse 7-frame `historySelected_ = {0,1,2,4,8,16,30}` (`raibotController.hpp:81`) down to ~3–4 contiguous frames (e.g. `{0,1,2,3}` or `{0,1,2,3,4}`). Rationale: much of the need for a long/sparse history window was to let the actor implicitly infer phase-relative timing; once phase is no longer in the actor obs at all (item 2), a much shorter window may suffice. **User flags this as the second most likely to degrade performance** — cutting history length reduces the information available for implicit timing/velocity estimation, with no guarantee item 4 fully compensates.


**End goal for this plan:** after all five steps and appropriate re-tuning, see a clean wandb action mean/std curve (mean growing small→large, std shrinking large→small over training) — the sanity-check shape the mentor identified as the evidence this methodology is working.

---

## 2026-07-12 — actionMean_ HAA bias; torque/speed retune; RSI fixed to Stand-only once lim_h advances; torque-imbalance reward; CROUCH_TOO_LOW regression diagnosed and mitigated

See `claude/summaries/0712.md` for full detail, including the Notion-sourced run results for `07-12-03-11-01`, `07-12-17-44-03`, and `07-13-01-35-07`. User reordered the 07-10 plan's "Next steps" list (RSI item moved from last to first, torque-imbalance moved from last to 3rd); this session implements items 1–2 (RSI, HAA bias) and 3 (torque-imbalance reward). Items 4 (continuous phase encoding → critic-only obs) and 5 (shorten history) remain deferred as major changes needing separate analysis/testing — user flags these two as the most likely of the five to degrade performance whenever they're attempted.

**Changes:**
- `raibotController.hpp`: `actionMean_` HAA biased 7° outward (LF/LH +7°, RF/RH −7°, same convention as `gc_push_`/`gc_flight_`/etc.), single fixed (non-phase-dependent) adjustment.
- `cfg.yaml`: `basic_joint_torque: 0.0>>-0.8 → 0.0>>-0.7`, `basic_joint_speed: 0.0>>-0.5 → 0.0>>-0.7` (follow-up on the `07-10-07-32-51` torque-reduction result).
- `trainManager.hpp` `reset_env()`: RSI start-phase draw now gated on `commandCurriculum_.getLimH() > 0.0` — once true, `startPhase_` is fixed to 0 (Stand) every episode instead of sampling `phaseRatio_`. `lim_h_` is `inline static` and monotonically non-decreasing, so this is a permanent one-way switch triggered by the first successful curriculum advance (confirmed to take effect immediately, not after another `eval_every_n` cycle — see 0712.md for the exact `runner.py` call-order trace).
- Recompiled cleanly.

**`07-12-03-11-01`** results (the three changes above): `lim_h` advances to 0.45 by iter 13050 and holds, but `tester.py` shows inconsistent jump height at cmd=1.2 (sometimes 1.2m, sometimes ~0.7m or below) — a competing local optimum, not clean convergence. Push-phase torque telemetry from this run was charted (artifact: https://claude.ai/code/artifact/f6b584d5-60d5-49c5-9769-058723652a36) and used to design a torque-imbalance reward.

**Further changes implemented:**
- `ph1_push_torque_imbalance_leg` / `ph1_push_torque_imbalance_type` added (`trainManager.hpp` + `cfg.yaml`): convex power law `raw = min(5, (var/100)^2.32193)`, `0.0 >> -0.5` each, `near_zero_start` curriculum.
- `ph1_push_vert_vel_aligned` retuned `8.0>>3.0 → 8.0>>3.75`.
- Fixed an inaccurate `isTerminalState()` comment overstating `kCrouchHeightFloor_=0.2` as "calibrated" — it was an arbitrary pick just under a one-off `0.22m` finding from a single past run, not a derived criterion.
- `kCrouchLatchHeight_` (where `ph1_push_crouch` shuts off / `ph1_push_vert_vel_aligned` turns on; previously inline `0.33`) raised to **`0.40`**.

**Regression found and diagnosed:** `07-12-17-44-03` (vert_vel retune + torque-imbalance terms) reliably jumps 0.8m from Push/Flight/Land RSI starts, but never learned to stop crouching from Stand — `CROUCH_TOO_LOW` on every episode all run. Root cause hypothesis at the time: `ph1_push_crouch`'s `500` coefficient banks a fixed ~105 total reward for reaching the crouch latch regardless of descent speed, dwarfing every other reward term including the `-10` terminal; below the latch there was a reward dead zone all the way to the `0.2` floor, so a policy that hasn't learned to decelerate gets no shaping signal to stop before the floor.

**Two mitigation attempts, both failed:**
- `07-13-01-35-07`: `kCrouchLatchHeight_` (where `ph1_push_crouch` shuts off / `ph1_push_vert_vel_aligned` turns on) raised `0.33 → 0.40` — same exploitation persisted (still always `CROUCH_TOO_LOW` by iter 1800). `0.45` tried immediately after, also failed.
- `07-13-02-47-56`: replaced the hard `CROUCH_TOO_LOW` terminal with a continuous `basic_body_height` penalty (`-50`/step while below `0.2m`, no terminal). Didn't work either.

**Isolation test that found the actual cause (`07-13-03-39-42`):** reverted crouch-latch/terminal back to original (`0.33`, hard terminal restored, `basic_body_height` removed) and instead zeroed **`ph1_push_torque_imbalance_leg`/`_type` to `0.0 >> 0.0`**. Result: by iter 1200 the robot starts crouching properly from Stand and jumping — far faster than anything else tried in this sequence. **Conclusion: the torque-imbalance penalties (`-0.5` coefficient) made crouch discovery itself too penalizing** — exploring the stop-and-reverse motion out of a deep crouch incurred imbalance penalties, making simple self-termination the lower-cost policy, regardless of crouch-latch height or terminal shape. Neither of those was the real lever; the torque-imbalance reward was.

This run is now a calibration data point: `-0.5` is past the threshold where crouch discovery still succeeds; `0.0` is not. Where exactly that threshold sits is still open — next step is redesigning/retuning the torque-imbalance reward so it doesn't deter crouch discovery, rather than reintroducing it at the same coefficient.

**Status:** torque-imbalance terms currently disabled (`0.0 >> 0.0`) pending that redesign. See `claude/summaries/0712.md` for the full blow-by-blow of all four attempts.

---

## 2026-07-14/15 — Accel-aligned reward (max-jump reframing); jump phase removed from actor obs; RSI/FSM redesign for no-contact-sensing deployment; RF-thigh exploit found and fixed

See `claude/summaries/0714.md` for full detail.

**New concept (important):** maximizing final jump height reduces to maximizing takeoff velocity, which reduces to maximizing push-off *acceleration* right at the deepest crouch (where velocity itself is ~0 and gives no shaping signal). `basic_joint_torque` had no positive counterpart the way `basic_joint_speed` is offset by `vert_vel_aligned` — added **`ph1_push_vert_accel_aligned`** (world-frame vertical accel via finite diff of `gv_[2]`, clipped `[0,15]` m/s², same orientation gate/crouch latch as `vert_vel_aligned`, `2.0>>0.5`) to fill that gap. Found and fixed a real bug along the way: the finite-diff scaffold (`prevBodyLinVelZ_`) was updating in the wrong place and wrong frame (renamed `prevWorldVz_`, moved to world frame, relocated to the correct point in `updateJumpReward()`). Also: `kCrouchLatchHeight_` `0.33→0.37`, Push→Flight transition gained a `gv_[2]>0` condition (additive, not replacing existing conditions), and RSI ratio adjusted (`[0.35,0.35,0.20,0.1]` initially). Result: first run where a proper jump was found **while torque-imbalance penalties stayed active** — `lim_h` advanced to 0.3 before stalling on an over-loose `quality_threshold_h` (since tightened `0.1→0.05`).

**Jump phase removed from actor observation** (mentor feedback, 07-10) — both Gray-code bits moved to critic-only (`asymObservation_`); briefly tried giving the actor a single "jump command active" bit as an exogenous command, then **reverted**: Raibo2 has no contact sensing at all, so that bit's off-transition at Flight→Land would require detecting touchdown — the same phase-inference problem being avoided. Real deployment plan clarified: default controller → switch to jump policy → immediate Push→Flight→Land → switch back to default controller, repeated fresh each time (no Land→Stand recovery executed by this policy).

**RSI/FSM redesign to match that plan:** no Stand-start RSI ever (`phaseRatio_` now `[push,flight,land]=[0.7,0.2,0.1]`); success condition unified so *every* start phase succeeds simply by completing one Land→Stand transition (no more second-jump attempts); Push-start pose split to 50/50 stand/crouch (`kPushStandFrac_` `0.4→0.5`); `CommandCurriculum` advancement now gated on Push-start-*from-standing-pose* specifically, not any Stand-start; once `lim_h>0`, RSI is permanently forced to 100% Push-from-standing (fixed a gap where this override was removed but not replaced with an analogous one for the new design) — verified empirically both pre- and post-advancement.

**RF-thigh single-leg-push exploit found and diagnosed with real numbers:** robot crouches below 0.2m then pushes up mostly via one leg's knee/thigh while the other three push normally, briefly accelerating upward before a FALL terminal. Confirmed via logs: `var_leg`/`var_type` (imbalance signal) regularly reached 300-1600+, but the penalty formula saturates fully by `var≈200` — computed the actual curriculum factors (not estimated) showing `correction` (driving the new accel/vel rewards) sits at 0.568 at iter.200 vs. `near_zero_start` (driving the imbalance penalty) at only 0.323 — a ramp-speed mismatch that explains the early appearance, plus a magnitude mismatch (imbalance penalty ceiling ~-4/step vs. accel+vel reward ceiling ~22/step at full convergence) that explains why it persisted through iter.1000 rather than fading with more training. Reframed as a reward-*scale* problem, not a critic-learning-speed problem. User bumped `ph1_push_torque_imbalance_leg/type` to `-1.0` (from `-0.4`) — ongoing run shows the pattern disappeared by iter.750.

**Open:** confirm the `-1.0` run holds up (ongoing); terminal-reward magnitude (`-15`) discussed as possibly too small relative to per-step penalty/reward scales but not yet retuned; `jumpCommandDelay_`/`noJumpEpisode_` now vestigial post-redesign, not cleaned up.

---

## 2026-07-15 (cont.) — `torque_imbalance_type` identified as the anti-exploration bug; 1.75-1.8m jump reached

See `claude/summaries/0715.md` for full detail. Continues the same day's RSI/FSM redesign: the RF-thigh/thigh-ground FALL exploit kept recurring even after an FSM fix meant to prevent it, which led to tracing the real cause to reward design rather than the FSM.

**Changes:**
- Removed the `gv_[2]>0` condition from Push→Flight (fixed the separate free-fall-during-crouch pattern; such attempts now correctly hit `FLIGHT_TOO_SHORT`). `kCrouchLatchHeight_: 0.37→0.40`. `max_time: 6.0→4.0`. `gc_pushShallow_` RSI pose removed entirely (dead code, superseded by the FSM fix).
- Added a descent requirement to Flight→Land: `anyFootInContact() && gv_[2]<0.0` (a momentary contact while still ascending no longer counts as touchdown).
- **Root cause of the persistent thigh-fall exploit isolated:** zeroing both `ph1_push_torque_imbalance_leg`/`_type` let crouch+jump discovery happen immediately (iter.1000, `lim_h`→0.45 by iter.4050) — confirming the torque-imbalance penalties, not the FSM or terminal magnitude, were blocking training. Of the two, `_type` (variance of mean |torque| across HAA/HFE/KFE, aggregated over all 4 legs) was the actual culprit: a correct vertical-jump push structurally drives HFE/KFE torque far above HAA, so this term penalizes pushing hard *in general* rather than any specific exploit (non-decaying mean ~-0.2 to -0.3, high std ~0.75 in wandb). `_leg` (variance across the 4 legs within one joint type — the term that actually targets single-leg-dominant pushes) stayed near-zero throughout and wasn't the source.
- Re-enabled both at rebalanced coefficients: `imbalance_leg: 0.0>>-1.0` (kept), `imbalance_type: 0.0>>-1.0→-0.2` (softened 5x). Also bumped Land's `basic_haa/hfe/kfe_pos` phase weight `1x→3x`.
- Result: `lim_h` reaches its ceiling (1.8m commandable height) by iter.10050 — matches the session's "1.8m jump."

**Bug found and fixed:** `commandCurriculum.hpp`'s `vx_override_` was only checked in the rarely-taken "General" sampling branch — with `xy_start`/`advance_delta_xy` both 0 (this project's config), `sampleCommand()` always took the "x-only" branch instead, which never checked the override at all, so `lim_px`/`vx_cmd_` drifted upward despite `vx_override: true`. Fixed by moving the override check to run unconditionally after both branches.

**Open issues:** a new "double-dip" crouch motion (robot nearly stops mid-descent around 0.33m, mini-crouches again, then pushes — suspected cause: the accel-aligned reward and/or fixed-depth RSI crouch pose; three fixes proposed, none implemented); front/hind HFE torque asymmetry (Problem 4, 07-06/07-07) still unresolved; torque/speed still frequently saturate; jumps >1.75m often hit `CROUCH_TOO_LOW`.

---

## 2026-07-15/16 (cont.) — History window shortened to 6 frames; Land phase-weight reverted; 1.8m jump, fastest MLP-only discovery yet

See `claude/summaries/0715.md` for full detail (added at the bottom, extending past midnight into 07-16). Picks up that session's "next steps" item: shortening/changing the history-input frame-lag sequence now that jump phase is fully out of the actor's observation.

**07-15-22-48-34 — history window shortened, Land discovery failed:** `historySelected_` (`raibotController.hpp`) changed `{0,1,2,4,8,16,30} → {0,1,2,3,4,5}` (6 contiguous frames, 0-0.05s, replacing the old sparse 7-frame/0.3s window). Result: Land was never discovered through 15000 iterations (end of training) — feet would briefly touch down then the episode terminated via FALL shortly after. `basic_kfe_pos` showed high std and a Land-phase mean of **-2.4** in wandb, much larger than expected. Hypothesized at the time that the Land-phase joint-pos-penalty weight (bumped `1x→3x` earlier the same day, see above) might be the cause rather than the history window.

Both runs were trained with **`ph3_land_position`** (horizontal-drift-from-landing-point penalty, `dx²+dy²`) already **removed entirely** — code, `landStartPos_` state, curriculum wiring, and cfg entry all deleted ahead of these runs, not just zeroed.

**07-16-03-55-48 — Land weight reverted, 1.8m jump:** `basic_haa_pos`/`basic_hfe_pos`/`basic_kfe_pos` Land phase weight reverted `3.0x → 1.0x` (Stand still 10x, Flight still 5x), history window left at the new 6-frame `{0,1,2,3,4,5}`. Result: `lim_h` starts advancing by **iter.700** — the fastest motion discovery ever recorded for the MLP-only architecture — and reaches its ceiling (**1.8m** commandable height) by iter.4750. Torque still frequently saturates the hardware limit; at high jump heights HAA flares inward (rather than outward) during push and is maxed out to its hardware limit at the 1.8m ceiling; some foot-slip during push was observed, with no current reward term targeting it. **The robot also drifts off horizontally after landing** — unsurprising since `ph3_land_position` was already removed for this run; user flagged it as a candidate to revive now that Land is reliably discovered and this failure mode is observable again.

**User's interpretation (important, tentative — user flagged it may be stochastic, not yet confirmed by a controlled run):** the fast discovery in the second run, contrasted with the failed Land discovery in the first, suggests the *old* `{0,1,2,4,8,16,30}` history window may have been actively degrading MLP-actor performance: (1) it skipped frame 3 (lag-2 to lag-4 gap), weakening the finite-difference chain useful for estimating velocity/acceleration/height from proprioception, and (2) the far-lag frames (8, 16, 30 steps back, up to 0.3s) likely carried little to no usable signal about the robot's *current* state — proprioception from more than ~4 frames back is largely uninformative at this control rate, so those frames may have been diluting the input rather than helping. **Not yet isolated:** the two runs differ in both the Land phase-weight *and* the history window relative to the pre-07-15-22-48-34 baseline, so this doesn't yet cleanly attribute the 1.8m result to history length alone — a controlled A/B (old window + 1x Land weight vs. new window + 1x Land weight) is needed to confirm the history-length hypothesis specifically.

**Open issues:** double-dip crouch motion (unresolved, carried over); front/hind HFE torque asymmetry (Problem 4, unresolved, carried over); torque/speed saturation, now including HAA maxing out at the 1.8m ceiling; new foot-slip-during-push artifact with no targeting penalty yet; history-window hypothesis not isolated from the Land-weight change; horizontal drift after landing now that `ph3_land_position` is gone — candidate to revive, not yet re-implemented.

**Next step (set for next session):** reduce the number of history input frames or change the frame-lag sequence (`historySelected_ = {0,1,2,4,8,16,30}`, `raibotController.hpp`) and observe the effect — picks up mentor punch-list item 5 (07-10), deferred until jump phase was confirmed fully out of the actor's observation.

---

## 2026-07-16/17 — 0.1m grid collapse; ceiling-only + 40/60 curriculum redesign; RSI ascend/descend split + basic_foot_slip; gc_flight_ HFE fix; first-rung bootstrap

See `claude/summaries/0716.md` for full detail. Documents empirical Notion run results for this session's live-coded changes: `basic_drift` (phase-generic successor to `ph3_land_position`), a `realizedControlDt_` fix decoupling `ph1_push_vert_accel_aligned` from `simulation_dt_rand` bias, a full `CommandCurriculum` height-grid redesign, a new descending-Flight-start RSI variant, `basic_foot_slip` re-activation, a `gc_flight_`/`gc_land_` HFE fix, and a first-rung height-curriculum bootstrap.

**07-15-21-58-31 (0.1m grid, first attempt):** `lim_h` reaches 0.2 only after 800 iterations (a single 0.1m jump caused "weird random motions"), then races to 0.5 and **collapses** — jumps plateau below 1.0m against a newly-required 1.3m ceiling. Root cause: the quality gate judged the whole sampled range, not just the ceiling, letting several advances fire without the frontier ever being mastered.

**07-17-00-43-09 (redesigned curriculum — 0.05m grid, ceiling-only gate, 40% ceiling/60% below sampling):** fixes the collapse pattern, reaches a 1.55m jump, but lands on a **`CROUCH_TOO_LOW` plateau at `lim_h=0.8`** — HAA-flare-and-feet-slide on essentially every landing attempt.

**07-17-03-42-17 (RSI ascend/descend split `[0.5,0.4,0.1]` + `basic_foot_slip` re-added):** dominant failure shifts to **FALL via LF-thigh contact** — a single leg's knee buckling into excess flexion rather than a symmetric 4-leg slide. Confirmed as the *same* underlying exploit as the HAA-flare pattern (`basic_orientation` still pays out near its ~3.0 ceiling through the collapse; `basic_kfe_pos`'s mean-over-4-legs averaging makes a single severely-buckling leg 4x cheaper than a symmetric failure), just relocated to a mechanism `basic_foot_slip`'s horizontal-velocity penalty doesn't directly catch.

**07-17-04-21-33 / 07-17-04-36-49 (`gc_flight_`/`gc_land_` HFE unified to nominal standing, 0.559836 rad, replacing the old 25°/40° front/hind split):** **Land discovery drops from iter 1200+ to iter 400-700** across two runs — by far the fastest of the whole project. Run notes explicitly confirm: *"The changed flight pose and RSI method proves to work."* Confirms front/hind HFE asymmetry (not just HAA flare) was a real, load-bearing contributor to Land-collapse difficulty. New issue surfaced here: an abrupt `lim_h` `0→0.05` advance causes a **~450-iteration "stutter"** — traced to `h_cmd` having been a perfectly constant observation input for the entire pre-advance window, giving the actor zero gradient signal on that input dimension.

**07-17-05-40-29 (first-rung height-curriculum bootstrap):** two-stage design — first gate pass (h-rate for the 0.80 floor clears `quality_rate`) switches sampling to 30% floor / 70% uniform over a fixed block `{0.81..0.85}`, gated on the block's aggregate pass rate; second gate pass advances `lim_h` to 0.10 and hands back to the normal mechanism; `lim_h` itself advances at both gate passes (0.00→0.05→0.10) so logs show real progress throughout. Result: stutter reduced to **~300 iterations** (down from ~450, not eliminated) — and run notes flag a **PPO value-function spike in wandb** at the second gate-pass transition. **Not something to fix in itself** (per user, 2026-07-18): read alongside the stutter as further evidence that the new height-command input is confusing to the network the moment it first sees a genuinely novel value, not a separate value-function defect requiring investigation. **Regression recurs at `lim_h=0.8`:** the policy stops advancing *and* stops tracking height commands altogether, converging to undersized "mini jumps" instead. Per user (2026-07-18), **this is not a new/unseen failure mode** — the same pattern (policy locks onto a fixed jump height regardless of the commanded value) has recurred at multiple points earlier in the project (e.g. 05-14: policy converges to a fixed ~0.8m jump irrespective of `h_cmd`); it reappeared here rather than being observed for the first time.

**Open issues:** bootstrap stutter reduced but not eliminated (~300 iterations); high-`lim_h` (0.8) height-tracking disengagement is a recurring pattern (not newly diagnosed) and still unresolved; whether the `CROUCH_TOO_LOW` landing plateau from 07-17-00-43-09 persists under the current full configuration is untested, but it's a come-and-go training pattern rather than a fixed defect and is **not currently present** — **not a priority**. (The value-function spike at the bootstrap's second gate pass is not an open issue to investigate — it's corroborating evidence, alongside the stutter, that the new height-command input confuses the network on first exposure to a novel value.)

**Priority (per user, 2026-07-18):** the priority going forward is **hardware joint-limit torque usage and the front/hind HFE torque asymmetry** (Problem 4, unresolved since 07-06/07-07) — not `CROUCH_TOO_LOW`. Foot-slip is **not currently an observed problem**. (Front/hind asymmetry judged resolved 2026-07-28 — see that date's entry: it's an inevitable consequence of the robot's geometry, properly handled by the MOR torque constraint itself, which teaches the policy to use all joints near their limit once height commands are high enough to demand it.)

---

## 2026-07-18/19 — Curriculum-overreach fix confirmed (two clean 14950-iter runs); gv_[2]>0 restored; vert_vel linearized and validated; phase-conditional wandb reward stats

See `claude/summaries/0718.md` for full detail. Root-caused the 07-16/17 high-`lim_h` mini-jump regression: right after `h_cmd=1.6` is first introduced, the crouch-height floor blocks the policy's only lever for reaching it, driving a `CROUCH_TOO_LOW`-heavy failure rate that later collapses into the policy abandoning height-tracking altogether and converging on a minimal jump that just dodges `FLIGHT_TOO_SHORT`. Two cfg-only mitigations applied: `command.h_max` `1.8→1.5` and `command.quality_rate` `0.80→0.85`. **Confirmed fixed:** run `07-18-03-02-49` (h_max/quality_rate + `gv_[2]>0` restore) completed all 14950 iterations at a stable 94% `h_rate`, 1.2m jump, no recurrence of the collapse.

Separately, restored `gv_[2]>0` to the Push→Flight transition condition (`trainManager.hpp`, first added 07-14, removed 07-15) to close a two-feet-partial-contact gaming pattern (avoiding `allFeetAirborne()` to dodge `FLIGHT_TOO_SHORT` while still free-falling through crouch) — the mirror image of the free-fall exploit the 07-15 removal originally fixed. **Confirmed:** in `07-18-03-02-49`, the free-fall pattern did reappear (iter.600) as the condition's mechanism predicts, but resolved into a genuine jump rather than the unescapable trap it caused in the original 07-14 attempt — supporting the hypothesis that the 07-15/16 history-window shortening incidentally fixed that trap's escapability.

Changed `ph1_push_vert_vel_aligned` from squared to linear in vz (coeff `8.0>>3.0 → 15.0>>5.0`, same 2.0 m/s clip): the squared form disproportionately rewarded velocity near the clip's top end, suspected of driving excessive torque to chase it. **Confirmed working:** run `07-19-03-51-54` also completed all 14950 iterations, 90% `h_rate`, 1.2m jump — linear form validated, sticking with it and tuning coefficients from here. That run's motion review also flagged: slight RH foot slip, suspension landing re-emerged (was fading as of 05-12/13, worth watching), torque asymmetry (Problem 4) still present, torque still hits hardware limits above 1.2m.

Backed up the pre-session repo state to `~/backup/0718` (excl. `data/`, `claude/`). Implemented phase-conditional `reward_mean`/`reward_std` in wandb: surfaced that the existing stat was actually a last-simulated-step-only snapshot across envs (not a true rollout average) and that jump phase was only ever exposed for one representative env in the vectorized layer. Fixed both — added a vectorized per-env phase getter and rewrote `model.py`'s `evaluate()` to accumulate reward stats per (phase, term) over the full eval rollout (~80,000 samples/eval); `runner.py` logs `ENV/reward_mean|std/{stand,push,flight,land,all}/{term}` via an explicit per-section term whitelist. Recompiled clean, smoke-tested standalone. Run `07-19-16-44-36` (this change only) reached `lim_h=0.5` by iter.5100 before being stopped early for time — not a regression signal, just an incomplete run.

---

## 2026-07-20 — `basic_foot_slip` single-step spike at Push→Flight breakaway diagnosed; kept as-is (no code change)

Analyzed `full_5200.pt` (1.2m jump) `tester.py`/`debug.py` per-step logs showing an isolated large-negative-reward step during Push right before Flight entry: step 54 reward -12.30 vs. neighbors -0.68 / +2.12 / +3.10, despite `τ_max`/`ω_max`/`var_leg`/`var_type` all being *lower* than the preceding step — ruling out `basic_joint_torque`/`basic_joint_speed`/`ph1_push_torque_imbalance_*` as the cause. Traced to `basic_foot_slip`: contacts collapse from 4 shanks to a single shank (`LF_SHANK`) exactly as the body accelerates upward (`vz +3.92 m/s`, `az +30.55 m/s²`). `footSlippage_` (`trainManager.hpp`'s `accumulateSim()`) sums the S2F frame's horizontal world velocity for any foot flagged in contact that *substep*, with no minimum contact duration or force floor — a single-substep grazing contact right at breakaway counts identically to a fully planted, load-bearing foot. Confirmed `contactStateCur_` itself is ground-truth (recomputed every 0.0025s substep directly from RaiSim's contact solver, not an approximation), so the ambiguity is in the *slip proxy* (S2F frame velocity while in contact), not the contact detection.

**Decision: keep `basic_foot_slip` as-is, no code or cfg change.** The ideal push motion is a straight vertical release; a foot leaving the ground via a friction-assisted diagonal push rather than a clean vertical liftoff is exactly the failure mode this term should catch, so one penalized step per jump (at the last-foot-off-ground moment) is considered tolerable, not a bug to fix.

---

## 2026-07-20/21 — `basic_joint_torqueSpeed` + `simulate_motor_specs` rework; land discovery breaks, then solved via takeoff-velocity curriculum

See `claude/summaries/0720.md` for full detail. Recurring blocker across recent runs: land discovery was stochastic — jump-from-crouch and crouch-from-stand were mostly reliable on their own, but land-from-flight was not, which made reward-coefficient tuning risky (a change could as easily break the fragile land-discovery process as fix what it was meant to fix). Wanting to reduce torque overuse, replaced the decoupled `basic_joint_torque`/`basic_joint_speed` with a single `basic_joint_torqueSpeed` (normalizes torque against the joint's own speed-dependent ceiling — flat 80 Nm to 20 rad/s, linear taper to 0 at 30 rad/s) and reworked `simulate_motor_specs` (`robot/robotParameter.hpp`'s motor-space curve replaced with the same joint-space flat/taper model, so applied torque and the reward penalty now agree on one hardware model). Run-by-run: `07-20-01-54-08` (h_max 1.3, torque -1.0) still torque-saturated at `lim_h`=0.5 (iter.4150). `07-20-20-12-08` (`basic_joint_torqueSpeed` introduced) reaches `lim_h`=0.5 faster (iter.3500). `07-20-21-16-41` (foot_slip -0.4, flight_vel 5.0) recurs the known high-`lim_h` "mini jumps" height-tracking-disengagement pattern (iter.4000). `07-21-02-27-09` (`simulate_motor_specs` rework applied) — **land discovery fails outright**, shifting priority back to motion discovery. A side investigation (`07-21-04-03-37`) into zeroing `ph1_push_crouch` gave conflicting results (one run: crouch still discovered via RSI alone; a follow-up: crouch discovery failed) — left unresolved, reward restored.

**Fix: `07-21-05-15-22` — takeoff-velocity curriculum.** Flight-start RSI now always launches from `gc_takeoff_`, with vertical takeoff speed (`v_takeoff_start: 1.0`, `advance_vz: 0.1`) under its own curriculum instead of being tied to the sampled height command — starts with barely-leaves-the-ground jumps and ramps up as landing is mastered. `lim_h` starts advancing by iter.700. User's assessment: "extremely effective" — land-from-flight had been the single biggest bottleneck, and its instability was also destabilizing crouch-from-stand discovery; letting land discovery happen from early in training (~iter.350) fixed both crouch and land discovery together. This run is the first expected to actually confirm whether `basic_joint_torqueSpeed`/`simulate_motor_specs` help at high height commands, now that land discovery is no longer a confound.

**Open issues:** (1) reward-tuning validation — phase-masked reward mean/std still doesn't show the clean increasing-mean/decreasing-std pattern hoped for, especially for the joint-position penalties (`basic_haa_pos`/`basic_hfe_pos`/`basic_kfe_pos`); user's own untested hypothesis is that this may relate to each phase defining a different target joint pose. Left explicitly open, not diagnosed. (2) torque overuse/front-hind asymmetry — whether the new torque-speed changes actually help is still unconfirmed; whether asymmetry is partly inevitable given the robot's geometry is unresolved; the underlying question of what the true optimal max-height motion is under hardware limits, and how high the robot can actually jump, is undecided. *(Resolved 2026-07-28: asymmetry is inevitable given geometry, and is properly addressed by the MOR constraint itself — no longer treated as an open question.)* (3) overall reward-function complexity — per mentor's guidance (which the user agrees with), factors other than the reward function (architecture, history length, PPO hyperparameters, termination/state-transition conditions) may matter more; the current reward structure has grown complex to make the jump work, and whether that's the right approach at all is an open, abstract concern, not yet a concrete plan.

**Follow-up — `simulate_motor_specs` had a deeper bug than first thought; `07-21-05-15-22` invalidated; see `claude/summaries/simulate_motor_specs.md` for full detail.** The torque-saturation correction in `trainManager.hpp::simulate()` turned out to have two compounding physics bugs (not just a read-back reporting artifact): (Bug 2) the per-substep correction assumed the previous correction was zero, causing torque to oscillate above the intended ceiling whenever clipping was *sustained* across consecutive substeps (exactly a push-off); (Bug 3) the clip *decision itself* was still judged against the contaminated reading, so a correction set while clipping was active could get "stuck" and even sign-flip once the true demand dropped back under the limit — corrupting the actuator model continuously through a jump's push→deceleration swings. Both bugs are in `simulate()`'s correction loop, independent of which curve `motor::getSaturatedTorqueAtMotorSpeed()` implements — so they predate the 07-20/21 motor-space→joint-space curve swap and likely apply to any run with `simulate_motor_specs: True`, not just this week's. **`07-21-05-15-22` (the takeoff-velocity-curriculum success above) ran on Bug 2's incomplete fix and should be treated as invalid** for torque-usage conclusions — its land/crouch-discovery success is still credited to the curriculum itself, but nothing about torque behavior from that run is trustworthy. Both bugs are now fixed and verified numerically against transition cases.

**`07-21-07-30-57` — ran on Bug 1/2/3's fix; surfaced a fourth bug, now also fixed.** iter.1200: `lim_h` starts advancing. Surfaced the takeoff-velocity curriculum's known unbounded-ceiling gap in practice: `takeoff_vz` has climbed to 2.7 m/s, far more than a low `h_cmd` (e.g. 0.8m) actually needs — under consideration: clip takeoff velocity to 2 m/s, since injecting a mismatched high takeoff speed under a low height command may be confusing the model with a state combination it would never reach on its own. Not yet implemented; unaffected by the torque findings below.

To actually verify the torque fix, added a signed per-joint CSV logger to `debug.py` (`getPerJointStatsSigned()`, new getter plumbed through the full C++→Python stack) so violations can be read as text instead of eyeballing a plot. This run's log showed 11 rows still exceeding their ceiling in the driving quadrant (`same_sign=1`), up to 17 Nm over, one pinned exactly at the URDF's 90.8558 Nm hard limit — all clustered at the Push→Flight transition. **Bug 4:** `getGeneralizedForce()` applies RaiSim's own URDF clamp *internally* before returning, so Bug 2/3's fix — which recovers `pdOnly` by subtracting the previous correction back out of a `getGeneralizedForce()` reading — silently gets a truncated reading whenever the true, uncorrected PD demand exceeds ±90.86 Nm (routine during aggressive push-off, before our own correction has acted). Fixed by computing the PD term from first principles instead (our own tracked gains/target plus a fresh `getGeneralizedCoordinate()` read), never routing through RaiSim's clamped getter at all. This run's torque behavior is explained by, not evidence against, Bug 4 — its `lim_h` progress still stands, but it predates this fix like everything before it. See `claude/summaries/simulate_motor_specs.md` for the full derivation.

That manual-reconstruction fix was itself re-verified and found still wrong (overage grew smoothly with speed — RaiSim's PD controller is "implicit," not the naive explicit formula reconstructed). **Actual fix: raise RaiSim's own URDF actuation limit** (`setActuationLimits()`, once at `create()`, to 1000 Nm) so `getGeneralizedForce()` never truncates in the first place, and let `motor::getSaturatedTorqueAtMotorSpeed()` be the sole real enforcement. Verified on a third CSV: driving-quadrant violations dropped 25→8, no more exact-90.8558 pinning, and the remaining ≤~15 Nm residual is concentrated in one extreme-acceleration window (Push, `ω` climbing 21→29 rad/s in ~0.03s) — assessed as likely finite-timestep discretization lag, not a further logic bug.

Side effect: raising the limit also removed an *accidental* backstop on the braking/regen quadrant (always unclipped by original design), which now reaches 99.7 Nm during Land-phase deceleration. **Two open issues, left for later (not resolved this session):** (1) user wants more time to build a clear mental model of the whole `simulate_motor_specs` fix arc before moving on — four rounds of fixes in quick succession. (2) whether to also clip decelerating/braking-quadrant torque (a symmetric cap is straightforward to add, but would likely be more conservative than real hardware, which typically brakes harder than it drives) — user wants to check papers/ask their mentor before deciding. See `claude/summaries/simulate_motor_specs.md` for full detail on both.

---

## 2026-07-21/22 — MOR/`simulate_motor_specs` fix confirmed clean to end of training; `h_max` increase regresses into the mini-jump pattern again

See `claude/summaries/0721.md` for full detail. `07-21-07-30-57` (the first run trained on the fully-fixed torque-saturation code, Bugs 1-4) is now confirmed clean through the end of training: `h_rate` holds 80-90% through iter.14950, `debug.py` shows torque visibly saturating at 80 Nm (the pre-fix oscillating-past-ceiling pattern is gone), and HAA/hind-HFE show slightly more usage than before — a small, confirmed step on the front/hind torque-asymmetry question (Problem 4), not a full resolution *(fully resolved 2026-07-28 — see that date's entry)*. Takeoff velocity still climbed to 2.7 m/s with no cap of its own; clipping it to 2 m/s remains proposed but unimplemented.

Two follow-up runs then tried raising `h_max` now that the torque model is trustworthy — both regressed into the same high-`lim_h` "mini jump regardless of height command" collapse documented since 07-16/17: `07-21-19-38-17` (`h_max: 1.8`) advances `lim_h` to 0.65 by iter.5000, then collapses once the height command reaches ≈1.45m; `07-22-04-07-12` (`h_max: 1.5`) advances to `lim_h`=0.55 by iter.3700, then collapses at ≈1.35m. Both collapse near the same absolute height despite different `h_max` ceilings — suggesting the trigger may be tied to something around that 1.35-1.45m magnitude itself, not purely the curriculum ceiling. **Open:** whether this is the same root cause as the original 07-18/19 regression (crouch-height-floor blocking the policy's only lever right after a new high `h_cmd` is introduced) or a new failure mode now that torque properly saturates — not diagnosed this session.

---

## 2026-07-22 — `basic_smoothness` isolated as a dominant driver of the mini-jump collapse; RNG/seed mechanics traced (one working theory corrected); smoothness clip + coefficient retune

See `claude/summaries/0722.md` for full detail. New per-step debug.py instrumentation (Push-phase-only, exact coefficient-applied values for `basic_joint_torqueSpeed`/`ph1_push_torque_imbalance_leg`/`_type`/`basic_foot_slip`/`basic_smoothness`) traced a sharp, one-step-only reward crater right at Push→Flight breakaway to `basic_smoothness`: a purely kinematic PD-target-discontinuity penalty that can't distinguish a fast-but-correct deceleration-side target shift (physically necessary for a genuinely high/fast jump) from erratic motion — confirmed at `-16.67` for one step, closing a residual gap that had been wrongly suspected as `basic_foot_slip` alone. This matches a mentor concern from the 0630 meeting notes that was never previously isolated ("smoothness... gets too harsh when it does kick in").

**Synthesized theory for the recurring "mini jump regardless of `h_cmd`" regression** (recurring since 07-16/17, mitigated-not-fixed 07-18/19, recurred again in 07-21/22 even with the fixed torque model): `basic_smoothness` and `basic_joint_torqueSpeed` both independently discourage high-effort/high-jump trajectories — wandb Push-phase mean *and* std for both shrink together right as a run collapses into mini jumps (e.g. torqueSpeed `-1`/`2.5-3` → `~0`/`~0`), the signature of a policy avoiding high-variance/high-risk states entirely rather than a smoothing effect. A third factor (`ph2_flight_vel` becoming harder to track precisely at higher commanded heights, via reduced actuator headroom right at breakaway) is plausible but not yet directly confirmed. This is a mechanistically distinct explanation from the 07-18/19 crouch-height-floor theory for the same symptom — possibly additive, not necessarily competing.

**Mitigation implemented:** `basic_smoothness` raw clip lowered `15.0 → 10.0` in `trainManager.hpp` (recompiled); user separately loosened several related coefficients in `cfg.yaml` (`basic_smoothness` end `-5.0→-1.0`, `basic_joint_torqueSpeed` end `-1.0→-0.8`, `ph1_push_vert_vel_aligned` end `5.0→4.0`, `ph1_push_vert_accel_aligned` `0.3>>0.3→0.4>>0.4`, `ph1_push_torque_imbalance_leg` end `-0.5→-0.4`, `ph1_push_torque_imbalance_type` end `-0.2→-0.4`) — new theoretical smoothness ceiling `-10` (down from `-75`). Rationale: MOR + the fixed `simulate_motor_specs` now enforces the real hardware torque ceiling directly, so penalty terms no longer need to be extreme to prevent unsafe torque usage. **A run with these new coefficients is in progress; results not yet available.**

**RNG/seed mechanics traced in full** (see `claude/summaries/0722.md` for the complete chain): `debug.py`'s seed is always fixed to `0` (default in `RaisimGymVecEnv.__init__`, never overridden), and no reseeding happens between episodes within one session — the whole session is one deterministic, fully-reproducible-on-relaunch chain. **Correction:** an earlier working theory this session concluded the opposite ("seed isn't fixed, so the mentor's fixed-seed initialization-bias concern is resolved") — this was wrong and has been corrected; that concern is still open. Separately (training-time): `trainManager::gen_` is `thread_local static`, so the RNG is shared per-OS-thread, not per-environment (~8-9 envs share one stream at `num_envs=100`/`num_threads=12`), and `VectorizedEnvironment::setSeed()`'s per-env seed increment has an unsynchronized data race in its parallel loop — both noted as real findings, not acted on. *(Judged a non-issue 2026-07-28: user does not consider per-thread RNG sharing/the seed race a real problem, especially once `num_envs` is increased — not planned to be acted on.)*

**Next steps (user's list):** (1) confirm max height reachable under MOR + new tuning; (2) test URDF hard limit raised to 200 with MOR active to see actual torque spikes, reconsider MOR's braking-quadrant limits if needed; (3) add randomized init steps before episode start for real-world-deployment prep; (4) reintroduce a Stand phase gated on jump commands; (5) consider sinusoidal jump-phase embedding; (6) try a 5-frame history window; (7) Raisin install + real-world testing.

**Open issue (carry into the next `basic_foot_slip` tuning pass):** this single-step Push→Flight breakaway spike is structural — it fires once per jump at the last-foot-off-ground instant — not noise or a new regression. Don't mistake it for a problem when retuning the coefficient later.

---

## 2026-07-23 — Height curriculum + flight_vel redesign confirmed effective (1.77m, no local optima); MOR Bug 4 found recurring even at 1000 Nm; widened braking-quadrant MOR implemented

See `claude/summaries/0723.md` for full detail. A genuinely successful session: `07-23-20-10-43` reached a stable **1.77m jump with no mini-jump or land-oscillation collapse anywhere in the whole run** (`lim_h=0.97` by iter.13150), validating three changes together — the finer `0.01m` height curriculum (`advance_delta_h` `0.05→0.01`, `quality_threshold_h` replaced by a height-relative `quality_threshold_h_ratio` of `1/24`, first-rung bootstrap removed entirely), a redesigned `ph2_flight_vel` (ballistic height-predicted tracking — `h_predicted = z + vz²/(2g)`, a genuine ballistic invariant for a rigid body in free flight, not just a simplification — replacing velocity-vs-moving-target tracking; `exp(-155.5·(h_predicted/h_cmd−1)² − 4·horiz_err)·orient_gate`, `k=155.5` calibrated to match the old formula's total reward on two reference trajectories), and the `kSuccessTerminalReward`/`kLandPhaseTimeout_`/`basic_orientation` combination from 07-22 (a first attempt at `kSuccessTerminalReward=100` alongside the new curriculum/flight_vel still hit land-oscillation; reducing to `70` combined with `kLandPhaseTimeout_` `1.5→1.0` and `basic_orientation` `3.0→2.0` finally cleared it). User's own assessment of the height curriculum: the old coarse `0.05m`/bootstrap approach made training abruptly unstable in many cases; the `0.01m` steady-rate advance is a confirmed real improvement, not just a simplification.

**MOR Bug 4 found recurring — even the raised 1000 Nm actuation limit isn't always enough.** Chasing a user-reported >400 Nm `debug.py` reading via the per-joint signed CSV logger found a single control step (step 51) where three joints simultaneously blew past the intended ±80 Nm ceiling (`RF-HFE: -396.5 Nm`, `LF-KFE: 220.6 Nm`, `LF-HFE: -134.4 Nm`) while every neighboring step showed clean ±80 Nm pinning — a one-step, multi-joint, self-recovering signature pointing to a genuine transient raw-PD-demand spike exceeding even the raised 1000 Nm ceiling, reproducing Bug 4's exact mechanism (the "zero-and-read" `pdOnlyVec` capture silently truncating whenever true demand exceeds *whatever* the current actuation limit is — raising the limit only moves the threshold, it doesn't close the gap, since there's still no way to read a genuinely unclamped torque through the public API at any limit). Independently confirmed via Notion run notes and a direct `simulate_motor_specs:False` test: raw torque does peak over 400 Nm with MOR off. Tied to the same underlying mechanism as `basic_smoothness` spikes (KAIST Hound paper's Fig. 11: a sudden action/target jump is simultaneously the cause of torque saturation *and* the direct input to the smoothness penalty — two symptoms of one event, not independently coincidental). **Infrastructure change made to support future testing** (not a fix): the RaiSim actuation limit is now decoupled from `simulate_motor_specs` via a new cfg key `urdf_actuation_limit` (default `1000.0`, always applied regardless of the MOR flag) — previously disabling MOR silently reverted to RaiSim's default ~90.86 Nm limit rather than exposing the true unclipped demand. **Left open, not resolved this session.** *(Resolved 2026-07-28: `urdf_actuation_limit` raised to `10000.0` in `cfg.yaml` — current live config — closes this transient-spike recurrence.)*

**Widened braking/regen-quadrant MOR implemented**, per the KAIST Hound paper's Fig. 3(a) (real motors have a wider operating region in the braking/regen quadrants than driving, due to back-EMF headroom): `motor::getSaturatedTorqueAtMotorSpeed()` (`robotParameter.hpp`) now uses one continuous, symmetric curve — flat `+80 Nm` to `20 rad/s`, taper through `0` at `30 rad/s` (driving, unchanged), continuing to `-80 Nm` by `40 rad/s` (new widened braking bound), flat beyond — calibrated to exact user-specified points, exposed as a shared function so `basic_joint_torqueSpeed`'s reward uses the identical curve as the physics clip (driving/braking branches, deadband-based scaling in the braking direction so the `80 Nm` peak always scores `raw=10` regardless of speed/quadrant). New Land-phase terminal (`kLandPhaseTimeout_`, `jumpDoneReason_=8`) added alongside the reward retuning above.

**Open, explicitly unresolved: does the smoothness penalty actually teach the network to violate MOR less, given enough iterations?** Per Notion run notes: *"We didn't have enough iterations to see if the smoothness penalty works and reduces MOR violation. std of smoothness penalty was actually growing."* A detailed conceptual discussion this session worked through why this is an empirical question, not guaranteed by the reward design: PPO trains on advantage (return minus the critic's learned baseline), not raw discounted return — whether the network refines toward smoother commands over more iterations depends on whether exploration actually samples a smoother alternative achieving an equal-or-better outcome, mirroring the KAIST Hound paper's Fig. 12 (violation ratio rises then falls over training). Not yet confirmed either way. *(Answered 2026-07-28: confirmed **no** — smoothness does not teach reduced MOR violation, which is why its coefficient was down-tuned; `basic_joint_torque`/`basic_peak_pdTorque` were introduced instead specifically to do this job, and are confirmed effective at it. See that date's entry.)*

**Next steps (user's own list of ideas, not fixed milestones):** (1) confirm smoothness reduces MOR violation given more iterations, via `simulate_motor_specs:False` in debug.py; (2) FSM/observation redesign — a jump-toggle bit + 2-bit sinusoidal-style phase embedding (`stand=(0,1,0)`, `push=(1,0,1)`, `flight=(1,-1,0)`, `land=(1,0,-1)`), toggle switching `1→0` automatically after a fixed hardcoded time rather than via contact detection, addressing the no-contact-sensing deployment constraint; (3) RSI change to include Stand phase again, specifically to train the Land→Stand transition; (4) initial-state randomization for Stand once the full cycle is learned (or carrying over final Land states directly into the next episode's init, approximating consecutive jumps), plus mentor's suggestion of some actor-inactive physics-only initial steps; (5) final actor training run with increased `num_envs` and many iterations; (6) Raisin deployment.

---

## 2026-07-24 through 07-28 (in progress) — MOR/asymmetry root-causing → reward redesign → early-training discovery-sparsity fix

See `claude/summaries/0727.md` for full detail, including the 07-24/25/26 run history (previously missing from
this file) that motivated the redesign, the user's full per-term design rationale, and the Korean-language
07-26 brainstorm notes.

**07-24/25/26 findings that drove the redesign:** `07-24-10-46-05` (h up to 1.4m): with `simulate_motor_specs:
False`, torque genuinely exceeds the intended limit above a certain height and the robot tilts to one side —
smoothness/torque-speed penalties alone weren't containing real MOR violation. `07-25-02-03-53`: confirmed
hind-leg joint-angle/GRF asymmetry (one hind leg reaches back properly, the other doesn't). `07-26-03-09-26`:
long crouch-too-low local-optimum stretch (iter.7000–24000, recurring near end of training); close-out
brainstorm concluded smoothness doesn't discourage *sustained* MOR violation (only the entry into it), and
directly proposed most of the 07-27 reward changes below.

**07-27 reward redesign** (`trainManager.hpp`/`cfg.yaml`, see `claude/summaries/0726.md` for the mechanical
diff and `0727.md` for rationale): re-invited `basic_joint_torque`/`basic_joint_speed` (mean-based efficiency
penalties) + new `basic_peak_pdTorque` (pre-saturation PD-demand penalty, targets sustained MOR violation
specifically, which smoothness can't); `basic_smoothness` coefficient lowered since it no longer needs to
carry MOR suppression; new `basic_joint_symmetry` (joint-angle-based, targets the hind-leg asymmetry finding);
`ph1_push_torque_imbalance_leg`/`_type` commented out to test whether balanced torque emerges naturally under
MOR — **leg turned out unnecessary, but `_type` did not: removing it correlated with HAA outward motion
disappearing**, so the revised conclusion is `_type` should be re-enabled, `_leg` can stay off; `vert_vel`/
`accel` push rewards reclipped against `vzRequired` (the ballistic velocity needed for the current height
command) instead of fixed clips, so their ceiling scales consistently with the height curriculum; `gc_push_`
retuned to match the pose policies converge to on their own anyway; foot contact added to critic obs
(redundancy with GRF still undecided).

**07-27 run sequence — discovery-sparsity failure loop, then two fixes:** `07-27-05-34-11` (everything above
at once): no push discovery. `07-27-05-43-53` (zeroed `basic_peak_pdTorque` alone): still no push discovery —
ruled out as the sole cause. `07-27-06-06-25` (lowered `basic_joint_symmetry` `-4.0→-1.0`): **push discovery
confirmed** — symmetry was (at least) one real blocker at full strength from iter.0. `07-27-06-22-17` (also
moved `basic_peak_pdTorque` onto a new, much slower dedicated `pd_torque` curriculum instead of
`near_zero_start`): crouch+push discovered by iter.6900, `lim_h` advanced to 0.71 by iter.19800 (terminated
early at iter.20700 for time, not failure); confirmed `basic_peak_pdTorque` genuinely reduces real MOR
violation (checked with `simulate_motor_specs:False`); open, undiagnosed 4300-iteration `lim_h` plateau at 0.01
partway through.

**07-28-00-09-30 (ongoing):** zeroed `basic_joint_symmetry` entirely on top of `07-27-06-22-17`'s config to
isolate its early-training cost — crouch+push discovery dropped from iter.6900 to **iter.450** (~15x faster),
confirming symmetry (not just pdTorque) was suppressing early discovery. `lim_h` starts advancing at iter.1700,
but an undiagnosed accuracy plateau/degradation keeps it stuck at 0.02 through at least iter.3200. Still
running as of session close.

**User's updated framing (2026-07-28):** the plan to revert the whole 07-27 batch (per `0726.md`'s two revert
paths) is **shelved for now** — the 07-27/07-28 sequence shows the redesigned rewards work once each new
penalty's early-training curriculum pacing is softened individually (`basic_peak_pdTorque` → dedicated
`pd_torque` curriculum; `basic_joint_symmetry` likely needs the same treatment, TBD). Work continues as
incremental tuning on the current code, not a rollback.

**07-28 implemented fixes (confirmed by `07-27-01-41-34` below), see `claude/summaries/0727.md` for full detail:**
(1) `quality_threshold_h_ratio` `0.041667→0.04` (loosened the height-success tolerance slightly; superseded by
(3) below within the same session). (2) `pd_torque` curriculum renamed `slow`; `basic_joint_symmetry` moved
onto it at `0.0>>-1.0` (was `near_zero_start`, then briefly zeroed for the `07-28-00-09-30` isolation test);
`ph1_push_torque_imbalance_type` revived at its unchanged `0.0>>-0.4` (`_leg` stays retired) since
`07-27-06-22-17` showed it's not fully redundant with `basic_joint_symmetry` (HAA outward motion vanished
specifically when `_type` was off); `runner.py`/`debug.py` wandb/printout lists updated to match. (3) Height
success window redesigned in `commandCurriculum.hpp`: replaced the flat `quality_threshold_h_ratio` with a
fixed takeoff-velocity tolerance (`quality_threshold_h_vel: 0.2` m/s) converted to an asymmetric height window
via the same ballistic model `trainManager.hpp`'s `vzRequired` uses (`v_required = sqrt(2g(h_cmd-0.57))`,
window `= [(v_required∓0.2)²/2g + 0.57]`) — window widens at higher `h_cmd` (e.g. ≈[0.76,0.84] at 0.8m,
≈[1.51,1.69] at 1.6m) since `h(v)` is convex. All three recompiled clean; next run will be the first test of
the combination.

**Follow-up run `07-27-01-41-34` — combination validated; new push-oscillation local optimum found above
h_cmd≈1.15m.** See `claude/summaries/0727.md` for full detail. This is the first run on the above three-item
combination. **Confirmed working as intended:** `lim_h` starts advancing at iter.850 (slow-curriculum pacing fix
holds — resolves the `07-28-00-09-30` `lim_h` plateau/accuracy-degradation open item), `basic_peak_pdTorque`
reduces real MOR violation (checked via `simulate_motor_specs:False`), and the new velocity-derived
height-quality window behaves appropriately. **Crouch-too-low local optimum still appears (iter.5700, self-escapes
within ~2000 iterations)** — per user (2026-07-28), this termination is judged necessary/correct, not a bug to
remove; possible future tuning (raising the terminal coefficient, or adding a dedicated penalty for body height
close to the 0.2m floor) is noted but deliberately deprioritized for now. **New problem:** from iter.7450, `lim_h`
reaches 0.64 then `h_rate` drops to zero — a push-oscillation local optimum specific to height commands above
~1.15m, first discovered around `h_cmd=1.44`, which then contaminates already-mastered lower height commands too
(`h_rate_below_ceiling` falls to ~0.4–0.5 from iter.18000 onward). 1.15m is the observed breaking point between
reliable jumping and this trap — suspected (2026-07-28) to be driven by `basic_peak_pdTorque`'s raw penalty
growing large enough (up to 50, ~103 Nm pre-saturation demand) to dominate/destabilize Push; mitigation applied
same day (see below) but not yet run-validated.

---

## 2026-07-28 (cont.) — `basic_peak_pdTorque` clip lowered 50→15; status triage closing out several long-standing open items

**Code change:** `basic_peak_pdTorque`'s clip lowered `50 → 15` in `trainManager.hpp` (the `record()` call, the
driving-quadrant zero-ceiling degenerate case, and its comment) and `cfg.yaml`'s inline doc, as a direct
candidate fix for `07-27-01-41-34`'s new push-oscillation local optimum above `h_cmd≈1.15m` — 15 corresponds to
~91.8 Nm pre-saturation demand, vs. 50's ~103 Nm, so a single joint's raw penalty can no longer keep growing all
the way to that point before capping. Recompiled clean. **Not yet run-validated.**

**Status triage (user, 2026-07-28)** — closing out several items that had accumulated stale "open"/"unresolved"
framing across recent entries above (see inline `*(...)*` annotations added retroactively at each):

- **`07-28-00-09-30`'s `lim_h` plateau/accuracy degradation** — resolved by the new velocity-derived `h_rate`
  evaluation window (`quality_threshold_h_vel`), confirmed in `07-27-01-41-34` above.
- **Crouch-too-low local optimum recurring** — not a bug; the termination itself is judged necessary. Left as-is
  for now; possible future tuning (larger terminal coefficient, or a dedicated near-floor penalty) noted but
  deprioritized.
- **`basic_foot_slip`** — its original motivating premise was wrong (the Push→Flight breakaway reward dip it was
  built to explain was actually `basic_smoothness`, diagnosed 07-22/0722.md, not foot slip). The term itself is
  not mandatory but is harmless, so it stays as-is; not a priority.
- **Whether `basic_smoothness` teaches reduced MOR violation (open since 07-23)** — answered: **no, it doesn't.**
  That's why its coefficient was down-tuned. `basic_joint_torque`/`basic_peak_pdTorque` were introduced
  specifically to do this job instead, and are confirmed effective (see `07-27-06-22-17`/`07-27-01-41-34`).
- **Braking/regen-quadrant clip** — stays unclipped as-is; user will separately ask their mentor before deciding
  whether to add a symmetric cap. Not urgent.
- **Front/hind HFE torque asymmetry (Problem 4, open since 07-06/07-07)** — resolved: the asymmetry is an
  inevitable consequence of the robot's own geometry, but is properly handled by the MOR torque constraint
  itself, which teaches the policy to draw on all joints up to their limit once a height command demands it.
  No longer treated as an open reward-design problem.
- **MOR Bug 4 recurring even at the 1000 Nm actuation limit (open since 07-23)** — resolved: `urdf_actuation_limit`
  raised to `10000.0` in the live `cfg.yaml`.
- **RNG/seed-sharing (`thread_local` `gen_`, `VectorizedEnvironment::setSeed()` race, open since 07-22)** — judged
  a non-issue, especially once `num_envs` is increased further; not planned to be acted on.

**Next planned direction (not yet started):** move on to (1) the sinusoidal/continuous phase embedding for the
critic (replacing the current 2-bit Gray code), (2) reintroducing a Stand phase to RSI, and (3) initial-state
randomization — the three items carried over from the 07-10 mentor-feedback list and 07-23's next-steps that
have been deferred the longest.

---

## 2026-07-28 (cont. 2) — Jump-toggle / RSI-Stand-reintroduction / sinusoidal-phase redesign, fully implemented

See `claude/summaries/0728.md` for full detail (code/cfg comments tag this work "07-29" — a mid-session
date-rollover mistake, not a separate day). Picks up all three "next planned direction" items above except
initial-state randomization (still deferred) and closes out a design review of `claude/prompts/jumpPhase_revised.md`.

**Design, reached via review + iteration:** a **jump toggle** — a bit that flips false→true the instant a jump
command fires and back to true→false after a fixed 3.0s (confirmed sufficient via a typical-duration
re-derivation: push<0.8s + flight~1.0s@h_max=1.8m + land~0.5s = 2.3s typical, 1.75s of slack even at a
worst-case-but-successful 1.25s push) — given directly to the **actor** (and thus the critic, via the shared
`valueOb` head), unlike ground-truth phase, since it's genuinely deployable (no contact sensing needed). The
critic's 2-bit Gray-code phase label is replaced by a **sinusoidal embedding** (`(cosθ,sinθ)` at
stand/push/flight/land, radius 1 — confirmed a smaller radius wouldn't help, since per-dimension obs
normalization rescales it away regardless). **Stand is reintroduced as an RSI start phase** (reversing 07-15),
with `no_jump_prob=5%` (post-`lim_h`-advance only) and a pre-/post-advance jump-command-delay split
(1.0–1.5s / 0.5–1.0s). Success requires **phase==Stand AND the toggle just switched to 0** — not toggle-expiry
regardless of phase — and **Land-init episodes must additionally complete a second, self-initiated cycle**
(their first, RSI-inherited cycle doesn't count, via a new `toggleCycleEarnsSuccess_` flag); a toggle expiring
while still in Land is a neutral, zero-reward ending (new `jumpDoneReason_=9`, replacing the retired
`kLandPhaseTimeout_` penalty terminal). `max_time` raised `4.0→5.6` (worst-case Land-init double-cycle timing is
5.5s pre-advance; 5.6 leaves a small margin rather than sitting exactly on that ceiling, per this project's
history of exact-boundary float bugs). Curriculum success/height stats now evaluated from both Stand-init and
Land-init episodes (excluding no-jump episodes).

**Implemented across:** `raibotController.hpp` (`CMD_DIM` 4→5, jump toggle added to `cmdCurrent_`),
`Environment.hpp` (wiring), `trainManager.hpp` (new toggle state machine — `updateJumpToggle()` — plus RSI/FSM/
terminal changes described above; Push-start RSI's pre-existing `pushStartFromStandPose_`/`kPushStandFrac_`
50/50 stand/crouch split was briefly dropped then reinstated same session — push-from-stand isn't redundant
with genuine Stand-start, it's extra crouch-from-standing practice volume during the bootstrap window; the
toggle-timer pre-seed differs by branch, 0/0.35/0.6/2.0s for push-from-stand/push-from-crouch/flight/land),
`cfg.yaml` (`max_time`, `jump_command`, `rsi.phase_ratio`),
and `debug.py`/`tester.py` (reason-code display). Recompiled clean.

**Open:** none of this has been run yet — first training run under the new design is the next step.

## 2026-07-29 — Land->Stand made toggle-driven; debug.py forced-start-phase; phaseWeight/phase_ratio retune; land-init stall diagnostics; continuous jump-command signal

See `claude/summaries/0729.md` for full detail.

Land->Stand transition redesigned to be driven by exactly one thing — the jump toggle expiring — firing
**unconditionally** regardless of foot contact; `landingStableDuration_>=0.5` is now purely a classifier at that
instant (not-stable → real penalty terminal, `notStableInToggle_`/reason 9, no longer 0728's neutral/zero-reward
exit; stable+`toggleCycleEarnsSuccess_` → success; stable+first-inherited-cycle → continue into Stand).
`updateJumpPhase()`'s now-redundant `phaseTimer_`-freeze/`!jumpToggle_` guard removed as dead code given the
toggle/phase invariant. Added a persistent forced-RSI-start-phase override (`setForcedStartPhase()`, wired
end-to-end into `debug.py`'s `p<val>+Enter` field) for targeted land-init debugging. Retuned `basic_haa/hfe/kfe_pos`'s
Stand `phaseWeight` back `10x→1x`, and `rsi.phase_ratio`'s land slice `0.1→0.15` (stand held at 0.15). Confirmed/
finalized curriculum-eval population as Stand-init + Land-init unconditionally (no `lim_h`-advance gating, no
height-quality skip for land-init — both superseded once the success-condition fix populated `maxBodyHeightAchieved_`
properly for land-init); added per-population `_land`/`_stand` wandb stats alongside the combined ones.

Extended diagnosis of a land-init (and, at a lower rate, stand-init) push-stall pattern: episodes stall at
~0.45-0.46m — above `kCrouchLatchHeight_=0.40`, inside a genuine reward dead zone where neither `ph1_push_crouch`
(descent-only) nor the `_aligned` terms (gated on crossing 0.40) fire — and time out. Working theory adopted: a
flat binary jump-toggle bit combined with multi-phase RSI, without ground-truth phase, is a confusing signal for
the actor. **Implemented fix:** `getJumpToggle()` changed from flat 0/1 to a continuous signal decaying linearly
1.0→0.0 over `kJumpToggleDuration_` (3s) — purely observational, no FSM logic touched (verified every internal
use of `jumpToggle_` is a strict bool). Recompiled clean.

**Open:** none of this session's changes (Land->Stand redesign, phaseWeight/phase_ratio retune, continuous
jump-command signal) have been run yet; whether the continuous signal actually fixes the stall pattern is
untested. `CLAUDE.md`'s FSM table still describes the pre-toggle, stability-driven Land->Stand condition — stale.

---

## 2026-07-29 (cont.) — Continuous jump-command signal confirmed working; RSI ratio retune; initial-state-rand split into land/stand/push-from-stand schemes

**Run result (user-reported):** a test run on the 0729 toggle-driven-Land->Stand + continuous jump-command-signal
combination (pre-dating the changes below) showed `lim_h` advancing steadily with `h_rate` holding above 0.9 —
confirming the working theory from the previous entry (a flat binary jump-toggle bit combined with multi-phase
RSI, without ground-truth phase, was the confusing signal behind the land-init/stand-init push-stall pattern; the
continuous 1.0→0.0 decay signal resolves it). Run ended early (by choice, not failure) to move to the next
iteration below; full validation still pending the next run's results.

**RSI ratio retune:** `rsi.phase_ratio` `[0.15, 0.5, 0.2, 0.15] → [0.15, 0.55, 0.15, 0.15]` (stand/push/flight/land).
`kPushStandFrac_` (`trainManager.hpp`) `0.6 → 0.5` so the push slice splits evenly — with the new ratio this gives
a straight **27.5% push-from-stand / 27.5% push-from-crouch** of all episodes (was 30%/20%), alongside 15%
stand-init, 15% flight-init, 15% land-init.

**Initial-state randomization split into three distinct schemes** (`reset_env()`'s `applyInitialStateRand` block),
in two steps this session:

1. First pass — split land-start from stand-start/push-from-stand: land-start keeps the original scheme (full
   roll/pitch/yaw axis-angle tilt, std 0.1 rad; symmetric gaussian joint noise, std 7°) unchanged. Stand-start and
   push-from-stand both switched to yaw-only orientation (roll/pitch held exactly level) and a new joint-noise
   scheme: HFE/KFE uniform in `[-7°,+7°]` (bound, not gaussian std), HAA uniform **outward-only** in `[0°,+7°]`
   (never inward) — sign per leg matches the existing flare convention (LF/LH outward=+, RF/RH outward=-).
2. Second pass — stand-start given its own tilt back, separate from push-from-stand: stand-start now also gets
   roll/pitch axis-angle tilt, but at a smaller std (**0.05 rad**, vs. land-start's 0.1 rad) plus full yaw.
   Push-from-stand stays yaw-only, roll/pitch held exactly level. The joint-noise scheme from step 1 (HFE/KFE
   ±7° uniform, HAA outward-only) is unchanged for both stand-start and push-from-stand.

Net effect: three distinct orientation schemes now coexist — land-start (tilt std 0.1 + yaw, old joint noise),
stand-start (tilt std 0.05 + yaw, new joint noise), push-from-stand (yaw only, new joint noise). All changes
recompiled clean after each step.

**Open:** results of the run launched on the initial-state-randomization changes not yet available — user will
report back. Still to confirm: whether the continuous jump-command-signal result holds up over a full run (not
just the early-terminated test), and whether the new stand-init/push-from-stand initial-state-rand scheme helps
or hurts relative to the old uniform-for-all-three-branches scheme it replaced.

---

## 2026-07-30 — debug.py diagnostic overhaul finds a real HFE/KFE pos-penalty bug; h_max=1.6 reached, h_rate=0.94 final; height-incentive local optimum diagnosed (full detail: `claude/summaries/0730.md`)

A chain of debug.py bugs (print-timing mismatch between pre-step `vobs` and post-step reward values; a
mis-fix that called `env.observe()` twice per step and silently desynced the shared RNG domain-randomization
stream, briefly making a checkpoint's *displayed* behavior look worse than it was without the model itself
changing; a resulting array-length crash) were found and fixed, replacing the vobs-based state readout with new
side-effect-free direct getters (`getBodyState()`/`getJointAngles()` + `last*` variants) and exposing the exact
`vzRequired` gating threshold (`getVzRequired()`) and the full set of active Push-phase reward terms in debug.py's
per-step print. None of this touched `runner.py` or training itself.

That tooling directly enabled finding a real bug: `basic_hfe_pos`/`basic_kfe_pos` measure deviation from the
Push-phase target pose (`gc_push_`, the crouch), but the step right before takeoff — maximally extended leg — is
by construction the pose *furthest* from that target, so the penalty spiked hardest exactly when the push should
have been paying off. This was the actual mechanism behind the `CROUCH_TOO_LOW` local optimum a 07-30-18-13-18 run
hit at iter.4900–12000 (phaseWeight retuned twice this session — uniform 5x, then Stand1/Push3/Flight5/Land1;
`initial_state_rand`'s curriculum switched `correction`→`near_zero_start`; `rsi.phase_ratio`→`[0.2,0.5,0.1,0.2]`).

**Fix:** `basic_hfe_pos`/`basic_kfe_pos` raw values clipped at 0.4/0.8 in Push phase only (≈-2.8 total penalty
against their -7.0/-3.5 coefficients; Stand/Flight/Land unaffected); `basic_smoothness`'s raw clip lowered
10.0→5.0 (all phases — smoothness spikes for the same reason, abrupt PD-target reversal at takeoff).

**Run 07-30-22-42-10 "1.6m jump" — completed.** iter.1500 `lim_h` advancing (land discovery in flight-init
episodes was late, likely from flight's reduced 10% RSI share — not judged urgent); iter.8500 `lim_h` reached
0.8; reached `h_max`=1.6 successfully. **iter.11200–26200: `h_rate` collapsed near zero** (while
`h_rate_below_ceiling` held >0.8) — `CROUCH_TOO_LOW` local optimum isolated to near-ceiling h_cmd (1.4–1.6m)
specifically, while lower commands kept jumping properly. **iter.26200 on: recovered** (with a further dip to
~0.5 for ~2000 iters along the way); **training ended at `h_rate`=0.94**.

**Diagnosis (discussion only, no code changes yet):** not one bad term — for high jumps, many cost terms spike
together (`peakPdTorque` saturating, `smoothness` from abrupt takeoff deceleration, `hfe_pos`/`kfe_pos` from more
dynamic extension — including in Flight right before landing, -4 to -6 there — `roll_pitch` from flight rotation
the robot recovers from but still gets penalized for) while the terms meant to reward a *harder* jump
(`vert_vel`/`vert_accel`/`flight_vel`) barely scale with h_cmd, since required takeoff velocity for 1.5m vs.
1.6m differs by only a few percent. Confirmed independently: `kSuccessTerminalReward` is a flat `70.0` constant
(`trainManager.hpp:1824`), completely height-independent — there is currently **no reward-side incentive that
scales with jump height at all**, only cost-side terms that do. Past some height, `crouch_too_low`'s fixed
zero-variance terminal penalty becomes a dominant strategy over an escalating-cost, flat-reward high-jump
attempt — correct PPO behavior given the actual objective, not a training bug.

**Four options weighed, undecided as of session end:** (1) reduce/clip the height-scaling penalties further —
user's own assessment: just relocates the crossover height, would recur at a higher `h_max`; (2) reduce `h_max`
back to ~1.5 — safer but caps discovery rather than finding the true achievable max; (3) bidirectional
curriculum — let `lim_h` retreat, not just advance, if a height starts reliably hitting crouch-too-low (feasible:
`jumpDoneReason_`/height pairs are already collectable per episode); (4) add a reward that scales with achieved
height (event or dense, gated on landing within the quality-rate window) to restore a height-scaling incentive.
My input: 1/2 don't fix the root cause; 3 and 4 aren't competing — 4 is the actual fix (restores the missing
height-scaling incentive; scaling `kSuccessTerminalReward` by h_cmd would be the minimal version), 3 is
worthwhile curriculum-hygiene regardless (a monotonic-only curriculum has no recovery mechanism). Recommended
4 first, 3 as a standing safety net, skip 2, treat 1 as at most a minor supplement. **Nothing implemented from
this discussion — decision deferred to next session.**

---

## 2026-07-31 — Crouch-termination mechanism diagnosed (majority-mode gradient capture); three reward/penalty redesigns implemented, none run yet (full detail: `claude/summaries/0731.md`)

Long diagnostic session picking up `07-30`'s open collapse question, followed by three concrete implementations —
nothing run yet, that's next session's job.

**Diagnosis, arrived at jointly and confirmed against real data (not just plausible reasoning):** the
15000-iteration `CROUCH_TOO_LOW` collapse near `h_max` isn't "crashing looks better than succeeding" — real
episode-log totals show a completed 1.6m jump nets ~5x a crash's return, ruling that out directly. The actual
mechanism is **majority-mode gradient capture**: PPO's gradient each iteration is a sample-weighted average over
whatever's currently in that iteration's rollout (no replay buffer — the critic only ever sees the current
batch), and a full-height jump has little local gradient room left (already fighting a dense, mutually-competing
penalty structure near several hard constraints), while crouch-termination — simpler, less constrained — has
real, easy, monotonic local gains available for a while, so it can win gradient share by sample-count even with
a far lower ceiling. Once it exhausts its own local slack, its gradient pull weakens and the persistent (never
fully extinguished) full-jump gradient wins back the majority, restarting the loop in the helpful direction.
**Confirmed via wandb**: `PPO/value_function` spiked 500→1500 exactly at the iter.11260 transition (bimodal-
outcome shock to the critic's fitting target); `PPO/surrogate` swung unusually wide in the same window
(corrupted advantage estimates, not a trust-region blowup — `learning_rate` never moved); a 500-iteration
partial-recovery-then-relapse (`h_rate` 0→0.1-0.3→0) is a real, not-yet-self-sustaining escape attempt, not "no
progress." **Falsification check (user's own):** `ph1_push_crouch` and `basic_kfe_pos` mean/std show a pattern
specific to the collapse window, not explained by generic motion-quality drift elsewhere — traced to a real
mechanism: `kfe_pos`'s Push-phase raw value is clipped (`07-30` fix), so once a crouch passes that clip,
descending *further* costs nothing more in `kfe_pos` penalty while `push_crouch` (uncapped at the time) kept
paying more for continued descent — a structural incentive to over-crouch past exactly that threshold.

**Implemented, addressing the diagnosis directly (all recompiled clean, `cmake`+`make -j$(nproc)`, none run):**
1. `basic_haa_pos`/`hfe_pos`/`kfe_pos` Push-phase `phaseWeight`: `3.0 → 1.0` (Stand/Push/Land now all 1x, Flight
   still 5x) — pushes the clip's saturation point deeper, narrowing the free-to-overcrouch window.
2. `ph1_push_crouch` reshaped: old `max(0, prevHeight-height)` (uncapped, proportional to descent speed) →
   `min(0.7, -gv_[2])` (same descent-speed proportionality, now capped at 0.7 m/s) — removes the other half of
   the over-crouch incentive. `cfg.yaml` coeff `100.0>>100.0 → 1.0>>1.0` to match the new raw scale. Dead
   `prevBodyHeight_` state removed.
3. `basic_peak_pdTorque` fully redesigned across several iterations (URDF-limit anchoring, a symmetric-quadratic
   mirror explored and rejected — diverges to −∞ past its peak, a real exploit risk given the negative
   coefficient — landing on a linear-in-τ curve mirrored 180° about its own pivot): `raw(τ)=alpha·(exp(τ/scale)-1)`
   for `τ≤80`, `10-alpha·(exp((160-τ)/scale)-1)` for `τ>80`, `alpha=0.0082258268`, `scale=12.47746611`. The
   mirror gives exact value+slope continuity at the pivot for free (geometric property of point-reflection) and
   — because the underlying curve is linear, not quadratic, inside the exponent — **converges** (not diverges)
   to `~10.0082` past `τ=160`, so **no clip is needed anywhere**, unlike every prior version of this term.
   Verified against five user-specified `(τ, speed)` conditions spanning both driving and braking quadrants that
   the *existing* `tauEff` normalization logic needs no changes — all five land exactly on the curve's four
   calibration points (`tauEff ∈ {0,60,80,160}`). Also removed both old hardcoded degenerate-case branches
   (`ceiling<1e-3`/`headroom<1e-3`, previously pinned to a literal that had silently drifted out of sync across
   two prior recalibrations) in favor of an epsilon floor that lets `tauEff` grow naturally — `rawAtTauEff()`
   handles arbitrarily large `tauEff` gracefully with no special-casing needed.
4. `ph2_flight_height_cleared` (new reward, targets the *different* mini-jump/height-undershoot local optimum,
   not crouch-termination — confirmed it's recorded as exactly 0 for every crouch-terminated episode since it's
   Flight-phase-only) implemented, then commented out at user's request pending analysis of runs that predate it.
5. `jumpDoneReason` `9→8` renumbering (freeing the gap left by the already-retired old land-timeout reason) and
   cleanup of several stale `kLandPhaseTimeout_` comment references, one of which had drifted to claim the
   toggle-expiry terminal "ends neutrally" (it's a standard penalty terminal like any other).

**Discussed, not implemented:** raising `num_envs` (100→200/400, already on the user's own roadmap) as a
complementary noise-reduction measure — a binomial-variance argument shows the ~40 ceiling-command episodes per
iteration at `num_envs=100` make the "unlucky iteration that seeds the cascade" scenario meaningfully more likely
than at 400; also, since PPO's 32 gradient steps/iteration are fixed regardless of `num_envs`, more envs directly
lowers per-step gradient variance via larger minibatches, not just via eval-stat smoothing.

**Open issues:** nothing run yet — next session's priority is a training run combining all of the above, watching
specifically whether the `h_cmd≈1.6m` collapse pattern recurs and, if so, resolves faster. A front/hind leg
HFE+KFE reversal-*timing* lag (not just the known magnitude gap) was noticed in one log comparison, not yet
investigated. A 15-step reward dead-zone (`vert_vel`/`vert_accel`/`crouch` all exactly zero, right after the
crouch latch but before `vz` turns around) was identified but not addressed.

## 2026-07-31 (cont., 2026-08-01) — `basic_smoothness` clip found to be the real cause of flight-init land-discovery
becoming stochastic; `num_envs` raised to 400; full detail: `claude/summaries/0731.md`

Continuation of the same diagnostic thread. Flight-init episodes (RSI straight into Flight, never visit Push)
suddenly stopped finding Land. Investigated and **ruled out** `basic_peak_pdTorque` as the cause: computed the old
(clip=15) vs. new (unclipped, self-bounding) curves point-by-point and found the new curve reads *lower* at every
`tauEff` value — never harsher in peak magnitude. Also ruled out `flightTooShortFail_` (structurally exempted for
flight-init episodes) and the `07-29-21-53-33` checkpoint's initial-state-rand scheme (identical to current except
a `near_zero_start`-scaled magnitude multiplier added `07-30`, unrelated to this question).

**User's own finding, confirmed by direct test:** `basic_smoothness`'s raw-value clip, progressively tightened
`20.0→10.0→5.0` across `07-27→07-30`, was the actual cause. Reverting the clip to `20.0` produced Land discovery
at iter.250. Diagnosis (user, verbatim): *"the problem isn't the magnitude itself. The gradient signal between
more abrupt motions and more smooth motions has to be alive. Clipping completely gets rid of this signal."* — a
hard clip zeroes the gradient for every step above threshold, removing exactly the signal early motion discovery
needs to tell "worse" from "much worse." Treat this as a general caution for this project's other clipped-penalty
terms, not a one-off. **Implemented:** clip left at `20.0` (user's own edit); `cfg.yaml` coefficient
`basic_smoothness: -2.0 → -0.5` to compensate for the wider clip range.

**`num_envs`: 100 → 400** — implemented (user, directly in cfg.yaml), the noise-reduction measure discussed but
not implemented in the prior session.

**Detour, fully backed out:** `ph0_stand_pose`/`ph3_land_pose` (revived the pre-`05-02` `ph0_prep_nominal_pose`/
`ph3_land_nominal_pose` exponential-proximity-to-pose reward, `k=5.0`, targets `gc_init_`/`gc_land_`, `correction`
curriculum flat `1.0>>1.0`) were implemented, recompiled, then fully deleted same session (via an interim
commented-out state) once they weren't going into the upcoming test run. Net effect on the codebase: none.

**Also live-edited this session:** `v_takeoff_start` (Flight-init RSI takeoff speed) `1.0 → 0.5`, testing whether
the starting speed itself was too demanding for land discovery; `advance_vz` was briefly tried at `0.05` then
reverted to `0.1` (net unchanged).

**Open issues:** still nothing run. Next training run needs to combine: the prior session's three
crouch-termination fixes (`phaseWeight` 3→1, `push_crouch` reshape, `basic_peak_pdTorque` redesign), this
session's `basic_smoothness` fix, `num_envs=400`, and `v_takeoff_start=0.5` — and specifically watch both whether
the `h_cmd≈1.6m` `CROUCH_TOO_LOW` collapse is avoided and whether learning stays steady throughout, not just
whether Land is discovered at all. `basic_peak_pdTorque`'s "removes the flat zone above ~92 Nm" mechanism was
never independently confirmed or denied — low priority unless the smoothness fix alone doesn't fully resolve
flight-init land discovery. All other `0731` open items (`ph2_flight_height_cleared` disabled, front/hind
HFE+KFE reversal-timing lag, post-crouch-latch reward dead-zone) carry forward unchanged.

---

## 2026-08-01 (cont. 3) — `basic_peak_pdTorque` → `basic_MOR`: redesigned to a saturating exponential (ceiling 20)
after diagnosing the prior curve's gradient collapse above tauEff~100; old run killed, fresh detached run launched
(full detail: `claude/summaries/0731.md`)

**Diagnosis:** the `08-01` self-bounding exp-mirror curve (`raw(80)=5`, converging to `~10.0082`) has a slope that
collapses almost immediately past 80 — 0.402 at tauEff=80 down to 0.016 at 120, 0.003 at 140 — so >90% of the
total penalty is already banked by tauEff=100 with almost no gradient left distinguishing "somewhat over MOR" from
"wildly over." This reproduces the same failure mode a hard clip has: once a policy drifts past ~100-110, there's
no pushback pulling it back down, letting sustained MOR violation persist (ties into this file's majority-mode-
gradient-capture / crouch-termination diagnosis from the prior entry).

**Redesign, arrived at over several iterations:** a quadratic-above-80 form was rejected (ever-growing gradient
correctly avoids collapse, but user wanted a bounded/converging curve instead). A user-proposed 3-parameter
mirrored-exponential form aiming for `raw(80)=0, raw(90)=5, converge to 10` was found to be internally
inconsistent as first written (forces the true asymptote to `2·alpha+10`, not 10, unless alpha=0 — which then
breaks the other two anchors); solving it literally gave `alpha≈32, scale≈143`, asymptote `≈74`, not 10. A one-sign
correction fixed it: `10 - alpha*exp((P-tauEff)/scale)` converges to exactly 10 for *any* alpha/scale, and only the
product `alpha·exp(P/scale)` is identifiable — `P` collapses to a free reparameterization, reducing the whole
thing to `raw(tauEff) = 10*(1-exp(-(tauEff-80)/scale))`, `scale=10/ln(2)`. **Final version, ceiling raised 10→20**
at user's request specifically to retain more gradient at high violation (same anchors `raw(80)=0, raw(90)=5`):
`raw(tauEff) = 20*(1-exp(-(tauEff-80)/34.7602665))` for `tauEff>80`, else 0 — ~9.5x more gradient retained at
tauEff=140 than the ceiling-10 version, at the cost of larger raw values needing their own coefficient re-tuning.

**Implemented:** renamed `basic_peak_pdTorque` → `basic_MOR` throughout (`trainManager.hpp`, `cfg.yaml`,
`runner.py`'s wandb sections, `debug.py`'s print label, cross-file comments in `robotParameter.hpp`) with the new
`rawAtTauEff` curve; the driving/braking `tauEff` normalization itself is unchanged. Recompiled clean. cfg
coefficient carried over unchanged from `basic_peak_pdTorque` (`-0.7`) — flagged as not yet retuned against the
new curve's larger raw-value scale.

**Run management:** an existing training run (PID on the lab PC's physical terminal, no tmux/screen, not
detached) was at iteration 2000 with the pre-`basic_MOR` binary; user had no physical/display access to that
machine (RustDesk unusable, no monitor connected) and asked whether it could still be swapped out remotely —
confirmed yes, since this session's shell access is independent of any display. Killed the old run's process group
(lost ≤50 iterations since its last checkpoint), rebuilt, and launched a fresh run (**not retrain** — `basic_MOR`
is a new term the old actor never saw, so starting clean was judged better than resuming) fully detached via
`setsid nohup ... < /dev/null > logfile 2>&1 &`, reparented to init so it survives regardless of terminal/SSH/
laptop state. New run confirmed alive: wandb run **`solar-sun-515`**, data dir `2026-08-01-09-17-25`.

**Open issues:** this run is the first real test of the full accumulated stack (three `0731` crouch-termination
fixes + `basic_MOR` + restored `basic_smoothness` clip + `num_envs=400` + `v_takeoff_start=0.5`) — nothing
confirmed yet, watching for the same `h_cmd≈1.6m` collapse question as before, plus whether `basic_MOR`'s stronger
high-violation gradient measurably reduces sustained MOR violation late in training. `basic_MOR`'s coefficient
not yet retuned. All other carried-forward open items (`ph2_flight_height_cleared` disabled, front/hind HFE+KFE
timing lag, post-crouch-latch dead-zone) unchanged.

---

## 2026-08-01 (cont. 4) — `solar-sun-515` reviewed (bad crouch motion under `basic_MOR`); phaseWeight/push_crouch
retuned in response; `confused-sea-516` launched and progressing well; four general reward-design lessons; MOR-off
sky-rocket confirms MOR is a binding constraint (full detail: `claude/summaries/0731.md`)

`08-01-09-17-25` (**`solar-sun-515`**, the first `basic_MOR` run) reviewed: motion shows a bad crouch pattern —
front shank contacts the ground during crouch, then the policy quickly snaps back to a proper crouch pose before
pushing — inefficient for jumping but never abandoned once discovered, the concrete instance behind lesson 4
below. In response, `phaseWeight` in Push was briefly raised `1→3` then reverted back to `1` same session (net
unchanged from `0731`), and `ph1_push_crouch` was reshaped again: multiplied by `nFeetContact/4.0` (1.0 with all
four feet grounded, 0.25 with one), coefficient `1.0>>1.0 → 1.5>>1.5` — intended to stop rewarding descent that
isn't actually grounded. Separately (unrelated to the crouch investigation), probing `getJointVelocityLimits()`
confirmed RaiSim silently auto-enforces the URDF's `velocity="31.5"` per-joint limit by default — the same class
of hidden clamp Bug 4 found for torque, never previously noticed for speed — so a decoupled `urdf_velocity_limit`
cfg override (mirrors `urdf_actuation_limit`'s pattern, defaults to 31.5, a no-op for training) was added for
future `debug.py` use; not yet used for any actual investigation.

New run **`confused-sea-516`** (`08-01-17-12-51`, PID 87095) launched on top of the accumulated stack plus the
`push_crouch` change; progress so far (still ongoing): Land discovery from Flight-init episodes at iter.300,
`lim_h` starts advancing iter.350, brief less-jump/crouch-termination local-optimum visits at iter.3800 (~100
iters), 4650 (~250 iters, crouch-termination), 6100 and 9800 (~50 iters each, less-jump) — all self-recovered —
`lim_h` reaches its 0.8 ceiling by iter.4900. **User's assessment: the resulting crouch motion is good, but the
push_crouch contact-multiplier change is judged not to be the cause — most likely stochastic**, consistent with
this project's repeated finding that identical settings can produce different outcomes across runs; crouch reward
design is still flagged as needing further improvement, this run just happened to land well.

`basic_MOR` evidence, still building: at fixed `lim_h=0.8` (post-ceiling), `basic_MOR`'s mean and std both slowly
decrease over training — consistent with the redesigned curve's gradient (see prior entry) actually teaching
reduced MOR violation, not just penalizing it — still needs a `simulate_motor_specs:False` check against the final
motion to confirm this reflects genuinely reduced physical violation. Separately, with `simulate_motor_specs:False`
and the URDF limits raised (removing all torque-based height braking), `h_cmd=1.6` makes the robot overshoot past
2m — direct confirmation that MOR is a real, binding height-limiting constraint under the intended actuator model,
not a redundant or cosmetic one.

**Four general reward-design lessons** drawn from this session, stated as standing project principles:
1. A clipped penalty removes the gradient inside the clipped region, not just its magnitude — `basic_smoothness`'s
   old hard clip gave every motion above threshold the same value, forcing early exploration to search that whole
   region blindly rather than being guided out of it.
2. **What matters most is whether a gradient survives across the full range, not the absolute magnitude** — the
   old, pre-`basic_MOR` `pdTorque` penalty gave a 100 Nm and a 200 Nm violation the identical value once past its
   clip, while `basic_MOR`'s curve has nonzero gradient everywhere, which is why it's easier to learn from despite
   a comparable peak value.
3. Larger `num_envs` makes the policy less vulnerable to local optima — more samples per iteration means both a
   better chance of finding a relatively better action by ordinary luck, and more available better samples to pull
   the policy back out once stuck (ties into `0731`'s majority-mode-gradient-capture diagnosis).
4. **The initially-discovered jump motion rarely changes qualitatively later** — the policy doesn't search for a
   maximal-height motion from the start; it only needs something that clears whatever height the curriculum
   currently demands, and as `lim_h` grows it mostly scales that same motion rather than abandoning it for a
   different one. This makes early motion discovery high-stakes: inefficient quirks locked in during the first
   successful jumps (like `solar-sun-515`'s shank-contact crouch) tend to persist for the rest of training, so
   reward shaping during that earliest window deserves more care than its short duration might suggest.

**Open:** `confused-sea-516` still running, no final verdict yet on whether the `h_cmd≈1.6m` `CROUCH_TOO_LOW`
collapse pattern is avoided over a full run; `basic_MOR`'s mean/std decrease needs a `simulate_motor_specs:False`
confirmation against real physics; crouch-motion quality is still considered under-addressed by reward design
specifically (this run's good result is attributed to luck, not the `push_crouch` fix); `urdf_velocity_limit`'s
debug override hasn't been used for any actual investigation yet.

---

## 2026-08-04 — `basic_MOR` reshaped to a direct torque-boundary linear penalty (two real bugs found
and fixed along the way); `basic_foot_contact` introduced as a controlled-drop-crouch experiment;
`num_envs` 400→300 (full detail: `claude/summaries/0804.md`)

Motion discovery was already working going into this session (credited to 07-31's `num_envs=400`
increase and the `basic_smoothness` clip-restoration fix, not to anything changed today).
`confused-sea-516` (running since 08-01) reviewed: `debug.py` logs at `h_cmd=1.4` showed torque
clustering cleanly below 80 Nm through most of Push, but plummeting to 200-300+ Nm in the final 3-5
steps before liftoff (`ω_max` 32-35 rad/s) — `basic_MOR` readouts pinning exactly at its old
ceiling×coefficient value confirmed zero remaining gradient there. Computed the old exponential
curve's exact slope at 5 Nm increments (closed form `2·ln(4/3)·0.75^((τ-80)/10)`): 0.575 at τ=80 down
to 0.018 at τ=200, a 31.6× collapse.

**`basic_MOR` redesigned, three iterations, all recompiled clean:**
1. Plain unbounded straight line through (80,0)→(90,3) (slope 0.3), still built on the old `τ_eff`
   normalization (`τ_abs·80/ceiling(speed)`). **Bug found before any real run**: unbounded `raw` on
   top of the pre-existing `max(1e-6,ceiling)` epsilon floor sent `τ_eff` (and `raw`) toward millions
   for any nonzero driving torque past the motor's ~30 rad/s knee — exactly the regime the diagnosis
   above was about. Confirmed via a published torque×speed heatmap (red wedges past |speed|=30).
2. Rewritten to skip `τ_eff` entirely: `raw = 0.3·max(0, τ_abs − τ_boundary(speed))`, `τ_boundary` the
   real physical ceiling at that speed — no division anywhere, so the blowup is structurally gone
   (max raw across ±300 Nm/±45 rad/s dropped from unbounded to 90). **Second bug, caught by the user
   from a redrawn heatmap** ("discontinuous colors," not a rendering artifact): the driving-quadrant
   boundary→80 and the braking-quadrant boundary→0 disagreed as speed→0 from opposite sides — for a
   fixed τ=50 Nm, raw jumped 0→15 crossing zero joint speed, an extremely common state.
3. Fixed by re-deriving the *original* pre-08-04 formula algebraically: solving where its braking-
   quadrant threshold falls in real Nm shows the deadband/headroom terms cancel exactly, giving a
   constant 80 Nm regardless of speed — so a flat (not speed-dependent) braking boundary isn't new
   behavior, it's what the prior design actually reduced to, and it's physically consistent with this
   project's motor model (braking always left unclipped) and real motor back-EMF asymmetry. Verified
   continuous numerically at speed=±1e-6 for τ=10/50/120. Coefficient (-0.7) carried over unchanged —
   not retuned against the new curve's larger raw-value scale.

Published artifact (private) with all three curves and both heatmaps:
`https://claude.ai/code/artifact/d707adbf-779d-4c72-b88f-cf8899562d50`.

**`basic_foot_contact` introduced** — combines `ph0_stand_foot_contact`/`ph3_land_foot_contact`
(identical formula, duplicated per-phase) into one term and extends it to Push, as the mechanism for
a **controlled-drop-crouch** experiment: Push→Flight is gated by `allFeetAirborne() && gv_[2]>0`,
which currently lets the policy free-fall through the crouch descent unpenalized. User's concern:
real hardware likely can't push off starting from true free-fall. Goal is descent near free-fall
speed while keeping feet grounded, not removing the option to drop fast. `ph1_push_crouch`'s
foot-contact-fraction multiplier (`*nFeetContact/4`, added 08-01 cont.) was removed mid-session (its
original justification was inconclusive) then restored later the same session alongside
`basic_foot_contact`, coefficient back to `1.5>>1.5` — together these two terms are the actual
controlled-drop mechanism. **Explicitly unconfirmed**, left to the next run's results.

**Run management:** `confused-sea-516` (PID 87095) terminated at session start before any changes.
`solar-dragon-517` (`num_envs=300`, `basic_MOR` iteration 2, `push_crouch` without the multiplier)
launched then terminated shortly after per request, no meaningful training completed.
**`dainty-armadillo-518`** (current, ongoing) launched after all changes landed: `basic_MOR`
iteration 3 (final), `basic_foot_contact`, `push_crouch` multiplier restored, `num_envs=300`. Data
dir `data/raibot2_vertical_jump/2026-08-04-22-44-47/`.

**Open issues:** `basic_MOR`'s `-0.7` coefficient not retuned against its new raw-value scale;
whether the controlled-drop-crouch design produces the intended behavior is completely unconfirmed —
watch `dainty-armadillo-518`'s actual motion (not just curriculum stats) once it has enough
iterations to show a stable crouch pattern.

---

## 2026-08-05 — Mentor meeting: MOR action-clipping tested in raisin deployment (works for keeping
torque inside MOR, but caps this checkpoint's reachable height at ~1.34m); decision to try
action-clipping in training next (full detail: `claude/summaries/0805.md`; raisin-side technical
work/bugs: `claude/summaries/raisin_session_summary.md`)

This is the first entry in this log for the RAISIN deployment side-track (a separate repo/workspace,
`~/allen/raisim/raisin_master` — has been tracked entirely in `raisin_session_summary.md` since
07-30/31 until now); included here specifically because this meeting's outcome directly affects
training-side plans going forward.

Mentor gave three asks: (0) get the joystick working for raisin deployment, (1) clip the network's
*action* itself (not just torque) in raisin deployment so it structurally cannot violate the MOR
boundary, and test the already-trained (torque-clipped, not action-clipped) policy under it — does
height tracking still work, does torque actually stay inside MOR; (2) if that works, try the same
method — action clipping — in training itself.

(0) Done. (1) Implemented (`pTargetApplied_` in `raisin_jump_controller`, back-solving the PD target
per joint so the resulting torque can't exceed the MOR boundary at the joint's current speed) and
tested across height commands 1.4/1.5/1.6m — **all three plateaued at the same ~1.34m actual peak
height**. User's diagnosis: the deployed checkpoint was trained with *torque* clipping (reward
penalty, shapes gradient, never removes an action from the reachable set) rather than *action*
clipping (hard clamp before physics, some outputs become structurally unreachable) — since it never
trained under the hard clamp, larger commanded heights get truncated before the necessary crouch/push
motion can be produced. The actual ask — whether torque stays inside MOR — **is confirmed yes**
(down to floating-point noise, after fixing an unrelated plotting-script bug that initially made it
look otherwise; see `raisin_session_summary.md`).

**Decision for (2), not yet implemented**: train a new policy with the action itself hard-clipped
inside the training loop (mirroring `pTargetApplied_`), rather than only penalizing torque via
`basic_MOR`. Expectation: a policy trained *with* the constraint in the loop should be able to learn
motion that reaches its commanded heights again — the 1.34m ceiling is expected to be a train/deploy
mismatch artifact, not a fundamental limit of action-clipping. **Left for a dedicated design
discussion next session**: where in `trainManager.hpp`/`raibotController.hpp` the clip should apply,
whether it reuses `pTargetApplied_`'s exact back-solve formula, and how/whether it should coexist with
the existing `basic_MOR` reward term.

**Open, carried forward**: whether torque can drift past MOR *within* a single control step (raisim's
substep integration runs faster than the once-per-step target computation) is unconfirmed either
way — no substep-level telemetry currently exists to check it — worth keeping in mind once
training-side action-clipping is designed, since the same gap could apply there too.

---

## 2026-08-05 — run `2026-08-05-01-21-37`: `lim_h` curriculum stalled at 0.74; height commands
above 1.48 converge to a mini-jump

`lim_h` stopped advancing past 0.74. For commanded heights above 1.48m, the policy converges to a
mini-jump instead of scaling up. **User's suspicion, not yet diagnosed**: the 08-04 `basic_MOR`
redesign (direct torque-boundary linear penalty, replacing the old saturating exponential — see that
day's entry above) is implicated. Not investigated further this session.

---

## 2026-08-06 — Training-side action clipping completed; a new, physics-based MOR model (from a
real motor characterization, not this project's own) explains why the old MOR — and the paper it was
based on — was a crude, overly-generous approximation; next steps defined (full detail:
`claude/summaries/0806.md`)

**Action clipping (08-05's deferred item) finished**: "previous action" observation now feeds the raw
(unclipped) action, not the clipped target (lets the actor's own history show when it's being
overridden, rather than always seeing an already-compliant result — PPO's own credit assignment for
`basic_MOR` doesn't actually need this, it was a separate reason). `basic_MOR` re-sourced from the raw
pre-clip demand (`rawDemandTorque_`/`rawDemandSpeed_`, captured at the clip instant) instead of
`pdOnlyTorque_`, which had gone tautologically MOR-compliant — and therefore silent — the moment
action clipping started overwriting the target it reads back. Caught and corrected a real
self-misdiagnosis along the way: an initial smoke test reading `basic_MOR` as exactly `0.0` was
wrongly reported as "the clip working" — it was actually just the curriculum coefficient still being
pinned at its `0.0` starting value, unrelated to the fix; re-tested with the curriculum forced forward
and confirmed real, varying signal.

**Real substep-level MOR drift confirmed, not a bug** — debug.py's torque-speed graph showed
violations that raisin's own graph didn't, for the same clip logic. Traced to a genuine difference,
not a timing bug: raisin's plot recomputes torque from a single decision-instant snapshot (tautologically
clip-compliant, can't show drift by construction); debug.py reads RaiSim's live post-substep-loop state
directly, revealing real drift now that this session's earlier substep-torque-correction removal has
nothing standing between a held clipped target and the joint's actually-evolving state. Added genuine
substep-resolution telemetry to debug.py's scatter plots (new C++ getters threaded end-to-end) to make
this visible directly rather than inferred. Separately fixed raisin's own plot the same way — back to
reading `raisin_0.csv`'s own faster telemetry, but plotting every sample with no downsampling/matching
this time, avoiding the original cross-log alignment bug while no longer being blind to real drift.

**A new, much more physically precise MOR model** (from a backflip codebase the user was given, not
authored by them) was worked through in detail — built from real measured PMSM parameters
(`Rs=0.068Ω`, `Ls=3.338e-4H`, `polePairs=15`, measured torque constant and saturation curve, real
battery voltage/resistance/current ratings) rather than a hand-picked flat/taper curve. Peak torque
comes out to **~71.7 Nm** (not 80), from a proper voltage-limited quadratic equation
(`|v|=√(impedanceSq·i²+crossTerm·i+backEmfSq)`) that produces a *curved* taper and a real but modest
driving/braking asymmetry — small because this motor's winding resistance is small. Also covered: a
small real discontinuity where the model's linear and saturation-fit torque curves don't quite meet;
how 12 motors share one battery (power, not current, is what's additive across them); why this project
doesn't need battery state-of-charge modeling for jump-specific training (single-jump drain is
negligible, cross-jump depletion is out of scope for a short RL episode and already reasonably
approximated by existing per-episode voltage randomization); and the real hardware mechanism behind
"exceeding the MOR" (a current-control loop saturating, not a fault).

**Root cause of why the OLD MOR (based on arXiv:2312.17507) looked so different, confirmed by reading
the paper directly**: it never uses a proper d-q voltage model at all — its voltage equation is a
crude series-DC-circuit approximation (`V = iR + backEMF`, inductance dropped entirely via a stated
quasi-stationary assumption), and its resulting operating-region constraint is **linear** in
torque/speed rather than quadratic — a constant-width band that slides diagonally with speed instead
of narrowing. Derived algebraically: at the exact speed where their model's driving capability reaches
zero, its braking bound is still at *double* the zero-speed peak torque — the structural origin of the
old model's "~80 Nm still available at 35 rad/s" behavior, an artifact of the linear approximation
never converging, not a more accurate picture of the real motor. **User's own conclusion**: the paper
is "an extreme simplification that can't be used for my work" — used directly, it risked the robot
crashing on landing from badly overestimated braking torque at speed.

**Next steps, user-defined**: (1) bring the new MOR into both torque and action clipping — full scope
left open (uncertain effort), but a concrete, urgent problem identified: training's
`PD_PLUS_FEEDFORWARD_TORQUE` control mode (joint-angle commands, not direct torque) means real torque
can still drift past even action-clipped MOR during the substeps between decisions, and training under
real-time torque clipping to fix that wouldn't transfer to raisin deployment (action-clipping only,
no substep correction) — a genuine train/deploy mismatch, not resolved this session; (2) tune reward
coefficients against the known mini-jump local optimum (`2026-08-05-01-21-37`, see that entry above)
and rework `basic_MOR` to match whatever the new MOR logic ends up being; (3) train and verify via
raisin's (now substep-faithful) torque-speed graphs; (4) real hardware experiments.

---

## 2026-08-07/08 — A substep-resolution `basic_MOR` redesign was drafted (`claude/prompts/newMOR.md`)
but explicitly flagged not implementation-ready; deep investigation into raisin's actual deployment
control architecture; concluded reward-shaping-only MOR compliance doesn't reliably work for this
project's jump task, with concrete supporting evidence; decided to pursue a torque-command deployment
architecture next session (full detail: `claude/summaries/0807.md`)

`basic_MOR` redesigned to compare, at every physics substep independently, the live raw PD-implied
torque demand against that same substep's own MOR-saturated version of it (reusing
`motor::getSaturatedTorqueAtMotorSpeed`, no boundary-curve re-derivation needed) — worst-substep mean
squared diff over the 12 joints, coefficient `-1 >> -1`. Went through two real corrections mid-design
(first draft wrongly froze the MOR boundary at decision-time velocity) before landing on the current
form. **Flagged by the user as not trustworthy for implementation as-is** — everything below changes
the context it would sit inside, so it needs reconciling first.

Investigated `raisin_master` directly for how deployment actually sets torque: confirmed the PD angle
target updates at exactly 100Hz (matching training's `control_dt`), called by a much faster host loop
(~1800-2000Hz, `communication_loop_rate`) that today does nothing on all but every ~18th call.
**Retracted a false claim** that the 08-05 mentor-meeting's ~1.34m result came from real hardware — it
did not; `robotHub_` is a plain `raisim::ArticulatedSystem*`, so that was a sim-validation run of the
deployment code path, not a real robot test. Confirmed via `.gitmodules`/exhaustive search that the
actual hardware-bridge package (real EtherCAT actuator driver, `Raibo::controlCallback()`, the base
`Controller` class owning `robotHub_`) is genuinely absent from this checkout, not merely unexplored.
Found `JointTarget.msg` (`target_position, target_velocity, p_gain, d_gain, feedforward_torque`) —
since gains are per-message, a genuine zero-gain pure-torque command mode is achievable through the
existing interface without new hardware capability, though with no precedent anywhere in either
codebase and unconfirmed real-firmware behavior at exactly zero gain. Discussed the real cost of this
approach: it discards whatever faster, uncharacterized internal loop the actuator's own firmware
normally provides between host updates, open-loop, in exchange for direct host-side control — estimated
(not confirmed, no onboard compute spec found) that Raibo2 could plausibly sustain something near its
already-measured ~1800-2000Hz communication-loop rate for this.

**Core realization, evidenced by this project's own training history**: reward-shaping-only MOR
compliance (the Hound-paper/backflip-reference approach) does not guarantee non-violation — it only
shifts the optimizer's local optimum. With `simulate_motor_specs:False` (no hard substep correction),
this project's own policy demands torque well past the boundary (130-200+ Nm) at high height commands,
regardless of penalty-function redesign or coefficient magnitude. Structural reason this differs from
backflip: jump-height maximization is directly monotonic in torque demand, so high commanded heights
may have *no* MOR-compliant solution at all, unlike a backflip's more discrete-achievement structure
where a compliant trajectory can coexist with near-optimal task reward. The project's actual safety
mechanism was always the hard *action-level* clip (already in place, both sides, confirmed working
08-05) — `basic_MOR`'s real role is reducing how often/how much that clip intervenes, not replacing it —
but even the hard clip only bounds state at decision time; substep drift (08-06) can still carry torque
past it within a control step.

**Two options identified; option 2 chosen for next session**: (1) Hound/backflip-style — keep
reward-shaping-only realism, measure the max safe height via raisin's torque-speed plots, cap real jump
commands there; (2) switch to explicit substep-resolution torque computation in training
(`FORCE_AND_TORQUE`-equivalent) and deploy the same architecture via zero-gain `JointTarget` messages
sent from the faster communication loop (~1-2kHz estimated) instead of PD targets at 100Hz — trading the
actuator's native resolution for direct, genuine MOR enforcement, potentially combined with the shared
battery's power/current limits via a water-filling allocation across the 12 joints. **User is pursuing
option 2 next session.**

---

## 2026-08-10 — Option 2 built: physics-based new MOR ported as a substep-resolution torque clip
(`FORCE_AND_TORQUE`, replacing the old flat-80Nm curve everywhere in the live pipeline), a new
battery-pack water-filling correction designed and implemented on top of it, `basic_MOR` switched
to the new model, and a same-session correction removing a leftover old-curve action clip that had
still been shaping the target the new pipeline read (full detail: `claude/summaries/0810.md`)

Long session: an extended analysis/visualization phase first (raisin-vs-raisim architecture,
`simulate_motor_specs` found to be a dead flag since 08-06, a series of battery/motor-power plots
that surfaced and fixed a real reduction-ratio bug — mechanical power needs `rotorTorque ×
rotorVelocity`, not `rotorTorque × jointVelocity`, caught by the user, not self-diagnosed — then a
four-quadrant point-symmetric torque-speed envelope and its intersection with the battery-budget
envelope, confirming the battery-current constraint dominates almost everywhere in the practical
speed range), then RaiSim substep-mechanics investigation (`FORCE_AND_TORQUE` has no implicit-PD
term at all, unlike `PD_PLUS_FEEDFORWARD_TORQUE`, which just re-evaluates the same formula fresh
every substep — not a hidden high-resolution loop; `setTimeStep()` has no enforced minimum,
confirmed via a standalone C++ benchmark against this project's actual `libraisim.so`/URDF, though
throughput plateaus at ~375-380K `integrate()` calls/sec regardless of `dt`, so realtime factor
falls linearly below `dt≈2.6e-6s`).

**Implementation**: `robot/Raibo_MOR.hpp` (new file) ports the `mor::MotorModel` class nearly
verbatim from a reference "backflip" codebase (`~/Downloads/Raibo2 MOR_20260806/`) — real measured
PMSM + 20S6P battery parameters. Control mode switched `PD_PLUS_FEEDFORWARD_TORQUE` →
`FORCE_AND_TORQUE` throughout; `trainManager::simulate()` now computes the PD torque explicitly,
every substep, against live state (mirroring the reference's own `applyTorque()`), then applies
`motor_->applyTorqueLimits()` (per-joint clip) and a new `motor_->applyBatteryWaterFilling()`
(pack-level correction — user-designed this session: exclude motors the per-joint clip already
pinned, water-fill the remaining pack-current budget across the rest by minimizing squared power
deviation, implemented fully analytically since `motorPower(i)` is exactly quadratic within each
of the torque curve's piecewise segments, no numerical search needed), both gated on the
previously-dead `simulate_motor_specs` flag, now revived with its literal meaning. EMF randomized
per episode (`72-83V`, starting `77.5V`, via the existing `correction` curriculum idiom).
`basic_MOR` switched to `reachableTorqueBounds()` too (slope `0.3→0.1`), demand source unchanged
(still decision-time-only, a known carried-forward gap). **Validated**: full-env smoke tests (no
NaN, max torque landed at exactly the independently-calculated 71.693 Nm ceiling); three targeted
`MotorModel`-level C++ tests confirming water-filling's symmetric/excluded/asymmetric behavior
exactly as designed; performance unaffected (180,560 fps / ~1806× realtime at `num_envs=300`).

**Same-session correction**: the user caught that `raibotController::advance()`'s old,
pre-this-session action-level clip (added 08-06) was still back-solving the actor's target against
the *old* flat-80Nm curve before the new substep pipeline ever saw it — contradicting the original
water-filling design ("clip the action first via new MOR, not the old flat 80Nm curve"). Removed
entirely; `advance()` now does zero clipping, just raw action scaling — new MOR is the sole clip in
the whole pipeline, substep-resolution, and the current-range feeding water-filling was already
correctly new-MOR-based throughout (no change needed there).

**Reward tuning**: `basic_joint_speed` `-2.0 → -4.0` — a decision made after confirming (raising
`urdf_velocity_limit` was considered, checked for logical problems in the clip/reward pipeline and
found none, but not applied) that the new, generally tighter torque-at-speed budget will likely
produce more post-takeoff leg flare than before; rather than physically widening the velocity range,
chose to more actively discourage high-speed ranges via the existing penalty instead, while still
wanting the flare behavior itself included in training rather than architecturally prevented.

**Open**: user launched a trial run at `num_envs=200`; if jump motion is found, plan is to scale to
the real run at `num_envs=300` — no results yet as of session end. `basic_MOR`'s demand-source
staleness (decision-time vs. the substep-resolution real clip) and un-retuned coefficients (the
`-0.7` on `basic_MOR` most notably) both carried forward, not addressed this session.

---

## 2026-08-11 — Corrected the action-clip/torque-clip split: water-filling moved from
substep-level (wrong) to action-level (right), with a no-pre-exclusion redesign; `debug.py`'s MOR
reference lines switched to live per-episode EMF; a reported performance regression turned out to
be the user's own mistaken baseline (see `claude/prompts/newMOR.md` for the full current
architecture, fully rewritten this session)

**Terminology correction, the core of this session.** The 08-10 entry above describes "new MOR is
the sole clip in the whole pipeline, substep-resolution" — that turned out to be a real
misunderstanding of the intended design, caught by the user: "I think you misunderstood the
difference between action clipping and torque clipping... You didn't implement it this way,
right?" *Action clipping* = changing the PD target itself, once per control step, before any
substep runs. *Torque clipping* = removing excess torque every substep, against whatever target
the control step already committed to. The 08-10 implementation had collapsed both into a single
substep-only mechanism, with `advance()` doing no clipping of its own at all — meaning battery
current was only ever judged at substep resolution, never at the action level the design actually
called for.

**Corrected architecture — two independent layers** (fully detailed in the rewritten
`claude/prompts/newMOR.md`):
- **Action-level** (`raibotController::advance()`, unconditional, every control step, regardless
  of `simulate_motor_specs`): per-joint new-MOR clip on the expected PD torque, THEN battery
  water-filling if the resulting demand violates the pack's current budget, THEN `pTarget_` is
  back-solved once against the final result. This is now the only place battery current is judged.
- **Substep-level** (`trainManager::simulate()`, still gated by `simulate_motor_specs`): per-joint
  new-MOR clip only, re-evaluated against live substep state — no water-filling here at all. When
  the flag is `False`, `motor_->evaluateOnly()` still runs so `power()` telemetry (basic_MOR,
  `debug.py`) stays live even with the clip disabled.

**Water-filling redesign: no pre-exclusion.** While correcting the level split, the user also
revisited the algorithm itself. The original design (excluding any joint the per-joint clip had
already pinned to its ceiling, water-filling only the remainder) was replaced: "I think if we
simply exclude them, there might be cases where we have too many motors clipped by new MOR, so now
we have to distribute the demand among very few motors, making the clipped action significantly
bad." A pinned joint's desired power falling outside its own range doesn't mean the range itself is
exhausted — its full interval is still available to be reassigned a different value. Fix: all 12
joints always participate in one `waterFillPower()` call, no exclusion. `MotorModel::
applyBatteryWaterFilling()` (the old exclusion-based method, previously living at substep level)
was deleted; `waterFillPower()` is now a stateless free function called from the action-level clip.
Validated with a standalone test (`wf_test3.cpp`, scratchpad): 4 joints pinned at their own ~1239W
ceiling + 8 comfortable joints at ~619W each, targeting the pack's 45A discharge limit — the old
exclusion design forces the 8 remaining joints down to **−234W each** (a swing into regen); the new
inclusive design reaches the same target with the 4 previously-pinned joints dropping to ~669W and
the 8 others only to ~50W each, a far more balanced result.

**Root-finding tie-break, decided in passing**: when `solveCurrentForPower()` finds multiple valid
roots for a target power within a segment, take the smallest-`|i|` one — current is the real
hardware constraint everywhere in this model, so using less of it to hit the same power is the
principled choice, confirmed by the user ("would it be fine if we just choose the current with a
smaller absolute value? The whole point is to limit the current usage").

**Also this session**:
- **Performance non-issue.** User reported iterations taking 2.0-2.5s at `num_envs=200` vs. an
  expected ~0.8s. Profiling (`iter_profile.py`, scratchpad) found the new MOR/water-filling
  pipeline only adds ~0.3-0.4s; the remaining gap persisted even with a temporary full bypass of
  `motor_` calls. User then caught their own mistake: the 0.8s baseline was from `num_envs=100`,
  not 200 — roughly proportional scaling, not a regression. No code change resulted.
- **`debug.py` MOR reference lines now use live EMF.** Previously drew a single fixed-voltage
  reference boundary; now capture `episode_emf = env.get_motor_emf()` once per episode (before any
  possible auto-reset) and draw the boundary at that episode's actual sampled voltage. Required a
  new `getMotorEmf()` accessor threaded through all 4 pybind layers (`trainManager` →
  `Environment.hpp` → `VectorizedEnvironment.hpp` → `raisim_gym.cpp` → `RaisimGymVecEnv.py`).
- **Comment sweep.** Grepped the codebase for stale references to the old substep-only,
  exclusion-based water-filling design; fixed `cfg.yaml`'s `motor:` block header and
  `Raibo_MOR.hpp`'s water-filling section header, both of which still described the superseded
  design. `trainManager.hpp`, `raibotController.hpp`, and `Environment.hpp` were already accurate
  (written correctly during the re-implementation itself).

**Open**: same as 08-10 — `basic_MOR`'s demand source is still decision-time-only (a known,
unaddressed gap relative to how often the clips themselves now run), and no coefficients have been
retuned against this architecture's generally tighter torque/current budget. The `num_envs=200`
trial run's actual training results (jump motion found or not) are still not reported as of this
session's end.

---

## 2026-08-11 (cont.) — Terminal-voltage clamp bug (`emf` vs. the pack's fixed ceiling) fixed in
both `debug.py` and the real training pipeline; `basic_haa_pos` retuned; `08-10`/`08-11` run
results read from Notion for the first time (full detail: `claude/summaries/0811.md`)

**`debug.py`**: the existing battery-current-vs-time graph was found to be silently stale — drawn
against a hardcoded `_BATTERY_EMF=72.0` (a fixed-voltage simplification from 08-10, before
per-episode EMF randomization existed) despite training resampling EMF every episode since. Fixed
to take the episode's real `emf`; a new terminal-voltage-vs-time graph
(`debug/battery_terminal_voltage`) was added alongside it. A physics discussion then walked through
why terminal voltage (`emf − I·R`) can genuinely exceed `emf` during regen/charging (`I<0`) —
confirmed the same unexplained `clamp(..., 0, emf)` exists in both this repo's and the reference
`Raibo_MOR.hpp`, inherited not introduced by the port — and clarified the real fixed physical
bounds involved: `battery_voltage_max`=83V ("fully charged", ~4.15V/cell) is the real overcharge
ceiling a BMS/brake-resistor would protect against, and the true 60V discharge cutoff
(~3.0V/cell) is the value this project's cfg.yaml explicitly marks "not used" (its own
`battery_voltage_min`=72V sits above it deliberately). The graph's clip bound was iterated through
three states per explicit direction — fully unclipped, then clipped at the fixed 83V ceiling (not
`emf`) with a red reference line at the unenforced 60V floor, then a second red line added at 83V
marking the actual clip bound.

**Same bug fixed in the real training pipeline, not just `debug.py`**: grepped and found **four**
sites clamping a voltage quantity to `[0, emf]` — `Raibo_MOR.hpp`'s `updatePower()` (the core
computation) and `evaluateOperatingRegion()`'s `supplyVoltage` read, plus two downstream re-reads
(`raibotController::advance()`'s action-level clip, `trainManager.hpp`'s `basic_MOR` reward) that
would have silently re-clipped the corrected value straight back to `emf` if left unchanged. Added
`PowerSource::voltageMax` (validated: positive/finite, `emf <= voltageMax`), threaded
`batteryVoltageMax_` (already read from cfg, previously unused for this) into both
`setPowerSource()` call sites in `trainManager.hpp`, and switched all four clamp sites to
`voltageMax`. Recompiled clean. **Not yet tested under training** — a real physics-model change,
most relevant during regen-heavy stretches like landing.

**`basic_haa_pos`**: `-7.0 → -14.0` (`cfg.yaml`), direct tuning instruction, no diagnostic shown.

**Notion run review** (`Runs (0629~)` page, `# 0810` section, read via MCP for the first time):
`08-10-23-55-08` — labeled by the user as "Wrong Implementation" (predates the 08-11 architecture
correction; water-filling was wrongly substep-only, no action-level clip) — still found jump motion
at `num_envs=200`; charge current stayed within limits, discharge occasionally exceeded by ~5-10A.
`08-11-01-17-09` — the corrected two-layer architecture — `lim_h` began advancing at iter 2000,
reached 0.27 by iter 3750 then slowed considerably; user's read is that this reflects the real
MOR/battery limit now bottlenecking achievable height (`h_rate` 0.4-0.8, `h_rate_below_ceiling`
~0.9) rather than a reward-tuning artifact. Terminal voltage stayed in the safe zone; current
stayed mostly within `[-10,45]A` with occasional spikes attributed to battery limits only being
enforced at the action level, not substep-level torque clipping. With `simulate_motor_specs:
False`, substep MOR drift still occurred but didn't worsen voltage/current spikes — user's
conclusion: action-level clipping alone already gives safe voltage/current behavior, **probably
safe to port to raisin and move toward a real hardware experiment**. Both runs predate this
session's `voltageMax` fix (Part 2 above).

**Open**: the user will terminate the ongoing `08-11-01-17-09` run themselves and restart fresh
with this session's fixes (`voltageMax`, `basic_haa_pos`) — not done this session, no results yet
under either change. `basic_MOR`'s demand-source staleness and `battery_current_min/max` going
unused by any reward term both remain unchanged from 08-10.

---

## 2026-08-11 (cont. 2) — `urdf_velocity_limit` 50.0 → 32.4; `08-11-01-17-09` terminated, fresh run
started

**Motivation**: derived the joint speed at which the new MOR model's driving/braking torque envelope
(`reachableTorqueBounds()`) pinches to a single near-zero point — the motor's back-EMF-limited
no-load speed — at a fully-charged `emf=83V`: ≈32.4 rad/s at the joint, matching the URDF's own
declared 31.5 rad/s. `urdf_velocity_limit` (RaiSim's hard per-joint speed clamp, previously 50.0 —
see the 08-01 comment in `cfg.yaml`, a no-op ceiling well above anything reachable) was judged
excessive against this real bound: it let the policy explore into a speed range where the new MOR
model has essentially no real torque authority (driving or braking), a range that didn't exist
under the old flat-curve approximation. **Suspected** (not yet confirmed by a training result) of
making land discovery harder — landing needs braking torque at speed to absorb impact, and above
~32.4 rad/s at high `emf` that authority collapses to near zero. Changed to `32.4` in `cfg.yaml`,
no recompile needed (cfg-only, no `.hpp` touched).

**Run restarted**: the ongoing `08-11-01-17-09` run (tmux session `raibot_train`, predates both this
change and the same-session `voltageMax`/`basic_haa_pos` fixes above) was terminated (Ctrl-C, clean
exit). A fresh run was started in a new detached tmux session (same name, `raibot_train`; log
`train_20260811_213100.log`; wandb run `neat-cherry-525`) — persists independent of any Claude
session or SSH connection, reattach with `tmux attach -t raibot_train`. Confirmed iterating cleanly
(iterations 0-2 logged, ~2.6-4.5s/iter, no errors) immediately after start; no further results yet.

**Open**: whether `urdf_velocity_limit:32.4` actually helps land discovery is unconfirmed — this
session only established the physics motivation and started the run. Same open items carried
forward from both 08-11 entries above (`basic_MOR` demand-source staleness, `battery_current_min/max`
unused by any reward, `voltageMax`/`basic_haa_pos` untested until this run produces results).

---

## 2026-08-12 — `basic_joint_accel` added (hind-KFE bad-motion diagnosis in `08-11-21-31-02`);
`ph2_flight_height_cleared`/`ph1_push_torque_imbalance_leg` removed entirely; MOR current-limit
analysis fed into a "reduced MOR" cfg; three same-day runs isolated a `num_envs`-driven land-
discovery failure (full detail: `claude/summaries/0812.md`)

`08-11-21-31-02` terminated at session start (two `Ctrl-C`s needed; didn't unwind cleanly on the
first). User's diagnosis from that run: hind KFE joints accelerating quickly when not called for —
motivated a new **`basic_joint_accel`** reward: `raw = (mean|qdd| over 12 joints / 500)²`, same
mean-of-abs-squared convention as `basic_joint_torque`/`basic_joint_speed`. No existing member
tracked a full previous-step joint-velocity vector (only a scalar precedent, `prevWorldVz_`); added
`prevJointVel_`, finite-differenced over `realizedControlDt_` (not fixed `control_dt_`, for
correctness under `simulation_dt_rand`), reset every episode, snapshotted at the end of
`updateReward()`'s both branches. Wired on `near_zero_start` curriculum; `cfg.yaml`/`runner.py`
wandb sections/`curriculumUpdate()` all updated per the two-places rule. `debug.py` gained matching
telemetry: a 4×3 per-joint acceleration-vs-time grid, a single mean-`|accel|`-vs-time line (abs
taken before averaging so opposite-signed legs can't cancel), `basic_joint_accel` added to the
Push-phase console print, and a `--speed` playback flag (scales the existing per-control-step
real-time sleep — substeps aren't individually visible to Python at all, so a true per-substep sleep
isn't achievable from this script).

**`ph2_flight_height_cleared`** (dead since 07-31) **and `ph1_push_torque_imbalance_leg`** (dead
since 07-27) **removed entirely**, not just left commented — every trace scrubbed from
`trainManager.hpp`, `cfg.yaml`, `commandCurriculum.hpp`, `runner.py`, `debug.py`, `CLAUDE.md`.
Historical `claude/summary*.md` logs and the 291 archival per-run `cfg.yaml` snapshots deliberately
left untouched. Recompiled clean both times.

**MOR current-limit analysis**: drew a standalone torque-speed envelope comparison
(`driver_current_limit` 40A vs. 35A, at EMF 72/77.5/83V, same physics `debug.py` already carries) —
found the flat low-speed torque plateau drops from ~71.7 Nm (40A) to ~64.6 Nm (35A), roughly
proportional to the current cut since that region is current-limited; the voltage-limited knee speed
barely moves. This fed directly into the day's final run: `driver_current_limit: 37.0`,
`battery_current_max: 45.0 → 39.0` — user's stated intent, a more conservative budget that probably
better matches real hardware. Separately, re-read arXiv:2312.17507 directly and found no evidence
for a 100Hz-train/1000Hz-deploy policy-rate split — the paper states the control policy "operates at
a frequency of 100 Hz" once, with no separate deployment number; the only faster rate mentioned
(2kHz, not 1kHz) is the motor-controller's EtherCAT communication rate, a lower-level loop, not the
policy's own action-output rate. Discussed this project's own control-rate ceiling in the same
vein (conceptual only, no code changed): `control_dt` can't go below `simulation_dt` (currently
400Hz ceiling) without lowering `simulation_dt` further, the ultimate ceiling being RaiSim's raw
`integrate()` throughput (~375-380K calls/sec, 08-10 benchmark) — the then-live run's fps already
implied ~65% of that ceiling. Raising `control_dt` isn't a pure performance knob (gamma/reward-term
timescales are calibrated to it); raising substep count alone (e.g. 4→10 via `simulation_dt`) is a
pure cfg change that doesn't touch PPO step count, though it hits the same integration ceiling.

**Three runs isolated the day's real finding**: `08-12-20-12-15` (`basic_joint_accel: 0>>-1`,
`num_envs=200`, foreground process not tmux) — iter.1500, no land discovery, attributed to
`num_envs`. `08-12-21-10-00` (`num_envs=300`) — iter.450 land discovery from flight-init episodes,
iter.900 `lim_h` starts advancing, confirming the previous failure was a `num_envs` artifact and
that `basic_joint_accel` doesn't significantly deter discovery. `08-12-22-34-50` ("reduced MOR",
this session, detached tmux `raibot_train` so it survives session/SSH close): `num_envs=400`
(specifically for eventual real-deployment use), `basic_joint_speed: 0.0>>-4.0 → 0.0>>-8.0` (wandb
graphs showed too-small mean/std, i.e. under-shaping), plus the MOR values above. `num_envs` had to
be corrected from a stale 300 in `cfg.yaml` before launch. wandb `winter-silence-528`, confirmed
iterating cleanly (iter 15, ~55-58K fps) at session end.

**Open**: `08-12-22-34-50`'s actual results (land discovery/`lim_h` at `num_envs=400`, and whether
the hind-KFE motion pattern that motivated `basic_joint_accel` visibly improves) not yet known.
`basic_MOR` demand-source staleness and `battery_current_min/max` going unused by any reward both
remain unchanged.

---

## 2026-08-13 — RAISIN deployment: new physics-based MOR + battery water-filling clip ported into
raisin_jump_controller, deployed against the `08-12-22-34-50` checkpoint, tested in sim; several new
open questions surfaced (raidrive vs. training motor-parameter mismatch, per-motor continuous
current rating far below what's been assumed, safety-controller torque enforcement unconfirmed) —
no training-repo code touched (full detail: `claude/summaries/0813.md`; raisin-side technical work:
`claude/summaries/raisin_session_summary.md`)

Entirely a RAISIN-side session (separate repo/workspace, `~/allen/raisim/raisin_master`), same
pattern as 08-05's entry above. `08-12-22-34-50` (this log's own previous entry) is still training
separately — 20000 was just a convenient iteration to pull a deployment checkpoint from, not a
completion signal.

**Deployment clip**: the training repo's `robot/Raibo_MOR.hpp` physics (per-joint
`reachableTorqueBounds()` + pack-level `waterFillPower()`, no pre-exclusion) is now fully ported
into `raiboJumpController`, replacing the old flat ±80Nm/taper curve entirely — mirrors training's
own two-stage action-level clip design exactly. Live `robot_state` battery telemetry (voltage/
current, from the real Powerboard EtherCAT device) now genuinely works after finding and fixing a
real bug in `raisin_network`'s `Subscriber<T>` (silently never delivers when constructed outside
`Network::createSubscriber()`'s own call path — fixed by driving `SharedMemorySubscriber<T>`
directly instead); confirmed live at 10Hz via two independent methods. An always-live simulated
fallback (mirrors training's `MotorModel::updatePower()`, updated at ~1400-1800Hz rather than the
100Hz policy rate) covers sim mode and any real-hardware startup window before telemetry arrives.

**Confirmed in sim, both purely deployment-side experiments**: (1) current limits can be reduced
below the trained 37A/39A and the robot still jumps normally (h=1.0 → ~0.93-0.94m), useful headroom
for a conservative first real-hardware test; (2) raising control rate alone (100Hz→1000Hz) does
*not* work — the 100Hz-trained policy's observation history window is trained-in at 0.01s/frame
spacing, and running it faster badly desyncs that window from what the network learned to read,
producing bad pitch and repeated failed jump/land cycles. Confirmed as the actual mechanism, not
just suspected.

**New, unresolved**: the real motor driver's own datasheet config (`raidrive_app.yaml`) disagrees
with training's `cfg.yaml`/`Raibo_MOR.hpp` on torque constant (0.281 vs 0.311) and rated current
(14.1A vs 11.95A); that same file's per-motor *continuous* current rating (20A) is roughly half the
~37-45A this whole project's MOR design has assumed, with the real thermal/duty-cycle danger of
exceeding it not yet assessed; a real, independent `RaiboSafetyController` safety-supervisor layer
was found to demonstrably enforce a joint-speed limit (halt-to-zero-torque) but has no confirmed
equivalent for torque. All three are genuinely open, not just noted-and-dismissed.

**Open**: no real-hardware testing at all yet — everything this session was sim-only. An explicit
sim/real mode switch for the battery-telemetry source (currently an implicit auto-fallback) is
still needed before this is ready for actual field testing, per the user's own flagged concern.

---

## 2026-08-18 — RAISIN: battery telemetry source made an explicit switch, checkpoint switched to
`2026-08-16-01-34-32`, a real stale-install bug caught via direct log parsing — no training-repo
code touched (full detail: `claude/summaries/0818.md`; raisin-side technical work:
`claude/summaries/raisin_session_summary.md`)

Entirely a RAISIN-side session (separate repo/workspace, `~/allen/raisim/raisin_master`), same
pattern as 08-05/08-13's entries above.

**Battery telemetry switch**: replaced the implicit "trust `robot_state` when voltage > 1.0V, else
silently fall back" heuristic — flagged as the 08-13 session's own open item — with an explicit
`battery_source_real` bool (`params.yaml`). Real mode uses the already-implemented `emf = V + I·R`
live computation; sim mode keeps the unchanged simulated fallback, now gated to run only in that
mode. Deliberately no staleness check added (parity with joint/IMU signals, which have none) and no
reading of `robot_state`'s own voltage/current-limit fields (no regen-limit counterpart exists;
suspected to just mirror `raisin_raibo2`'s static config, not confirmed).

**Checkpoint switch**: deployed checkpoint changed to `2026-08-16-01-34-32/full_77000.pt` — its
archived `cfg.yaml` motor:/height-range block matched `params.yaml` exactly, no retuning needed.

**Real bug caught**: a user-run test meant to exercise `battery_source_real:true` showed the switch
never actually engaged — `install/config/.../params.yaml` was still serving a stale `false` copy
because the source edit hadn't been rebuilt/installed yet (same class of bug as the `h_fixed`
stale-install issue from 08-05). Diagnosed by parsing the raw `.raisin_data` log file directly (the
prebuilt CSV-export tool produced nothing usable) after finding it's a plain-text,
multi-group-multiplexed format, one row-group-index per line.

**Open**: `install/`'s `battery_source_real` is still stale (`false`) as of session end — needs a
rebuild+install before it's real. No real-hardware testing happened. Current sign convention,
`robotHub_` joint ordering, raidrive parameter mismatch, per-motor continuous current rating, and
`RaiboSafetyController` torque-backstop all remain open from prior sessions.

---

## 2026-08-18/19 — RAISIN: `raisin_jump_controller` CMakeLists dependency-declaration bug found and
fixed (Raibo2-PC build failure root-caused as an accidental CMake include-path leak, not a real
machine difference — full detail: `claude/summaries/raisin_session_summary.md`); training repo:
battery water-filling action clip disabled, `basic_kfe_pos` clip extended to Flight, new
`basic_battery_limit` reward added and reshaped four times before landing on a final design — full
detail: `claude/summaries/0818.md`, logged under that date since the session itself started before
the wall-clock date rolled over

**RAISIN**: the user's mentor got `raisin_jump_controller` building on Raibo2's PC by adding
`raisin_find_package(raisin_joy_interface REQUIRED)` + linking it — something this project's own
CMakeLists.txt had been missing since the package was first scaffolded (08-05). Root-caused: not a
real Raibo2-PC-specific issue — `raisin_controller`'s own exported CMake target advertises the
*entire* shared `install/include/` root as its include path (not a scoped subfolder), so linking it
leaks every other already-installed package's headers onto a target's include path regardless of
whether that dependency was ever declared; `raisin_joy_interface` happened to already be installed
on this dev machine (pulled in back on 07-30 as a side effect of installing `raisin_gui`), so the
undeclared `#include` silently resolved here but not on Raibo2's leaner install. A full audit of
every package this file directly `#include`s found 3 more undeclared-but-accidentally-working
dependencies (`raisin_parameter`, `raisin_shared_memory`, `raisin_util`); fixed all of them in this
machine's own `raisin_master/src/raisin_jump_controller/CMakeLists.txt` (Raibo2's PC copy still only
has the narrower joy_interface-only fix, not yet synced) and verified with a real
`raisin build -t debug raisin_jump_controller` — configure, compile, and link all succeed clean now.

**Training repo**: disabled the battery water-filling stage of the action-level MOR clip
(`raibotController.hpp::advance()`) — the per-joint torque clip and the substep-level clip
(`trainManager::simulate()`) are both untouched; only the pack-current correction is gone. Added a
new `basic_battery_limit` reward (`trainManager.hpp`/`cfg.yaml`, `near_zero_start` curriculum) as
the soft shaping substitute, reading a new `getBatteryCurrentDemand()` accessor on
`raibotController`; `battery_current_max` 39.0->40.0 in `cfg.yaml`. Extended the existing Push-phase
`basic_kfe_pos` raw-value clip to Flight too (same -2.8 total-penalty ceiling; `basic_hfe_pos`
untouched). First launch (num_envs=400) diverged to `-inf` reward / `NaN` policy std by iteration
~15: `basic_battery_limit`'s unclamped exponential, combined with nothing now bounding the battery
current during early chaotic exploration, overflowed `float`'s ~3.4e38 range at `Reward.hpp`'s
`record(double)` cast — *before* the near-zero-start coefficient was ever applied, so the curriculum
ramp gave no protection. Second attempt (clamping the exponent argument to 80) **also diverged the
same way** — pulled real wandb data instead of continuing to guess and found
`reward_mean/basic_battery_limit = -1.27e31` at iteration 0 alone, confirming that with up to ~450K
(env,step) evaluations per iteration, no exponent clamp is both safe under that much aggregation and
still meaningfully unbounded. Third attempt (user-directed, after two "no clip" attempts both
failed): hard-clip both `hiPenalty`/`loPenalty` to 1000 directly — numerically stable, confirmed past
iteration 15, but not the design actually wanted. Fourth attempt: a **saturating exponential**
(`asymptote*(1-exp(-k*d))`, genuinely converges to 50 as a real mathematical limit, zero in the safe
interior via an explicit floor, no clip needed) — also confirmed stable. Fifth and final attempt,
same session: after analysis showed a **linear** ramp with the same milestones (`1@36`, `20@40`,
`1@-9`, `20@-10`) structurally cannot reproduce the original overflow (linear growth only adds,
never multiplies, and the discharge side of the current is hard-bounded to ~190-206A by the motor
model's own math regardless), switched to that instead — simpler, still genuinely unbounded past the
boundary. Old (saturating-exponential) run terminated cleanly at iteration ~5098 (healthy, reward
`+1.16`) in favor of a fresh run with the final linear design, confirmed stable past its own
iteration 15. `debug.py` also updated to print `basic_battery_limit` per-step for all four phases
(previously Stand/Land got no per-step reward breakdown at all). Iteration timing (~3.5s, matching
`num_envs=400` expectations) was also no longer confounded by a separate `cpptools` CPU-storm episode
this session, resolved along the way — not detailed here per instruction.

**Open**: `basic_battery_limit`'s `-1.0` end coefficient and its milestone values (`1@margin`/
`20@boundary`) are all first guesses, not yet validated against real jump-discovery behavior — the
current (linear) run is stable but still young
(iteration 15). Raibo2 PC's CMakeLists.txt still needs the broader dependency-audit fix synced over.

---

## 2026-08-20 — Real-hardware jump-log forensics (`~/260818_jump_experiments/`) driving two
training-repo fixes: `cfg.yaml` motor parameters now match the real driver config, and a new
push-phase reward guard against an oscillating "bounce" local optimum — full detail:
`claude/summaries/0820.md`

Spent most of this session analyzing the 08-18 real-hardware jump experiment batch (14 run
directories) rather than writing code. Built torque-speed, target-vs-actual-torque, and
battery-current-model-vs-measured comparisons for two real runs (`16-37-38`, 2 jumps; `15-52-59`,
1 jump), all against the physics-based newMOR/battery model already in this repo. Found the modeled
battery current tracks the real push-phase envelope well (RMSE≈3.7-3.9A, corr≈0.88-0.90) but
diverges sharply at push→flight and landing transitions — a real, repeatable model limitation, not
noise. Separately found and numerically confirmed (within 0.2-0.4A of a clean de-wrap) an
**int16-in-milliamps signed-overflow bug** in `15-52-59`'s logged `batteryCurrent` (two ±32A
instantaneous sign flips); traced it upstream of both the raw `.raisin_data` log and the
`raisin_data_logger_convert_to_csv` converter (neither can be the cause — the value's already wrong
as literal text in the raw log), so it lives in firmware/driver code outside this repo. Also found
real terminal voltage barely sags under load in every real run checked — strong repeated evidence
that `_BATTERY_RESISTANCE=0.2016Ω` is too high for the real pack's transient response, not yet
corrected anywhere.

Classified all 14 experiment directories real-vs-sim (via whether `actualTorque` is ever nonzero —
sim deployments always log it as exactly 0) and counted jumps in each: 4 real runs (4 jumps, 2 with
landing trouble), 10 sim runs (6 jumps). Confirmed having a full CSV export doesn't imply "real" —
several sim runs have complete CSVs with `actualTorque` still zero throughout. Wrote a raw
`.raisin_data` parser (no `.cpp` source exists locally for the real converter) for the several
runs lacking CSVs; traced how CSV export actually happens (`torque_speed_plot.py`'s `ensure_csv()`,
lazy/on-demand, not automatic — explains the CSV/no-CSV split exactly).

Two other real findings, diagnosed but not acted on: `trainManager::gen_`'s `thread_local static`
declaration means the ~400 environments actually share only ~12 (=`num_threads`) independent RNG
streams, not 400 independent ones, despite `VectorizedEnvironment::setSeed()`'s per-environment-seed
intent; and `joint_friction_rand`'s hard-threshold Coulomb/stick-slip model is a strong candidate
cause for the sim-only Stand/Land standing-sway the user observed (friction magnitude comparable to
real holding torques, negligible next to Push/Flight's — matches the phase-specificity reported).

Two concrete fixes applied at the end: (1) `cfg.yaml`'s `motor:` block updated to match the real
`raidrive_app.yaml` driver config — `torque_constant` 0.311→0.281, `rated_current` 11.95→14.1,
`driver_current_limit` 37.0→45.0 (mapped to `peak_max_current`, not `cont_max_current`=20A — flagged
as unmodeled), `phase_resistance`/`phase_inductance` small corrections; `saturation_c0/c1/c2`
unchanged (already exact); reward-related fields left untouched. (2) `debug.py`'s previously-
hardcoded MOR/battery constants now read from the checkpoint's own `weight_cfg['environment']
['motor']` right after it loads (pure technical debt, not a design constraint — confirmed
`weight_cfg` was already loaded and used for other things). (3) New `ph1_push_vert_accel_aligned`
oscillation guard in `trainManager.hpp`: a bounce-then-push pattern the user found in a tensorboard
body-height trace (brief mid-crouch rise before the real push) was earning accel reward twice; now a
2nd qualifying (>5-consecutive-step) positive-acceleration streak in one Push visit zeroes
`accelReward` for the rest of Push, making bump-then-push strictly worse than a clean single push.
Rebuilt clean. Old training run (PID 2554618, running since 08-19) terminated cleanly via `kill
-INT`; new run launched in a fresh detached `tmux raibot_train` session with all three changes live.
Restarted twice more the same session (each a clean `kill -INT` + relaunch, no further cfg/code
changes in between) — final run as of session end: `data/raibot2_vertical_jump/2026-08-20-22-29-58/`,
wandb `silver-durian-536`.

Also found, late in the session, comparing this project's battery/motor power model against the real
RAIBO2 paper (`~/Downloads/RAIBO2_Highly_efficient_quadruped_robot_completing.pdf`, "Loss
measurement" section): our `demand = mechanical + copper_loss` (`Raibo_MOR.hpp`'s `power_.electrical`
field, literally just `copperLoss(...)`) only covers 2 of the paper's actual loss components. The
paper decomposes total battery power as mechanical + **actuator electrical loss**, and further splits
that electrical-loss term into three pieces: motor copper loss (eq. 13, the only one we compute),
driver loss (eq. 14 — system+switching+conduction loss in the driver circuitry), and motor iron loss
(eq. 15 — hysteresis+eddy-current loss in the stator core). Real measured magnitudes from the paper
(treadmill data, p.32): actuator electrical loss = 67.7% of total losses, of which copper loss alone
is 40.2% — leaving ~27.5 percentage points of total losses (driver + iron loss combined, nearly 40%
of the electrical-loss category itself) that our model never accounts for. Likely means our modeled
battery current systematically underestimates real draw. Not investigated further this session —
flagged below as something to search for/model later.

**Open**: none of the three training-repo changes (cfg motor params, `debug.py` fix, push-oscillation
guard) have been validated against an actual rollout yet. **Driver loss and motor iron loss are
entirely missing from this project's battery/motor power model** (see finding above) — need to search
for how to characterize/add them (the paper's eq. 14/15 give the functional forms, but not
RAIBO2-specific fitted coefficients we have on hand). `_BATTERY_RESISTANCE` being too high, the
`thread_local gen_` RNG-sharing issue, and the `joint_friction_rand` stick-slip sway hypothesis are
all diagnosed but not yet acted on. Raibo2 PC's CMakeLists.txt sync (carried over from 08-18/19) is
still outstanding.

---

## 2026-08-21 — Battery-model trust audit against real hardware; `battery_resistance_cells` and
`basic_battery_limit` corrected — full detail: `claude/summaries/0821.md`

Followed up 08-20's real-hardware forensics with a focused question: how much should the battery-
current/terminal-voltage model actually be trusted? Three independent angles converged on the same
verdict. (1) **EMF instability**: `EMF = V + I·R` should be flat if `R` is right; it wasn't, at the
old `_BATTERY_RESISTANCE=0.2016Ω` (`(20/6)*0.060Ω/cell`, a labmate's unverified search result).
User's own SDI 35E datasheet check found the real DC pulse resistance is 25-40mΩ/cell; using
36mΩ/cell gives `(20/6)*0.036+0.0016 = 0.1216Ω`, adopted as the corrected value — `cfg.yaml`'s
`battery_resistance_cells` now 0.12 (was 0.200). EMF still isn't perfectly flat even corrected (std
~1.25V) — likely needs a polarization-aware equivalent-circuit model (RC pairs, not bare series
resistance), not attempted. (2) **Demand-model vs. real V·I**: mapped this project's `demand =
mechanical + copper_loss` against the RAIBO2 paper's full loss decomposition (system 9.6%, mechanical
22.7% [slip 2.9% + collision 6.4-8.4% + joint friction 13.4%], actuator electrical 67.7% [driver 27.1%
= conduction+system+switching, motor 40.6% = copper 40.2%+iron 0.3%]) — confirmed only copper loss is
computed explicitly (joint friction is implicit via `frictionTorques_`, everything else absent).
Correlation with real measured power stayed ~0.87-0.91 across both real runs checked (`15-52-59`
restricted to its valid `t<13s` window, `16-37-38` jump1/jump2) — good enough for reward shaping, but
explicitly **not accurate enough for action-level current/torque clipping**, which must keep using
the physics-based per-joint MOR bounds. A same-session false lead (a ~22ms logging-pipeline lag,
curve-fit from the data) was raised and then correctly retracted after the user pointed out it had no
independent justification. (3) **Voltage jitter**: traced to the RAIBO2 paper's actual sensor design
(Methods, line 591-593) — battery voltage via a passive, unfiltered resistive divider vs. current via
a hall-effect sensor IC with internal filtering; both sampled 15kHz→2kHz, but only the unfiltered
voltage path aliases PWM-switching-frequency content into visible low-frequency jitter. Doesn't
explain the EMF envelope's remaining deviation, only its fine noise.

Applying this to the *training* env: `basic_battery_limit` reads `batteryCurrentDemand_`, a raw
per-control-step (100Hz) instantaneous snapshot with no simulated analog to the real local DC-link
capacitor's LC low-pass filtering — so brief foot-off/landing torque spikes get penalized as if
sustained. Confirmed this was suppressing `CommandCurriculum`'s `lim_h` from advancing past 1.07m.
Fix applied (4th `basic_battery_limit` redesign): old asymmetric linear ramp (slope 4.75 discharge /
19 regen, raw=20 at boundary) replaced with a **symmetric slope=3 raw/amp**, margin widened to 2A both
sides, raw=6 at the physical boundary (40A/-10A) — kept linear (a quadratic alternative was derived
but not adopted). A software LPF on `batteryCurrentDemand_` itself (mimicking the real capacitor) was
discussed as a further fix but explicitly deferred, not implemented. Rebuilt; old run
(`twilight-bush-537`) terminated cleanly, new run launched: `data/raibot2_vertical_jump/
2026-08-22-04-59-53/`, wandb `treasured-paper-538`. Results not yet observed.

Also resolved a loose 08-20 thread: `.raisin_data`→CSV conversion does **not** lose resolution.
`.raisin_data` is plain text multiplexing 5 concurrent message schemas by field-count (not sequential
blocks, an earlier same-session scan's wrong assumption); independently re-parsed the raw files in
Python, bypassing the compiled converter, and reproduced `raisin_0.csv` byte-for-byte — its ~450Hz is
the genuine native rate, nothing is dropped. The old "raw 2000Hz vs CSV 500Hz" belief conflated the
combined multi-topic line rate with any single topic's real rate.

**Open**: this session's two fixes (`battery_resistance_cells=0.12`, `basic_battery_limit`'s softened
slope) not yet validated — watch whether `lim_h` advances past 1.07m in `treasured-paper-538`. EMF's
remaining ~1V std (needs a polarization/equivalent-circuit model), the LPF-on-`batteryCurrentDemand_`
idea, and everything already open from 08-20 (driver/iron/system/slip/collision loss modeling,
`thread_local gen_`, `joint_friction_rand` sway hypothesis, Raibo2 PC's CMakeLists.txt sync) remain
outstanding.