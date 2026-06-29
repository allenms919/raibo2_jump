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