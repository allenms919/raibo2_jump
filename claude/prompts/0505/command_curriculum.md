# Command Curriculum Implementation

## Goal

Implement a command curriculum for directional jumping. The robot currently trains with a fixed
command. This change introduces a `CommandCurriculum` class (new file
`raisimGymTorch/env/envs/rsg_raibot/command_curriculum.hpp`) that:
- Samples per-episode commands from a 4-quadrant ellipsoid with bimodal frontier-biased sampling
- Independently tracks quality per axis and advances limits only when execution quality is high
- Is controlled entirely by a unified `command:` section in `cfg.yaml`

### Training progression intended

1. **Stage 0 (xy_start=0):** All episodes train with vx=vy=0 (pure vertical). Height command is
   always h_start=0.8. Height quality buffer fills. Once height quality passes, lim_h_ begins
   advancing AND xy limits bootstrap off height quality (see update() logic below).
2. **Stage 1 (xy growing):** Robot sees mixed commands. xy quality buffers fill. Each axis
   advances independently once its own quality gate is passed.

---

## Observation Layout (no change needed)

`obDim_ = 50` is already correct. `obs[0]` is `max_height_` (h_cmd), `obs[1:4]` is `command_`
(vx, vy, yaw_rate). The controller already has `setMaxHeight()` and `setCommand()`. No changes
to `raibotController.hpp` or `model.py`.

---

## Reward notes — no formula changes needed

`ph2_flight_linear_vel` already computes `exp(-9.21 * ||command_.head(2) - bodyLinearVel_.head(2)||²)`.
Since `command_` is set per episode from the curriculum, this reward automatically tracks the
per-episode xy command. When xy command is 0 (early training), it penalises lateral drift.
When xy command is nonzero, it rewards hitting the commanded velocity.

`ph2_flight_vert_vel` already computes `vz_req = sqrt(2g*(kMaxHeight_ - gc_[2]))`.
Since `kMaxHeight_` is set per episode from `commandCurriculum_.getHCmd()`, this reward
automatically tracks the per-episode height command.

No changes to reward formulas in `trainManager.hpp`.

---

## cfg.yaml

**Remove** the `height_command:` section (lines 14–18). **Add** a `command:` section at the same
level:

```yaml
command:
  randomize: false                 # if false, use fixed_command every episode; no curriculum
  fixed_command: [0.8, 0.5, 0.0]  # [h_cmd(m), vx(m/s), vy(m/s)] used when randomize: false
  h_start: 0.8                    # minimum (and initial) height command (m); never goes below this
  xy_start: 0.0                   # initial limit for all four xy directions (m/s)
  advance_delta_xy: 0.05          # limit increment per curriculum update (m/s)
  advance_delta_h: 0.05           # limit increment per curriculum update (m)
  quality_threshold_xy: 0.1       # max allowed |mean_flight_vel - cmd| per axis (m/s)
  quality_threshold_h: 0.1        # max allowed |peak_height - h_cmd| (m)
  quality_rate: 0.95              # fraction of window that must pass to advance a limit
  quality_window: 4000            # rolling episode count for quality estimate
```

---

## CommandCurriculum class — command_curriculum.hpp

Place in `raisimGymTorch/env/envs/rsg_raibot/`. Header-only, no CMake changes needed.

### State

```cpp
// Per-axis xy limits (m/s); start at xy_start (0.0), grow via curriculum
double lim_px_, lim_nx_, lim_py_, lim_ny_;

// Height: h_cmd is sampled from [h_start_, h_start_ + lim_h_]
// lim_h_ starts at 0 (so h_cmd = h_start_ always initially), grows via curriculum
double h_start_, lim_h_;

// Config constants (read from cfg)
double advance_delta_xy_, advance_delta_h_;
double quality_thresh_xy_, quality_thresh_h_;
double quality_rate_;
int    quality_window_;
bool   randomize_;
double fixed_h_, fixed_vx_, fixed_vy_;   // used when randomize_ = false

// Per-axis rolling quality buffers (true = episode passed for that axis)
std::deque<bool> buf_px_, buf_nx_, buf_py_, buf_ny_, buf_h_;

// Current episode command (set by sampleCommand, read at episode end)
double h_cmd_;
double vx_cmd_, vy_cmd_;

// Flight-phase velocity accumulator (reset each episode in recordEpisodeDone)
double flight_vx_sum_, flight_vy_sum_;
int    flight_steps_;
```

### Public interface

```cpp
void init(const Yaml::Node& cfg);

// Call each sim step when jumpPhase_ == 2 (flight)
void accumulateFlightVel(double vx_body, double vy_body);

// Call at episode end (before reset). peak_height = maxBodyHeightAchieved_ from trainManager
void recordEpisodeDone(bool success, double peak_height);

// Call once per PPO update (curriculum update). Checks quality buffers, advances limits.
void update();

// Sample command for new episode. Sets internal h_cmd_, vx_cmd_, vy_cmd_.
void sampleCommand(std::mt19937& gen);

double getHCmd()  const { return h_cmd_; }
double getVxCmd() const { return vx_cmd_; }
double getVyCmd() const { return vy_cmd_; }
```

### Sampling logic (sampleCommand)

**When `randomize_ = false`:** set `h_cmd_ = fixed_h_`, `vx_cmd_ = fixed_vx_`,
`vy_cmd_ = fixed_vy_`. Return.

**When `randomize_ = true`:**

**Step 1 — Zero command (5% probability):**
Draw u0 ~ Uniform(0,1). If u0 < 0.05: set `vx_cmd_ = 0, vy_cmd_ = 0, h_cmd_ = h_start_`. Return.

Note: when all xy limits are 0, Steps 2–6 always produce r=0 anyway, so the 5% branch
is only meaningful once limits grow.

**Step 2 — Pick quadrant** uniformly from {0,1,2,3}:
- Q0 (+x, +y): a = lim_px_,  b = lim_py_
- Q1 (-x, +y): a = lim_nx_,  b = lim_py_
- Q2 (-x, -y): a = lim_nx_,  b = lim_ny_
- Q3 (+x, -y): a = lim_px_,  b = lim_ny_

**Step 3 — Pick angle** θ ~ Uniform(0, π/2).

**Step 4 — Compute ellipse boundary radius** in direction θ:
```
r_max = (a * b) / sqrt(a²·sin²θ + b²·cos²θ)
```
If both a and b are 0 (all limits still 0), r_max = 0 and r = 0.

**Step 5 — Bimodal radius sampling:**
Draw u ~ Uniform(0, 1) from the remaining 95% probability mass:
- if u < (45.0/95.0): r ~ Uniform(0, 0.8 · r_max)
- else:               r ~ Uniform(0.8 · r_max, r_max)

**Step 6 — Compute xy command** from (r, θ, quadrant):
```
raw_vx = r · cos(θ),  raw_vy = r · sin(θ)
```
- Q0: vx = +raw_vx, vy = +raw_vy
- Q1: vx = -raw_vx, vy = +raw_vy
- Q2: vx = -raw_vx, vy = -raw_vy
- Q3: vx = +raw_vx, vy = -raw_vy

**Step 7 — Height command (independent from xy):**
Draw uh ~ Uniform(0, 1):
- if uh < 0.05:          h_cmd_ = h_start_
- elif uh < 0.50:        h_cmd_ ~ Uniform(h_start_, h_start_ + 0.8·lim_h_)
- else:                  h_cmd_ ~ Uniform(h_start_ + 0.8·lim_h_, h_start_ + lim_h_)

When lim_h_ = 0, all three cases give h_cmd_ = h_start_.

### recordEpisodeDone logic

1. Compute `mean_vx = flight_vx_sum_ / max(flight_steps_, 1)`, same for vy.
2. Reset: `flight_vx_sum_ = flight_vy_sum_ = 0; flight_steps_ = 0`.
3. Push to quality buffers, then trim each buffer to `quality_window_`:

   - **buf_px_**: push only if `vx_cmd_ > 0`. Value: `success && |mean_vx - vx_cmd_| < quality_thresh_xy_`
   - **buf_nx_**: push only if `vx_cmd_ < 0`. Value: `success && |mean_vx - vx_cmd_| < quality_thresh_xy_`
   - **buf_py_**: push only if `vy_cmd_ > 0`. Value: `success && |mean_vy - vy_cmd_| < quality_thresh_xy_`
   - **buf_ny_**: push only if `vy_cmd_ < 0`. Value: `success && |mean_vy - vy_cmd_| < quality_thresh_xy_`
   - **buf_h_** : always push (h_cmd_ is always nonzero). Value: `success && |peak_height - h_cmd_| < quality_thresh_h_`

   Zero-command episodes (vx=vy=0) do not contribute to any xy buffer. This keeps the xy
   quality signal pure — easy commands don't inflate the xy pass rate.

### update() logic

Helper lambda: `auto passRate = [](const std::deque<bool>& buf) { return std::count(buf.begin(), buf.end(), true) / (double)buf.size(); };`

**Height (lim_h_):**
- If `buf_h_.size() >= quality_window_` and `passRate(buf_h_) >= quality_rate_`: advance `lim_h_ += advance_delta_h_`.

**XY axes — bootstrapping rule:**
When `lim == 0` for an xy axis, its buffer is always empty (no nonzero commands issued yet).
In this case, gate advancement on height quality instead:
- If `buf_h_.size() >= quality_window_` and `passRate(buf_h_) >= quality_rate_`: advance that xy limit by `advance_delta_xy_`.

Once `lim > 0`, episodes with nonzero commands start filling the xy buffer. Switch to xy quality:
- If `buf.size() >= quality_window_` and `passRate(buf) >= quality_rate_`: advance by `advance_delta_xy_`.

Apply this logic to each of lim_px_, lim_nx_, lim_py_, lim_ny_ independently.

---

## trainManager.hpp changes

### Headers

Add `#include "command_curriculum.hpp"` near the top.

### init()

Replace:
```cpp
kMaxHeight_      = cfg["height_command"]["fixed"].As<double>();
randomizeHeight_ = cfg["height_command"]["randomize"].As<bool>();
heightMin_       = cfg["height_command"]["min"].As<double>();
heightMax_       = cfg["height_command"]["max"].As<double>();
```
With:
```cpp
commandCurriculum_.init(cfg["command"]);
```

Add to private members: `CommandCurriculum commandCurriculum_;`
Remove private members: `randomizeHeight_`, `heightMin_`, `heightMax_`.
Keep `kMaxHeight_` — still used by `ph2_flight_vert_vel` and `getMaxHeight()`.

### reset() — remove height randomization block

Remove:
```cpp
if (randomizeHeight_)
    kMaxHeight_ = uniformSampler(heightMin_, heightMax_);
```

### reset() — episode end recording

At the start of `reset()`, before any state is cleared, add:
```cpp
commandCurriculum_.recordEpisodeDone(jumpDoneReason_ == 1, maxBodyHeightAchieved_);
```

### reset_cmd()

Replace the current hardcoded block with:
```cpp
commandCurriculum_.sampleCommand(gen_);
kMaxHeight_ = commandCurriculum_.getHCmd();
standingMode_ = false;
command_ << commandCurriculum_.getVxCmd(),
            commandCurriculum_.getVyCmd(),
            0.0;
return command_.cast<float>();
```

### sim loop — flight vel accumulation

Inside the `jumpPhase_ == 2` block in `updateJumpPhase()` (wherever per-step phase-2 logic runs):
```cpp
commandCurriculum_.accumulateFlightVel(bodyLinearVel_[0], bodyLinearVel_[1]);
```

### curriculumUpdate()

Add at the top:
```cpp
commandCurriculum_.update();
```

---

## Files to modify

| File | Change |
|------|--------|
| `command_curriculum.hpp` | **Create** — full class implementation |
| `cfg.yaml` | Remove `height_command:`, add `command:` section |
| `trainManager.hpp` | init, reset_cmd, reset (twice), sim loop, curriculumUpdate |
| `raibotController.hpp` | No change |
| `model.py` | No change |
| `Environment.hpp` | No change |

---

## Compile after all changes

```bash
source ~/venvs/.railab/bin/activate
cd /home/allen/allen/raisim/raisim-gym-raibo2-main
cmake . -DPYTHON_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release \
        -Draisim_DIR=/home/allen/allen/raisim/raisim_install/lib/cmake/raisim
make -j$(nproc)
```
