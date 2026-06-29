# CommandCurriculum — Code Structure (2026-05-08)

## Purpose

Quality-gated curriculum for jump height and directional velocity commands. All 200 training environments share a single curriculum state. Each env samples its own per-episode command from the current shared limits, records episode outcomes into a shared rolling quality buffer, and the limits advance when the buffer's pass rate meets the threshold.

---

## Member layout

### Shared across all 200 envs (`inline static`)

| Member | Role |
|---|---|
| `lim_h_` | Height limit: h_cmd sampled from `[h_start_, h_start_ + lim_h_]`. Starts at 0. |
| `lim_px_`, `lim_nx_`, `lim_py_`, `lim_ny_` | Per-axis XY velocity limits for +x, −x, +y, −y. Start at `xy_start`. |
| `buf_h_`, `buf_px_`, `buf_nx_`, `buf_py_`, `buf_ny_` | Rolling `deque<bool>` of size ≤ `quality_window_`. Each entry = episode outcome. |
| `buf_mutex_` | Protects buffer writes — `recordEpisodeDone` is called from OpenMP parallel context. |
| `num_envs_` | Count of instances created (incremented in `init()`). Used to gate `update()`. |
| `update_call_count_` | Monotonically incrementing call counter. Gate in `update()` fires on every `num_envs_`-th call. |

### Per-instance

| Member | Role |
|---|---|
| `h_cmd_`, `vx_cmd_`, `vy_cmd_` | Command sampled at episode start, held for the episode, used at `recordEpisodeDone`. |
| `flight_vx_sum_`, `flight_vy_sum_`, `flight_steps_` | Episode-level accumulator for mean body-frame flight velocity. Reset on episode end. |
| Config params | `h_start_`, `advance_delta_h_`, `advance_delta_xy_`, `quality_thresh_h_`, `quality_thresh_xy_`, `quality_rate_`, `quality_window_`, `randomize_`, `fixed_*`. Identical across envs; stored per-instance for local reads. |

---

## Methods

### `init(cfg)`

Reads all config params from `cfg["command"]`. One-time static initialization (guarded by `static bool initialized`) sets the shared limits to their starting values — only runs on the first env's call. All 200 calls increment `num_envs_`. Resets per-instance command and flight accumulator.

### `accumulateFlightVel(vx_body, vy_body)`

Called every control step during Phase 2 (flight) from `trainManager::updateJumpPhase()`. Accumulates body-frame vx/vy into the per-instance flight accumulator for mean velocity computation at episode end.

### `recordEpisodeDone(success, peak_height)`

Called from `trainManager::reset_env()` when `jumpDoneReason_ != 0`. `success = (jumpDoneReason_ == 1)`.

1. Computes `mean_vx`, `mean_vy` from per-instance flight accumulator; resets accumulator.
2. Acquires `buf_mutex_`.
3. Pushes to XY buffers using `>=` / `<=` so zero-command episodes populate both axes:
   - `vx_cmd_ >= 0`: push `success && |mean_vx − vx_cmd_| < quality_thresh_xy_` to `buf_px_`
   - `vx_cmd_ <= 0`: push same formula to `buf_nx_`
   - When `vx_cmd_ == 0`: both `buf_px_` and `buf_nx_` get the entry (checking |mean_vx| < thresh)
   - Same logic for vy / `buf_py_` / `buf_ny_`
4. Always pushes `success && |peak_height − h_cmd_| < quality_thresh_h_` to `buf_h_`.
5. Pops front of each buffer when size exceeds `quality_window_`.

**Episode outcome codes (jumpDoneReason_ in trainManager):**
- `1` = success (Phase 3 stable landing ≥ 1.0 s) → may push `true` if height within threshold
- `2` = fall (non-foot body contact or flip) → always pushes `false`
- `3` = timeout (episode ran full `max_time_` without terminal event) → always pushes `false`
- `0` = mid-episode rollout cut → not recorded (guard in `reset_env` blocks the call)

### `update()`

Called from `trainManager::curriculumUpdate()` once per env per PPO iteration — 200 calls total per iteration. Gate `++update_call_count_ % num_envs_ != 0` skips the first 199 calls and only executes on the 200th, ensuring limits advance exactly once per PPO iteration.

`ready(buf)`: true when `buf.size() >= quality_window_` AND `pass_rate >= quality_rate_`.

Five independent checks — each quantity advances only when its own buffer passes:
```
if (ready(buf_h_))  lim_h_  += advance_delta_h_;
if (ready(buf_px_)) lim_px_ += advance_delta_xy_;
if (ready(buf_nx_)) lim_nx_ += advance_delta_xy_;
if (ready(buf_py_)) lim_py_ += advance_delta_xy_;
if (ready(buf_ny_)) lim_ny_ += advance_delta_xy_;
```

Pass rate = fraction of buffer entries that are `true` = fraction of recorded episodes where the robot both succeeded AND tracked the command within threshold.

### `sampleCommand(gen)`

Called from `trainManager::reset_cmd()` at every episode start.

**Fixed mode** (`randomize_ = false`): returns `fixed_h_`, `fixed_vx_`, `fixed_vy_` directly.

**Randomized mode:**
1. 5%: zero command (`h_start_`, 0, 0).
2. 95%: sample XY from a 4-quadrant axis-aligned ellipse in (vx, vy) space. Each quadrant uses its own semi-axes (`lim_px_`/`lim_nx_` for x, `lim_py_`/`lim_ny_` for y). When all limits are 0, `r_max = 0` → `vx = vy = 0`.
   - Angle: uniform in `[0, π/2]` within quadrant.
   - Radius bimodal: 45% of 95% draw from `[0, 0.8 * r_max]`; 50% of 95% draw from `[0.8, 1.0] * r_max`. Emphasises boundary and interior samples equally.
3. Height: independent draw. 5% → `h_start_`; 45% → uniform in lower 80% of `[h_start_, h_start_ + lim_h_]`; 50% → top 20%. When `lim_h_ = 0`, all branches return `h_start_`.

---

## Buffer fill rate

With 200 envs, ~2 complete episodes per env per rollout (episodes ~200 steps in a 600-step rollout), all buffers receive ~400 entries per PPO iteration. `quality_window = 20000` → buffer fills in ~50 iterations. `lim_h_` can first advance ~50 iterations after episodes start completing successfully.

---

## cfg.yaml parameters (`environment.command`)

```yaml
randomize: true/false
fixed_h: 0.8        # height when randomize=false
fixed_vx: 0.0
fixed_vy: 0.0
h_start: 0.7                  # minimum (and initial) height command (m)
xy_start: 0.0                 # initial XY limit (m/s)
advance_delta_h: 0.1          # height limit increment per passing quality check
advance_delta_xy: 0.0         # XY limit increment (0 = XY disabled for now)
quality_threshold_h: 0.1      # |peak_height - h_cmd| must be < this to count as pass
quality_threshold_xy: 0.1     # |mean_flight_vel - cmd| must be < this
quality_rate: 0.95            # fraction of quality_window that must be true to advance
quality_window: 20000         # rolling buffer size (episodes)
```
