# CommandCurriculum — Code Structure (2026-05-09)

Supersedes `command_curriculum_0508.md`. Major redesign: limit advancement now happens **only during evaluation**, based on the greedy policy's performance, not the stochastic training policy.

---

## Design concept

The previous version filled quality buffers during both training rollouts and evaluate(), then advanced limits every PPO iteration via `update()`. This caused the pass rate to reflect the stochastic training policy (5% success), making limit advancement impossible in practice.

The new version:
- Buffers accumulate freely during training (they are wiped before each eval anyway)
- `clearBuffers()` is called immediately before `evaluate()` — removes all training-rollout contamination
- `evaluate()` runs the greedy policy for 1200 steps across 200 envs (~1000 episodes)
- `advanceLimits()` is called immediately after `evaluate()` — sees only greedy-policy episodes
- `eval_every_n` reduced from 100 to 50 iterations

---

## Member layout

### Shared across all 200 envs (`inline static`)

| Member | Role |
|---|---|
| `lim_h_` | Height limit: h_cmd sampled from `[h_start_, h_start_ + lim_h_]`. Starts at 0. |
| `lim_px_`, `lim_nx_`, `lim_py_`, `lim_ny_` | Per-axis XY velocity limits for +x, −x, +y, −y. Start at `xy_start`. |
| `buf_h_`, `buf_px_`, `buf_nx_`, `buf_py_`, `buf_ny_` | `deque<bool>` — no size cap. Cleared before each eval, filled during eval. |
| `buf_mutex_` | Protects buffer writes — `recordEpisodeDone` is called from OpenMP parallel context. |
| `eval_success_count_` | Episodes ending with `jumpDoneReason_ == 1` in current eval. |
| `eval_total_count_` | All episodes recorded since last `clearBuffers()`. |

**Removed from 0508:** `quality_window_`, `num_envs_`, `update_call_count_`.

### Per-instance

| Member | Role |
|---|---|
| `h_cmd_`, `vx_cmd_`, `vy_cmd_` | Command sampled at episode start, held for the episode, used at `recordEpisodeDone`. |
| `flight_vx_sum_`, `flight_vy_sum_`, `flight_steps_` | Episode-level accumulator for mean body-frame flight velocity. Reset on episode end. |
| `success_threshold_` | Minimum eval success rate (jumpDoneReason==1 / total) before any limit advances. |
| Config params | `h_start_`, `advance_delta_h_`, `advance_delta_xy_`, `quality_thresh_h_`, `quality_thresh_xy_`, `quality_rate_`, `randomize_`, `fixed_*`. Identical across envs; stored per-instance for local reads. |

---

## Methods

### `init(cfg)`

Reads all config params. One-time static initialization (guarded by `static bool initialized`) sets shared limits to their starting values. Does NOT increment `num_envs_` (removed). Resets per-instance command and flight accumulator.

### `accumulateFlightVel(vx_body, vy_body)`

Unchanged. Called every control step during Phase 2 from `trainManager::updateJumpPhase()`.

### `recordEpisodeDone(success, peak_height)`

Called from `trainManager::reset_env()` whenever an episode ends (`jumpDoneReason_ != 0`).

1. Computes `mean_vx`, `mean_vy`; resets per-instance flight accumulator.
2. Acquires `buf_mutex_`.
3. Increments `eval_total_count_`; if `success`, increments `eval_success_count_`.
4. Pushes to XY and height quality buffers (same `success && quality_check` logic as before).
5. **No pop_front** — no size cap. Buffers grow freely until `clearBuffers()`.

This is called during both training rollouts and eval. Training-rollout entries are wiped by `clearBuffers()` before the next eval. Only eval entries matter for `advanceLimits()`.

### `clearBuffers()`

Called from runner.py immediately before `evaluate()`.

Clears all five deques and resets `eval_success_count_` and `eval_total_count_` to zero.

### `advanceLimits()`

Called from runner.py immediately after `evaluate()`.

1. If `eval_total_count_ == 0` or `!randomize_`: return.
2. Compute `success_rate = eval_success_count_ / eval_total_count_`.
3. If `success_rate < success_threshold_`: return without advancing anything.
4. For each dimension: compute `passRate = true_count / buf.size()`. If `passRate >= quality_rate_`: advance that limit by its delta.

**Pass rate denominator is total eval episodes (Option A)** — not just successful ones. This means `quality_rate` must be set below `success_threshold`. A `h_rate` of 0.80 means 80% of ALL eval episodes both landed successfully AND hit the target height.

### `setLimits(lim_h, lim_px, lim_nx, lim_py, lim_ny)`

Sets all five shared limits directly. Used by debug.py to restore the limits saved at a checkpoint, so `sampleCommand()` gives commands in the correct ranges for that checkpoint.

### `update()`

**Removed.** No longer called. `curriculumUpdate()` in trainManager no longer calls anything on the command curriculum (reward `applyCurriculum` calls remain untouched).

### `sampleCommand(gen)`

Called from `trainManager::reset_env()` at every episode start. When all limits are 0, every branch returns `(h_start_, 0, 0)` — there is no variation in commands.

**Updated 2026-05-11:** commands are quantized to 2 decimal places at the end of the randomize branch:

```cpp
h_cmd_  = std::round(h_cmd_  * 100.0) / 100.0;
vx_cmd_ = std::round(vx_cmd_ * 100.0) / 100.0;
vy_cmd_ = std::round(vy_cmd_ * 100.0) / 100.0;
```

Each `advance_delta_h=0.1` step introduces exactly 10 new height commands instead of ~100. The fixed-command branch (`!randomize_`) returns before the rounding and is unaffected.

---

## Runner.py integration

**Updated 2026-05-11:** eval block moved to the bottom of the training loop (after `ppo.update()`), so `full_N.pt` contains the policy after iter N's gradient step. `pre_stats` and `post_stats` are read before and after `advance_curriculum_limits()` respectively.

```python
# At the BOTTOM of the loop, after ppo.update() — every eval_every_n=50 iterations:
env.clear_curriculum_buffers()
rew_info = evaluate({"actor": loaded_graph}, env, cfg, max_step=2 * n_steps)
pre_stats = env.curriculum_stats()   # limits the eval ran at — used for printing
env.advance_curriculum_limits()
post_stats = env.curriculum_stats()  # limits after advancement — used for CSV and wandb

# Append snapshot to per-run CSV log (pre_stats: consistent eval-time snapshot).
with open(saver.data_dir + "/command_limits.csv", 'a') as _f:
    _f.write("{},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f},{:.4f}\n".format(
        update,
        pre_stats["lim_h"],  pre_stats["lim_px"], pre_stats["lim_nx"],
        pre_stats["lim_py"], pre_stats["lim_ny"],
        pre_stats["h_rate"], pre_stats["px_rate"], pre_stats["nx_rate"],
        pre_stats["py_rate"], pre_stats["ny_rate"]))

# [DEBUG] Print eval stats using pre_stats (limits the eval actually saw):
# eval success_rate / total
# h_rate / lim_h      ← pre-advancement lim_h
# px_rate / lim_px
# nx_rate / lim_nx
# py_rate / lim_py
# ny_rate / lim_ny
```

The CSV (`command_limits.csv`) is written in the training run directory alongside checkpoints. Each row is a self-contained eval snapshot: `iteration, lim_h, lim_px, lim_nx, lim_py, lim_ny, h_rate, px_rate, nx_rate, py_rate, ny_rate`. Limits and rates all from `pre_stats`. Advancement outcome is implicit — visible as the difference between consecutive rows' limits.

---

## debug.py integration

After loading obs scaling stats, debug.py reads `command_limits.csv` from the weight directory, finds the row matching the checkpoint iteration number, and calls:

```python
env.set_curriculum_limits(lim_h, lim_px, lim_nx, lim_py, lim_ny)
```

After this, `sampleCommand()` in C++ is called automatically on each episode reset and samples commands randomly within those limits. debug.py reverse-normalizes `obs[0:3]` each episode to read the actual h_cmd/vx_cmd/vy_cmd assigned by `sampleCommand()`.

If `command_limits.csv` is not found (e.g., old checkpoints), debug.py prints a warning and falls back to all-zero limits (h_cmd = h_start_ = 0.7 always).

---

## Episode count during evaluate()

- 200 envs, all freshly reset before evaluate() starts
- 1200 steps = 2 × n_steps = 2 × (6.0 / 0.01)
- Successful episode: ~210 steps → ~5 complete episodes per env → ~1000 total episodes
- Cut-off episodes (started near step 1000+ and not finished by step 1200) are not recorded — no `recordEpisodeDone()` call

---

## cfg.yaml parameters (`environment.command`)

```yaml
randomize: true
fixed_h: 0.8          # [randomize=false only]
fixed_vx: 0.0
fixed_vy: 0.0
h_start: 0.7                    # minimum (and initial) height command (m)
xy_start: 0.0                   # initial XY limit (m/s)
advance_delta_h: 0.1            # height limit increment per successful eval
advance_delta_xy: 0.0           # XY limit increment (0 = XY disabled for now)
quality_threshold_h: 0.1        # |peak_height - h_cmd| < this to count as pass
quality_threshold_xy: 0.1       # |mean_flight_vel - cmd| < this
quality_rate: 0.80              # fraction of ALL eval episodes that must be (success && quality)
success_threshold: 0.90         # minimum eval success rate before any limit advances
# quality_window removed — buffers are cleared before each eval; no rolling window needed
```

---

## Chain of responsibility (C++ → Python)

| Method | command_curriculum | trainManager | Environment | VectorizedEnvironment | Python |
|---|---|---|---|---|---|
| `clearBuffers` | ✓ | `clearCurriculumBuffers()` | `clearCurriculumBuffers()` | `clearCurriculumBuffers()` | `env.clear_curriculum_buffers()` |
| `advanceLimits` | ✓ | `advanceCurriculumLimits()` | `advanceCurriculumLimits()` | `advanceCurriculumLimits()` | `env.advance_curriculum_limits()` |
| `setLimits` | ✓ | `setCurriculumLimits(...)` | `setCurriculumLimits(...)` | `setCurriculumLimits(...)` | `env.set_curriculum_limits(...)` |
| `getStats` [DEBUG] | ✓ | `getCurriculumStats()` | `getCurriculumStats()` | `getCurriculumStats()` | `env.curriculum_stats()` |

Note: `setLimits` calls on `environments_[0]` only — the inline static members are shared, so one call propagates to all envs.
