# 0629 — Self-Collision Investigation and Fix

## Motivation

The policy exhibits a failure mode where legs cross through each other (particularly front legs during push/flight). In the original code, any non-foot body contact with any object terminated the episode via the contact loop in `isTerminalState()`. The goal was to:
1. Remove self-collision as a terminal condition.
2. Add `basic_self_collision` as a per-step penalty instead.

---

## What `isSelfCollision()` Does (and Does Not Do)

RaiSim's `contact.isSelfCollision()` is supposed to return `true` when both colliding bodies belong to the same articulated system. In this RaiSim version and with this URDF, **it does not work correctly for non-adjacent cross-leg contacts**.

Specifically:
- Contacts between adjacent bodies (TORSO↔HIP, HIP↔THIGH, THIGH↔SHANK) are correctly excluded from collision detection (they'd always be in contact due to proximity).
- Contacts between **non-adjacent leg bodies** (e.g., LF_SHANK ↔ RF_THIGH, LF_THIGH ↔ RF_THIGH) **DO generate physics contacts**, but `isSelfCollision()` returns `false` for them.

This means:
- The original fix (`if (contact.isSelfCollision()) continue;`) silently did nothing.
- `basic_self_collision` counting via `if (contact.isSelfCollision())` also always returned 0.
- The legs physically pass through each other with no force interaction — only contacts are detected, not resolved physically. This is consistent with RaiSim's default behavior (self-collision physically disabled but contact detection still firing for non-adjacent pairs).

---

## Diagnosis Method

A multi-layer debug chain was added to identify the terminating body at the moment of terminal:

1. `trainManager.hpp`: `lastTerminalBodyName_` member, saved in `reset_env()` before clearing (parallel to `lastJumpDoneReason_`). Set inside `isTerminalState()` contact loop at the moment of terminal.
2. `Environment.hpp`: `getLastTerminalBodyName()` forwarded to manager.
3. `VectorizedEnvironment.hpp`: `getLastTerminalBodyName()` forwarding `environments_[0]`.
4. `raisim_gym.cpp`: pybind `.def("getLastTerminalBodyName", ...)`.
5. `RaisimGymVecEnv.py`: `get_last_terminal_body_name()`.
6. `debug.py`: printed at terminal line as `body: RF_THIGH[ext]`.

Key insight: `getContactDebugInfo()` called from Python after `env.step()` returns shows **post-reset** contacts, not the contacts that fired the terminal. The terminal fires inside the sub-step loop (at 2.5ms resolution), after which `perAgentStep()` calls `reset()`, clearing the world state before Python can read it. The only way to capture the terminating contact is to save it inside `isTerminalState()`.

**Observed output:** `Terminal at step 32 | reason: FALL | body: RF_THIGH[ext]`

At step 31 the robot was fully airborne (no contacts). At step 32 RF_THIGH shows as `[ext]` (not self-collision per `isSelfCollision()`), but the robot cannot have traveled to the ground from mid-air in 2.5ms at 45° tilt — it must be LF_SHANK or LF_THIGH crossing and contacting RF_THIGH. The `[ext]` tag confirms `isSelfCollision()` is broken for this cross-leg pair.

---

## The Correct Fix

Replace every use of `contact.isSelfCollision()` with:

```cpp
contact.getPairObjectIndex() == robot_->getIndexInWorld()
```

If the paired object in the contact is the robot itself, both bodies belong to the same articulated system — this is a true self-collision regardless of what `isSelfCollision()` reports.

### Changes made

**`trainManager.hpp` — `isTerminalState()`:**
```cpp
// Before (broken):
if (contact.isSelfCollision()) continue;

// After (correct):
if (contact.getPairObjectIndex() == robot_->getIndexInWorld()) continue;
```

**`trainManager.hpp` — `basic_self_collision` in `updateReward()`:**
```cpp
// Before (always 0):
if (contact.isSelfCollision()) selfColScore += 1.0;

// After (correct):
if (contact.getPairObjectIndex() == robot_->getIndexInWorld()) selfColScore += 1.0;
```

**`trainManager.hpp` — `getContactDebugInfo()`:**
```cpp
// Before:
s += name + (contact.isSelfCollision() ? "[self]" : "[ext]") + " ";

// After:
bool isSelf = (contact.getPairObjectIndex() == robot_->getIndexInWorld());
s += name + (isSelf ? "[self]" : "[ext]") + " ";
```

After this fix, cross-leg contacts (RF_THIGH↔LF_SHANK etc.) are correctly detected as intra-robot contacts, no longer terminate the episode, and are counted by `basic_self_collision`.

---

## Additional Context

- **Flip terminal (reason 4):** the body-tilt check (`rot_.e()(2,2) < 0.0`) was originally coded as `jumpDoneReason_ = 2` (same as FALL). Changed to `jumpDoneReason_ = 4` (FLIP) to distinguish it from contact-loop terminals for debugging. The `debug.py` reason dict updated accordingly.
- **`basic_self_collision` curriculum:** `correction`, coeff `-5.0 >> -20.0`. Counts unique intra-robot contact pairs per step (using `contact.skip()` to avoid double-counting).
- **Physical note:** RaiSim does not resolve self-collision forces (legs pass through each other). The contacts are detected but not physically constrained. `basic_self_collision` penalizes the detected events, providing a gradient signal even without physical force feedback.
