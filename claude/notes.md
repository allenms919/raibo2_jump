# Project Notes

## GRU Hidden State Reset Policy (2026-06-30)

**Decision: no per-episode hidden state reset for quick training runs.**

Per-episode reset (zeroing `actor.hidden` at every episode boundary within a rollout, and using `forward_with_episode_resets()` step-by-step in the PPO update) was tested in run `06-29-21-56-58`. The run reached 1.2 m and reliably tracked the command, confirming the reset does not hurt learning quality. However, the step-by-step Python loop in the PPO update caused a **5× slowdown** (2 s → 10 s/iter) compared to the single batched cuDNN GRU call.

**Current behavior (reverted):** `actor.hidden` is reset to `None` once per rollout iteration via `ppo.reset()` → `actor.reset()` at the top of the training loop. Within a rollout, h carries across episode boundaries. The PPO update uses a single batched GRU call.

**When to switch back to per-episode reset:** When building the teacher actor for teacher-student distillation. At that point, enable:
- `actor.reset_hidden_for_dones(dones)` after each `ppo.step()` in `runner.py`
- Yield `dones_batch` from `RecurrentRolloutStorageActorOnly.mini_batch_generator_inorder()`
- `RecurrentActor.evaluate()` will then call `forward_with_episode_resets()` automatically

The code for all three is already in place — just needs to be re-wired.
