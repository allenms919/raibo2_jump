# Major Bug 2: Single Curriculum Clock Cannot Track Phase-Sequential Learning

## Context

After identifying the kernel suppression bug (0405_major_bug.md), two fixes were applied:
1. `basic_smoothness` and `basic_smoothness2` made fixed at full strength (−3.6, −1.8) from iteration 0
2. `torque_alpha` reduced from 0.118 to 0.012 so joint_torque penalty is small at operating torques

Despite these fixes, the policy at iteration 600 still showed catastrophic smoothness penalties (>100 mean per step) and could not learn push behavior.

## The Learning Timeline Problem

The 4-phase jump task has an inherent sequential structure in how phases are learned:

- **Prep phase**: learned early — occupies ~100 steps per episode, rewards available from step 0, policy spends most gradient steps here
- **Push phase**: learned later — only ~10 steps per episode initially, entered only after 1 second of prep
- **Flight/Land**: learned even later

The policy naturally learns prep first, then push, then later phases. This ordering is not chosen — it is forced by episode structure.

## How the Bug Manifests

**Case 1 — Smoothness fixed at full value (−3.6):**

When the untrained policy first enters push phase, the GRU has never been trained on the push one-hot. It outputs large, erratic action changes (phase transition shock). This immediately gives:

```
raw smoothness ≈ 30   →   −3.6 × 30 = −108
exp(0.1 × −108) ≈ 10⁻⁵   →   kernel ≈ 0
```

All gradients vanish — including the gradient of smoothness itself:
```
d(kernel)/d(smoothness) = positiveSum × 0.1 × exp(0.1 × negSum) × (−3.6) ≈ 0
```

The policy receives no learning signal from push phase at any iteration. It learns only that smooth standing is rewarded in prep, and push phase becomes a black box.

**Case 2 — Smoothness through `correction` curriculum (`0.0 >> −3.6`):**

The correction curriculum has format `[0, 0.2, 0.994]`, meaning the factor **starts at 0.2** (not 0.0) and approaches 1.0 via `factor = factor^0.994` each iteration. By iteration 600, the factor is already at 0.957 — essentially full strength.

Early in training (when push phase is first explored), the penalty is already at 20–50% of its final value — still large enough to collapse the kernel during erratic push exploration.

**The result in both cases:** The policy learns smooth behavior in prep (gradient flows there), but push phase learning is blocked. The policy converges to "stand still and wait" in prep, then fails immediately upon entering push.

## Root Cause

The `correction` curriculum is a **single clock** that advances based on total iteration count, with no awareness of which phases have actually been learned. Penalties calibrated for *trained prep behavior* are applied at full (or near-full) strength when the policy is still an *untrained push explorer*.

This is a phase-agnostic penalty applied to a phase-sequential learning problem. The penalty level appropriate for a stable, trained prep policy is too high for the untrained push policy seeing the push one-hot for the first time.

## Key Observation

The policy does NOT learn that twitching is bad in push phase. It simply receives zero gradient from push phase and cannot learn anything there. It only learns that twitching is bad in prep phase — where gradient flows freely because the policy is stable and penalties are proportional to learned behavior.

## What Would Be Needed

Phase-specific curriculum rates: push-phase penalties should use a separate, much slower curriculum that starts near zero, so smoothness (and other penalties) stay small until push phase behavior is actually being explored — then ramp up once the policy has discovered rough push motion. A single shared curriculum cannot serve both prep (fast learning) and push (slow learning) simultaneously.
