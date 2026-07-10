# Version 2 Design Document

This document records the architectural and structural decisions made for the Version 2 redesign of the Raibo2 jump training framework. Reward design is intentionally excluded — it will be discussed and documented separately.

---

## Motivation

Version 1 produced a working vertical jump (1.2 m) but has several problems that block reliable sim-to-real transfer and make the training structure fragile:

- **GRU hidden state distribution shift**: In real-world deployment the robot stands idle waiting for a command. The GRU hidden state drifts into a region never seen during training (which always starts from a crouched reset). This causes the robot to sometimes fail to respond to commands or fail to stop a motion once triggered. Observed in a side-flip task at the lab.
- **Privileged observations in actor**: Body linear velocity, body height, and foot GRF are in the actor observation but are not available from proprioception alone in the real world.
- **Teacher-student dropped**: The mentor confirmed this is overkill for the jump task. Stay within a limited observation space instead.
- **Phase-segmented reward structure**: Rewards gated per phase are not Markovian. The mentor recommended rewards that are active throughout the episode.
- **Training speed**: num_envs=200, num_threads=32, max_time=6s are all larger than necessary, slowing iteration.

---

## 1. Training Hyperparameters

Changes from Version 1 based on mentor feedback (2026-06-30 meeting):

| Parameter | V1 | V2 | Reason |
|---|---|---|---|
| `num_envs` | 200 | ~100 | Training speed scales linearly; 100 is enough |
| `num_threads` | 32 | 8 or 12 | CPU has max 16 concurrent threads; 32 is wasteful |
| `max_time` | 6.0 s | 3–4 s | Real jump completes in 3–4 s |
| `num_mini_batches` | 4 | 2 | Fewer splits = less gradient noise per batch |
| `num_learning_epochs` | 16 | 16–32 | 16 is fine; 32 gives better sample efficiency at some on-policy drift cost |
| `entropy_coef` | 5e-3 | 5e-3 | Confirmed appropriate |
| `basic_smoothness2` | active | consider removing | Mentor noted it can be over-constraining; evaluate empirically |

---

## 2. Architecture: MLP-only

### Decision: Drop GRU, use flat MLP with frame history

The GRU is replaced with a flat MLP that receives a fixed number of stacked historical observation frames as input. This eliminates the hidden state distribution shift problem: the MLP has no persistent internal state between episodes, so there is no difference between a robot that just started an episode and one that has been standing for 10 seconds.

### Frame selection

**Requirements:**
- Frames 0–2: dense recent spacing for velocity estimation via finite difference of joint angles and orientation
- Frames 4–16: short dynamics, acceleration signal
- Frame 30: weak push-off signature still visible in joint history during early flight (0.3s back)
- No need to reach further: phase is given explicitly (see Section 4), so phase detection from history is not required

**Selected frames: `{0, 1, 2, 4, 8, 16, 30}` — 7 frames**

| Frame | Time back | Purpose |
|---|---|---|
| 0, 1, 2 | 0–0.02 s | Velocity estimation |
| 4, 8 | 0.04–0.08 s | Acceleration, short dynamics |
| 16 | 0.16 s | Within-phase motion trend |
| 30 | 0.30 s | Weak push-off signature during early flight |

### Network dimensions

Actor obs per frame (proprio only, after removing privileged info): **42-dim**
- Body orientation (row 2 of rot matrix): 3
- Body angular velocity: 3
- Joint angles: 12
- Joint velocities: 12
- Previous action: 12

History input: 7 × 42 = **294-dim**

Non-stacked inputs (given directly to MLP, not repeated per frame):
- Command (target height, target vx, target vy, yaw_rate): 4-dim (TBD — command structure depends on reward design)
- Jump phase (2-bit Gray code): 2-dim

Total MLP input: ~300-dim

**MLP architecture: 512 → 256 → 128 → 12**

The first hidden layer is 512 to avoid a bottleneck on the ~300-dim input. This is wider than V1's mapper (256 → 128) to compensate for the loss of the GRU's compressed temporal representation.

### Critic

Critic receives the full actor obs (all frames, non-stacked inputs) **plus** the privileged information that was removed from the actor:
- Body linear velocity (world frame): 3-dim
- Body height above ground: 1-dim
- Foot GRF (3D × 4 feet, body frame): 12-dim

Critic architecture: TBD (likely 512 → 256 → 128, same as V1).

---

## 3. Observation Space

### Actor observation (non-privileged)

| Component | Dim | Stacked in history? |
|---|---|---|
| Command (h, vx, vy, yaw) | 4 | No |
| Jump phase (2-bit Gray code) | 2 | No |
| Body orientation (rot row 2) | 3 | Yes |
| Body angular velocity | 3 | Yes |
| Joint angles | 12 | Yes |
| Joint velocities | 12 | Yes |
| Previous action | 12 | Yes |

**Removed from actor vs. V1:** body linear velocity [50:53], body height [53], foot GRF [54:66].

### Privileged observations (critic only)

| Component | Dim |
|---|---|
| Body linear velocity (world frame) | 3 |
| Body height above ground | 1 |
| Foot GRF (3D × 4, body frame) | 12 |

---

## 4. Jump Phase State Machine

### States (2-bit Gray code encoding)

| Bits | Name | Description |
|---|---|---|
| 00 | Stand | Robot stands and waits for jump command |
| 01 | Push | Robot crouches and executes push-off |
| 11 | Flight | Robot is fully airborne |
| 10 | Land | Robot has touched down, stabilizing |

The 2-bit encoding is a Gray code: each transition flips exactly one bit. Each bit carries independent physical meaning:
- Bit 1 (left): 0 = pre-takeoff (Stand, Push), 1 = post-takeoff (Flight, Land)
- Bit 0 (right): 0 = **steady command** (Stand, Land), 1 = **jump command** (Push, Flight)

Bit 0 is not just a phase descriptor — it doubles as the task's actual command signal, since the `00→01` transition is defined to fire exactly when a jump command is received. The robot doesn't need a separate command channel: bit0=1 tells it "execute the jump" (whether still pushing or already airborne), bit0=0 tells it "hold steady" (whether idle in Stand or absorbing/settling in Land). Note the target *posture* for "steady" still differs by phase — Stand targets nominal standing pose, Land targets a wider/flared landing pose — see the RSI section below for how this is shaped without violating the Markovian reward requirement.

All four states are uniquely identifiable from the 2-bit pair. This is more compact than a 4-bit one-hot with no loss of information.

### Transitions

| Transition | Condition |
|---|---|
| 00 → 01 | Jump command received (bounded random delay after entering Stand — see below) |
| 01 → 11 | All feet airborne for 0.02 s gate |
| 11 → 10 | Any foot contact for 0.02 s gate |
| 10 → 00 | All feet stably in contact for success duration (currently 1.0 s; landing-quality-based redesign of this condition — e.g. position/orientation stability instead of pure duration — is still open) |

The forward-only invariant is preserved, but it is now a **cyclic** invariant, not a monotonic one: `10 → 00` is a legal (in fact required) transition, since the FSM is a genuine cycle rather than V1's linear 4-phase chain. The implementation-level guard (`RSFATAL_IF(nextPhase <= jumpPhase_)` in V1) must become an adjacency check against the fixed cycle order (`0→1→2→3→0→...`), rejecting anything that isn't the one legal next state — same spirit (no skips, no reversals), different mechanism.

### Phase input to actor

In simulation: phase is determined by the FSM using ground-truth foot contact, exactly as in V1.
In real-world deployment: phase is provided by a separately trained state estimator (see Section 5).

The actor receives the phase as a **2-bit Gray code** [bit1, bit0] as described above.

### Stand state (00) in training

Unlike V1 (which skipped prep and started directly in push), V2 episodes can begin in the Stand state (00) — and, with RSI (see below), in any of the four states. Whenever the robot enters Stand (at episode start, or via the `10→00` loop-back after a successful landing), the jump command fires after a **bounded random delay** — e.g. sampled uniformly from roughly 1-4 s — not an unbounded or possibly-never-issued delay. This still ensures the policy learns to wait in standing and respond to the command rather than learning episode-structure shortcuts (e.g. "always crouch at t=0.3s"), without leaving Land-start episodes (see RSI below) in an unresolvable state if the command happened to never arrive before the episode timed out.

### Crouch + Push as a single phase

Crouch and Push are merged into one phase (01) rather than separated. This is consistent with the mentor's guidance to reduce phase segmentation and keep rewards Markovian. The policy learns the full linked crouch→push motion as a single continuous behavior rather than two separately gated sub-behaviors.

Starting from standing (rather than a crouch reset as in V1) is also mechanically better for maximum jump height: the robot can build momentum through the full range of motion.

### Random State Initialization (RSI) and phase-dependent episode success

V1 already used a one-phase version of RSI: every episode was reset directly into a crouched Push-phase state, skipping Stand/Prep entirely, because starting from scratch made discovery too hard. V2 generalizes this: since the FSM is now a genuine cycle rather than a linear chain, there's no reason RSI should only ever drop the robot into one specific point in it. Each episode's starting phase is sampled from all four states (Stand/Push/Flight/Land), with an appropriate starting `gc_`/`gv_` constructed for whichever phase is chosen (nominal standing for Stand, existing crouch pose for Push; Flight and Land starting states — e.g. sampling a physically plausible height+velocity for Flight, a post-impact absorbing pose for Land — are not yet designed). This is directly inspired by DeepMimic-style RSI and by Curriculum-Based Reinforcement Learning for Quadrupedal Jumping: A Reference-free Design (arXiv:2401.16337), though without a reference trajectory.

RSI requires redefining what "episode success" means, since a single fixed linear success condition (V1's "reach stable Land, terminate with +5") no longer fits every possible starting point. **Decision:** success is defined relative to the episode's starting phase, tracked as `startPhase_`:
- If the episode started in Stand, Push, or Flight: success = the robot lands and completes `10→00` (reaches Stand again). The episode terminates successfully at that instant.
- If the episode started in Land: success = the robot stabilizes, completes `10→00`, waits out the bounded random delay, and receives/acts on the next jump command (completes `00→01`). The episode terminates successfully at that instant — it does *not* need to also prove the resulting jump is executed well, since that's already covered by episodes that start in Stand/Push/Flight.

This was chosen over the simpler alternative (every episode just runs to a fixed timeout, regardless of start phase) because a pure-timeout episode has no terminal event tied to actually completing the maneuver being trained: e.g. `flight_vel` reward only reflects push-phase execution, so a near-flipping, poorly-executed push and a clean one could both simply run out the clock with no signal distinguishing them. A phase-appropriate success milestone reintroduces that missing terminal credit-assignment signal. The existing fall/flip/out-of-bounds terminals are unaffected by this — this only changes what counts as a *positive* terminal, layered on top of the existing negative ones.

**Open, not yet designed:**
- Concrete Flight-start and Land-start RSI state construction (what height/velocity/pose distributions are physically plausible and safe to drop the robot into).
- Whether the `10→00` condition itself should be redesigned (position/orientation-stability-based rather than pure duration) — noted above, still TBD.

---

## 5. Known Limitations and Future Work

### Velocity estimator (deferred)

The most significant known limitation of V2 is the absence of body velocity in the actor obs. This limits flight-phase awareness: the policy cannot reliably anticipate the landing moment or prepare leg configuration before impact.

The planned solution is a **separate velocity estimator** — a small feedforward network trained with supervision in simulation that takes proprioceptive history as input and outputs an estimated body velocity. Key properties:
- No integration → no IMU drift accumulation (unlike raw IMU integration in the real world)
- Trained in simulation with ground-truth velocity as label
- Output feeds into the same actor obs channel where body velocity currently sits in V1
- The actor architecture does not need to change when the estimator is added

This is deferred until the V2 policy structure is validated.

### State estimator (deferred)

In the real world, foot contact is not directly measurable. The FSM phase transitions (which use ground-truth contact in simulation) must be replaced by a learned state estimator — a small classifier that takes recent proprioceptive history and predicts the current phase (00/01/11/10).

The state estimator is trained with supervision in simulation (ground-truth phase labels from FSM). It likely needs a short history window of its own. Architecture is TBD.

This is deferred until the core V2 policy is working.

### Peak-height reward (proposal only)

One reward design idea discussed with the mentor: once the robot achieves its peak height, give a persistent dense reward; above the target height, no additional incentive. This would make the height signal denser and more Markovian than a one-shot flight increment. This is **not a fixed decision** — it is a proposal to evaluate when reward design begins.

---

## 6. Items Explicitly Dropped from V1

- **Teacher-student framework**: overkill for this task; dropped entirely
- **GRU architecture**: replaced by MLP with history stacking
- **Privileged actor obs** (body velocity, height, GRF): removed from actor; critic-only
- **Crouch reset**: replaced by standing reset + random command delay
- **Phase 0 (Prep)**: replaced by Stand state (00) with more realistic structure
- **`basic_smoothness2`**: to be evaluated; may be removed

---

## 7. Reward Design

**TBD — to be discussed and documented separately.**

The mentor's guidance (2026-06-30) that is relevant but not yet translated into concrete reward terms:
- Reduce total number of reward terms
- Rewards should be active throughout the episode (Markovian), not gated per phase
- Orientation and nominal pose rewards should apply equally in all phases
- Goal is performance (max height without falling), not precision command tracking
- Monitor per-joint-type mean torque (HAA, HFE, KFE separately), not just global max
- All joint groups should approach their hardware limits simultaneously for an efficient jump
