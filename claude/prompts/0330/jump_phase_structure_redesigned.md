# Jump Phase / Reward Redesign Prompt (0330)

Please modify the current jump-phase logic and related reward/stat-tracking code according to the following requirements.

## 1) New phase definition

Change the jump phases to:

- `phase0`: prep
- `phase1`: crouch
- `phase2`: push
- `phase3`: flight
- `phase4`: land

This is conceptually similar to the previous design, except that the old prep stage is now split into `prep` and `crouch`.

---

## 2) Initialization / phase0 intent

The current setup initializes the robot at nominal pose, which causes `phase0 -> phase1` to happen almost immediately.  
We want `phase0` to become a meaningful preparation stage.

### Required changes

- Set `initial_state_rand: True`
- However, **do not randomize initial velocity**
- Also **do not introduce any explicit positional target / target stance**
- You may comment out parts of the codes but do not delete them.
- The purpose is to allow the robot to start from mildly perturbed initial states and learn a useful prep stance on its own

### phase0 reward direction

In `phase0`, strengthen the following stability-oriented rewards relative to before:

- roll stability
- pitch stability
- left-right symmetry

Also:

- if `phase0` lasts longer than `2.0 s`, apply a penalty proportional to the excess duration
- use an excess-only form, e.g. conceptually `max(0, phaseTimer - 2.0)`

### phase0 -> phase1 transition

Keep the same stable-stance logic conceptually:

- all feet in contact
- low roll
- low pitch
- low asymmetry

But change the persistence threshold so that:

- stable condition must hold for at least `0.5 s` before `phase0 -> phase1`

---

## 3) phase1 = crouch

`phase1` is now **crouch**, not push.

Keep the same style of stability rewards in phase1:

- roll stability
- pitch stability
- symmetry

### New crouch-depth reward

At the end of `phase0`, store the base height as:

- `ph0_height`

Then, in `phase1`, define a crouch reward based on how much lower the current base height is compared to `ph0_height`.

Desired behavior:

- reward = `0` when current base height equals `ph0_height`
- reward increases as the base lowers
- reward saturates at `1` once base height reaches `0.25`
- going below `0.25` should not provide additional benefit
- tune the overall coefficient separately

In other words, use a clipped/normalized crouch-depth reward based on the drop from `ph0_height` toward `0.25`.

### phase1 -> phase2 transition

Use the same stability conditions as prep:

- feet contact maintained
- low roll
- low pitch
- low asymmetry

and additionally require that body/base height is sufficiently lowered before transitioning to push.

(Implement the crouch transition consistently with the new crouch semantics.)

---

## 4) phase2 = push

`phase2` is now **push**.

### Vertical velocity measurement change

For push-related vertical velocity evaluation, do **not** use an ambiguous “base vertical velocity” notion tied to body/local interpretation.

Use:

- the component of the base linear velocity along the **world-frame z-axis**

That is, evaluate upward motion with respect to world z.

### phase2 -> phase3 transition

Do **not** require all four feet to be airborne for the phase transition.

Instead:

- transition from `phase2` to `phase3` when the number of contacting feet is `<= 1`
- require this to persist briefly (same style as the existing short persistence logic)

### Full-airborne event inside phase3

Once the system has entered `phase3`, check whether an **all-feet-airborne** event occurs.

Required behavior:

- inside `phase3`, detect `allFeetAirborne()` only once
- when it happens for the first time, give a **one-time reward**
- then set a flag such as:
  - `hadAllFeetAirborneInPhase3_ = true`
- do not reward this event multiple times

This full-airborne event reward is separate from the `phase2 -> phase3` transition itself.

### phase2 transition-evaluation reward

Add a transition-evaluation reward for push:

- reward name: `ph2_eval_vertical_velocity`

Behavior:

- while in `phase2`, track the **maximum** upward vertical velocity
- use the **world-frame z-axis component** of base linear velocity
- at the moment of `phase2 -> phase3`, give a one-time reward proportional to this maximum value

This should be a transition-evaluation style reward, not a dense per-step reward that grows with time spent in phase2.

---

## 5) phase3 and phase4

For now, keep `phase3 flight` and `phase4 land` logic as they currently are, except for the phase index shift implied by the new phase structure.

In particular:

- `phase3`: flight
- `phase4`: land

No additional redesign is requested for these phases at this time beyond keeping the discussed `allFeetAirborne()` one-time event check inside phase3.

---

## 6) Rename / realign reward names and phase-specific bookkeeping

Because the phase structure has changed, reward names and any phase-index-based statistics/variables must be updated accordingly.

This is important.

For example:

- previously, old `phase1` effectively corresponded to push-like behavior
- now we inserted `crouch` as the new `phase1`
- therefore, push-related rewards/statistics should now belong to `phase2`, not `phase1`

So please:

- rename reward terms to match the new phase semantics
- rename internal tracking variables if needed
- move phase-specific stats/reward logging to the correct new phase index
- ensure no old naming remains that would confuse `crouch` and `push`

Examples of the intended naming style:

- crouch-related rewards/statistics -> `ph1_*`
- push-related rewards/statistics -> `ph2_*`
- flight-related rewards/statistics -> `ph3_*`
- land-related rewards/statistics -> `ph4_*`

Please apply this consistently across:
- reward recording names
- internal cached statistics
- transition evaluation variables
- comments / code descriptions where relevant

---

## 7) General implementation notes

- Keep the FSM forward-only
- Do not allow phase decrement
- Preserve runtime clarity and maintainability
- Make the new phase semantics explicit in comments
- Ensure newly introduced one-time event rewards cannot be repeatedly exploited

Please update both:
- phase transition logic
- reward/stat tracking / naming

so that the codebase is fully consistent with the new 5-phase design.
