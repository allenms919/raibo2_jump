# hfe_joint_pos modification prompt

You are modifying only the `hfe_joint_pos` term for the jump task.
Do not change any other reward, penalty, phase logic, terminal logic,
observation, command, or curriculum code in this edit.

## Goal

Remove the old broad `nominal_joint_pos` logic for HFE usage and add a
separate `hfe_joint_pos` term based on a smooth nominal-centered
piecewise exponential penalty.

This term should:
- prefer the nominal HFE standing angle softly,
- still allow the large HFE excursions required for jumping,
- provide continuous shaping inside the normal range,
- grow more strongly outside the normal range,
- be implemented through a separately computed
  `hfeJointNominalScore_` value,
- keep the reward update section simple and uncluttered.

## HFE definition

Use the project's HFE angle convention described below:

- Rotation axis: +y axis of the robot body frame.
- `0 rad` means the thigh link is simply hanging from the body.
- Positive HFE means the thigh moves forward relative to that reference.

Nominal standing HFE:
- `q0 = +0.5598 rad` (~32 deg)

Normal HFE range for jump:
- lower boundary: `0.0 rad`
- upper boundary: `pi/2` (`1.5708 rad`, 90 deg)

Risk asymmetry:
- going below `0 rad` is more concerning -> weight `2`
- going above `90 deg` is less concerning -> weight `1`

## Penalty design

Use a nominal-centered piecewise exponential penalty of the form:

- left side (`q < q0`):
  `2 * (exp(k_left * (q0 - q)) - 1)`
- right side (`q >= q0`):
  `1 * (exp(k_right * (q - q0)) - 1)`

The gains are tuned so that the **raw exponential part**
`exp(...) - 1` equals `0.5` at the normal-range boundaries.

Use these precomputed constants:

- `q0 = 0.5598`
- `k_left = 0.7243`
- `k_right = 0.4011`

So the final HFE penalty is:

```cpp
if (q < 0.5598) {
  penalty = 2.0 * (std::exp(0.7243 * (0.5598 - q)) - 1.0);
} else {
  penalty = 1.0 * (std::exp(0.4011 * (q - 0.5598)) - 1.0);
}
```

## Required implementation style

Keep the reward update code simple.

Do **not** place the full HFE penalty logic directly inside the
`rewards_->record(...)` call.

Instead:

1. create and compute a separate scalar
   `hfeJointNominalScore_` in a dedicated calculation block,
2. sum the four HFE joint contributions there,
3. later record it simply as:
   `rewards_->record("hfe_joint_pos", hfeJointNominalScore_);`

## Joint indexing

Assume the joint order is:

- LF_HAA, LF_HFE, LF_KFE,
- RF_HAA, RF_HFE, RF_KFE,
- LH_HAA, LH_HFE, LH_KFE,
- RH_HAA, RH_HFE, RH_KFE

So the HFE joints are at indices:
- `1, 4, 7, 10`

A loop version using `3 * i + 1` is preferred.

## Expected implementation sketch

Use a separate computation block similar to this:

```cpp
hfeJointNominalScore_ = 0.0;

for (int i = 0; i < 4; ++i) {
  double q = gc_.tail(nJoints_)(3 * i + 1);
  double penalty = 0.0;

  if (q < 0.5598) {
    penalty = 2.0 * (std::exp(0.7243 * (0.5598 - q)) - 1.0);
  } else {
    penalty = 1.0 * (std::exp(0.4011 * (q - 0.5598)) - 1.0);
  }

  hfeJointNominalScore_ += penalty;
}
```

Then in the reward recording section, keep only:

```cpp
rewards_->record("hfe_joint_pos", hfeJointNominalScore_);
```

## Additional constraints

- Do not fold this logic back into `nominal_joint_pos`.
- Do not use a dead-zone flat penalty for HFE.
- Do not use cosine shaping.
- Do not modify `haa_joint_pos` here.
- Do not change `basic_joint_speed`, `basic_joint_accel`,
  `basic_smoothness`, or other base reward terms.
- If `nominal_joint_pos` is still present and overlaps conceptually with
  this HFE logic, remove or stop using that broad term rather than
  duplicating HFE posture penalties.

## Output requirement

Provide:
1. the exact code change,
2. where `hfeJointNominalScore_` should be declared and computed,
3. a short explanation of why this exponential shaping is preferable to
   a wide flat dead-zone for HFE in the jump task.