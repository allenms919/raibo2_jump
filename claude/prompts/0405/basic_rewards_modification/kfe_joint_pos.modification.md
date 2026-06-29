# kfe_joint_pos modification prompt

You are modifying only the `kfe_joint_pos` term for the jump task.
Do not change any other reward, penalty, phase logic, terminal logic,
observation, command, or curriculum code in this edit.

## Goal

Remove the old broad `nominal_joint_pos` logic for KFE usage and add a
separate `kfe_joint_pos` term based on a smooth nominal-centered
piecewise exponential penalty.

This term should:
- prefer the nominal KFE standing angle softly,
- still allow the large KFE excursions required for jumping,
- provide continuous shaping inside the normal range,
- grow more strongly outside the normal range,
- be implemented through a separately computed
  `kfeJointNominalScore_` value,
- keep the reward update section simple and uncluttered.

## KFE definition

Use the project's KFE angle convention described below:

- Rotation axis: same +y-axis convention as HFE.
- `0 rad` means the shank is collinear with the thigh.
- KFE is defined relative to the thigh angle.
- Nominal standing KFE is strongly flexed.

Nominal standing KFE:
- `q0 = -1.1197 rad` (~-64 deg)

Normal KFE range for jump:
- lower boundary: `-2.3562 rad` (-135 deg)
- upper boundary: `-0.7854 rad` (-45 deg)

Risk asymmetry:
- going below `-135 deg` is more concerning -> weight `2`
- going above `-45 deg` is less concerning -> weight `1`

## Penalty design

Use a nominal-centered piecewise exponential penalty of the form:

- left side (`q < q0`):
  `2 * (exp(k_left * (q0 - q)) - 1)`
- right side (`q >= q0`):
  `1 * (exp(k_right * (q - q0)) - 1)`

The gains are tuned so that the **raw exponential part**
`exp(...) - 1` equals `0.5` at the normal-range boundaries.

Use these precomputed constants:

- `q0 = -1.1197`
- `k_left = 0.3279`
- `k_right = 1.2129`

So the final KFE penalty is:

```cpp
if (q < -1.1197) {
  penalty = 2.0 * (std::exp(0.3279 * (-1.1197 - q)) - 1.0);
} else {
  penalty = 1.0 * (std::exp(1.2129 * (q + 1.1197)) - 1.0);
}
```

## Required implementation style

Keep the reward update code simple.

Do **not** place the full KFE penalty logic directly inside the
`rewards_->record(...)` call.

Instead:

1. create and compute a separate scalar
   `kfeJointNominalScore_` in a dedicated calculation block,
2. sum the four KFE joint contributions there,
3. later record it simply as:
   `rewards_->record("kfe_joint_pos", kfeJointNominalScore_);`

## Joint indexing

Assume the joint order is:

- LF_HAA, LF_HFE, LF_KFE,
- RF_HAA, RF_HFE, RF_KFE,
- LH_HAA, LH_HFE, LH_KFE,
- RH_HAA, RH_HFE, RH_KFE

So the KFE joints are at indices:
- `2, 5, 8, 11`

A loop version using `3 * i + 2` is preferred.

## Expected implementation sketch

Use a separate computation block similar to this:

```cpp
kfeJointNominalScore_ = 0.0;

for (int i = 0; i < 4; ++i) {
  double q = gc_.tail(nJoints_)(3 * i + 2);
  double penalty = 0.0;

  if (q < -1.1197) {
    penalty = 2.0 * (std::exp(0.3279 * (-1.1197 - q)) - 1.0);
  } else {
    penalty = 1.0 * (std::exp(1.2129 * (q + 1.1197)) - 1.0);
  }

  kfeJointNominalScore_ += penalty;
}
```

Then in the reward recording section, keep only:

```cpp
rewards_->record("kfe_joint_pos", kfeJointNominalScore_);
```

## Additional constraints

- Do not fold this logic back into `nominal_joint_pos`.
- Do not use a dead-zone flat penalty for KFE.
- Do not use cosine shaping.
- Do not modify `haa_joint_pos` here.
- Do not change `basic_joint_speed`, `basic_joint_accel`,
  `basic_smoothness`, or other base reward terms.
- If `nominal_joint_pos` is still present and overlaps conceptually with
  this KFE logic, remove or stop using that broad term rather than
  duplicating KFE posture penalties.

## Output requirement

Provide:
1. the exact code change,
2. where `kfeJointNominalScore_` should be declared and computed,
3. a short explanation of why this exponential shaping is preferable to
   a wide flat dead-zone for KFE in the jump task.