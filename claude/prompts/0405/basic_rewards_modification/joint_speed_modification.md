# joint_velocity modification prompt

You are modifying only the joint velocity penalty term for the jump task.
Do not change any other reward, penalty, phase logic, terminal logic,
observation, command, or curriculum code in this edit.

## Goal

Replace the old joint velocity penalty logic with a smooth exponential
velocity-risk penalty that is better suited for jumping.

The new design should:

- keep the penalty exactly zero at zero joint velocity,
- account for both positive and negative velocity symmetrically,
- provide continuous risk shaping before 20 rad/s,
- make velocities near 20 rad/s already quite expensive,
- grow rapidly above 20 rad/s,
- still avoid over-restricting normal jump motion at moderate speed.

## Recommended penalty form

Use a per-joint exponential risk penalty:

```cpp
p_j(qd_j) = 0.118 * (std::exp((qd_j * qd_j) / (13.3 * 13.3)) - 1.0)
```

Then average this over the 12 actuated joints.

Recommended aggregate form:

```cpp
jointVelocityRisk_ = 0.0;
const double vel_scale = 13.3;
const double vel_alpha = 0.118;

for (int j = 0; j < nJoints_; ++j) {
  double qd = gv_.tail(nJoints_)(j);
  jointVelocityRisk_ +=
      vel_alpha *
      (std::exp((qd * qd) / (vel_scale * vel_scale)) - 1.0);
}

jointVelocityRisk_ /= static_cast<double>(nJoints_);
```

## Intended behavior

This choice gives the following rough per-joint penalty scale:

- `|qd| = 0`    -> `0.00`
- `|qd| = 10`   -> about `0.09`
- `|qd| = 13.3` -> about `0.20`
- `|qd| = 16`   -> about `0.38`
- `|qd| = 18`   -> about `0.61`
- `|qd| = 20`   -> about `1.00`
- `|qd| = 22`   -> about `1.59`

So this penalty:
- stays mild at low/moderate joint speed,
- becomes clearly nontrivial before 20 rad/s,
- makes velocity around 20 rad/s already risky,
- becomes rapidly stronger above 20 rad/s.

The final recorded penalty should be the **mean over joints**, not the
sum.

## Required implementation style

Keep the reward update section simple.

Do **not** put the full exponential expression directly inside the
`rewards_->record(...)` call.

Instead:

1. compute a separate scalar `jointVelocityRisk_` in a dedicated
   calculation block,
2. sum the per-joint velocity penalties there,
3. divide by `nJoints_`,
4. later record it simply as:

```cpp
rewards_->record("joint_velocity_risk", jointVelocityRisk_);
```

## Additional constraints

- Remove or stop using the old raw squared-velocity term for this
  purpose.
- Do not use a hard dead-zone threshold at 20.
- Do not use sign-sensitive logic; the penalty should depend on `qd^2`,
  so positive and negative velocities are treated equally.
- Do not change other base reward terms in this edit.
- Keep the implementation local and readable.

## Output requirement

Provide:
1. the exact code change,
2. where `jointVelocityRisk_` should be declared and computed,
3. a short explanation of why this exponential velocity-risk penalty is
   preferable to a pure squared-velocity term or a threshold-only
   penalty for the jump task.