# joint_torque modification prompt

You are modifying only the joint torque penalty term for the jump task.
Do not change any other reward, penalty, phase logic, terminal logic,
observation, command, or curriculum code in this edit.

## Goal

Replace the old torque penalty logic with a smooth exponential
torque-risk penalty that is better suited for jumping.

The old formulations are not appropriate:

- A pure squared-torque term behaves like an energy-efficiency objective
  from locomotion and can overly suppress explosive jump motion.
- A hard threshold that penalizes torque only above 60 creates a dead
  zone and encourages boundary exploitation, such as briefly exceeding
  the threshold and terminating.

The new design should:

- keep the penalty exactly zero at zero torque,
- account for both positive and negative torque symmetrically,
- provide continuous risk shaping before 60,
- make torques near 60 already quite expensive,
- grow rapidly above 60,
- still avoid over-restricting normal jump actuation at moderate torque.

## Recommended penalty form

Use a per-joint exponential risk penalty:

```cpp
p_j(tau_j) = 0.118 * (std::exp((tau_j * tau_j) / (40.0 * 40.0)) - 1.0)
```

Then average this over the 12 actuated joints.

Recommended aggregate form:

```cpp
jointTorqueRisk_ = 0.0;
const double torque_scale = 40.0;
const double torque_alpha = 0.118;

for (int j = 0; j < nJoints_; ++j) {
  double tau = robot_->getGeneralizedForce().e().tail(nJoints_)(j);
  jointTorqueRisk_ +=
      torque_alpha *
      (std::exp((tau * tau) / (torque_scale * torque_scale)) - 1.0);
}

jointTorqueRisk_ /= static_cast<double>(nJoints_);
```

## Intended behavior

This choice gives the following rough per-joint penalty scale:

- `|tau| = 0`   -> `0.00`
- `|tau| = 30`  -> about `0.09`
- `|tau| = 40`  -> about `0.20`
- `|tau| = 50`  -> about `0.45`
- `|tau| = 55`  -> about `0.67`
- `|tau| = 60`  -> about `1.00`
- `|tau| = 70`  -> about `1.99`

So this penalty:
- stays mild at low/moderate torque,
- becomes clearly nontrivial before 60,
- makes torque around 60 already risky,
- becomes rapidly stronger above 60.

The final recorded penalty should be the **mean over joints**, not the
sum.

## Required implementation style

Keep the reward update section simple.

Do **not** put the full exponential expression directly inside the
`rewards_->record(...)` call.

Instead:

1. compute a separate scalar `jointTorqueRisk_` in a dedicated
   calculation block,
2. sum the per-joint torque penalties there,
3. divide by `nJoints_`,
4. later record it simply as:

```cpp
rewards_->record("joint_torque_risk", jointTorqueRisk_);
```

## Additional constraints

- Remove or stop using the old raw squared-torque term for this purpose.
- Do not use a hard dead-zone threshold at 60.
- Do not use sign-sensitive logic; the penalty should depend on
  `tau^2`, so positive and negative torque are treated equally.
- Do not change other base reward terms in this edit.
- Keep the implementation local and readable.

## Output requirement

Provide:
1. the exact code change,
2. where `jointTorqueRisk_` should be declared and computed,
3. a short explanation of why this exponential torque-risk penalty is
   preferable to both the old squared-torque efficiency term and the
   threshold-only 60-limit penalty for the jump task.