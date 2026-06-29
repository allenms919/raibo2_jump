# haa_joint_pos modification prompt

You are modifying only the `haa_joint_pos` term for the jump task.
Do not change any other reward, penalty, phase logic, terminal logic,
observation, command, or curriculum code in this edit.

## Goal

Replace the current locomotion-oriented `haa_joint_pos` logic with a
jump-oriented penalty that reflects these design requirements:

- In jump, inward motion of the feet is dangerous because it narrows the
  support polygon and increases the chance of falling.
- Slight outward motion is acceptable.
- Outward spread up to about 20 degrees is allowed with no penalty.
- Penalty should be zero inside the allowed range.
- Penalty should appear only when the leg moves inward past the inward
  boundary, or outward past the allowed outward boundary.
- Inward violation should be penalized more strongly than excessive
  outward violation.

## Current HAA sign convention

Use this exact sign convention:

- Left legs (LF, LH): positive HAA = adduction = leg moves inward toward
  the body midline.
- Right legs (RF, RH): positive HAA = abduction = leg moves outward away
  from the body midline.

So the same raw sign does **not** mean the same physical direction across
left and right legs. You must account for this when defining inward vs
outward motion.

## Required behavior

Convert each raw HAA angle into an **outward-positive normalized angle**
before computing the penalty.

A correct normalization is:

- Left legs: `q_out = -q_raw`
- Right legs: `q_out =  q_raw`

With this definition:

- `q_out < 0`  means the leg moved inward
- `0 <= q_out <= 20 deg` means allowed region
- `q_out > 20 deg` means too much outward splay

## New penalty shape

Use a dead-zone hinge-squared penalty on each normalized HAA angle:

- no penalty when `0 <= q_out <= haa_upper`
- inward penalty when `q_out < 0`
- outward-overlimit penalty when `q_out > haa_upper`

Let:

- `haa_lower = 0.0`
- `haa_upper = 20 deg = 20.0 * M_PI / 180.0`
- `w_in = 2.0`
- `w_out = 1.0`

For each leg:

- `inward_err  = max(0, haa_lower - q_out)`
- `outward_err = max(0, q_out - haa_upper)`

Penalty contribution:

`w_in * inward_err^2 + w_out * outward_err^2`

Then sum over the four HAA joints and store the result in
`haaJointNominalScore_`.

## Important implementation constraints

- Remove the current command-dependent scaling:
  `abs(command_[0]) / (command_.norm() + 1e-8)`
- Do not use a zero-centered `q^2` penalty anymore.
- Do not compare against a standing nominal HAA target.
- Keep the implementation simple and local.
- Modify only the code needed to redefine `haaJointNominalScore_`.
- Preserve the existing reward recording interface:
  `rewards_->record("haa_joint_pos", haaJointNominalScore_);`

## Expected implementation sketch

Use logic equivalent to this:

```cpp
haaJointNominalScore_ = 0.0;
const double haa_lower = 0.0;
const double haa_upper = 20.0 * M_PI / 180.0;
const double w_in = 2.0;
const double w_out = 1.0;

for (int i = 0; i < 4; ++i) {
  double q_raw = gc_.tail(nJoints_)(3 * i);

  // LF, RF, LH, RH ordering assumed:
  // i=0 LF, i=1 RF, i=2 LH, i=3 RH
  bool is_left_leg = (i == 0 || i == 2);

  double q_out = is_left_leg ? -q_raw : q_raw;

  double inward_err = std::max(0.0, haa_lower - q_out);
  double outward_err = std::max(0.0, q_out - haa_upper);

  haaJointNominalScore_ +=
      w_in * inward_err * inward_err +
      w_out * outward_err * outward_err;
}
```

## Output requirement

Provide:
1. the exact code change,
2. a short explanation of how the sign handling works for left vs right
   legs,
3. a short explanation of why the dead-zone `[0, 20 deg]` matches the
   jump task design.