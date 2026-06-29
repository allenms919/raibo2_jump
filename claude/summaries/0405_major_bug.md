# Major Bug: Reward Kernel Suppression Lost After Torque/Velocity Formula Change

## Symptom

After switching to the new 4-phase jump FSM (04-06 run), the policy exhibited abrupt twitching motion at the prep→push phase transition even at early iterations, immediately terminating with a fall. This was not observed in any 03-27 runs.

Debug logs for `full_500.pt` showed catastrophic penalties during push phase (only 8 steps before fall):
- `basic_smoothness`: −60.9 per step
- `basic_smoothness2`: −32.3 per step
- `basic_joint_accel`: −3.17 per step

Despite these large penalties, the policy continued to exhibit twitching and could not recover.

## Root Cause

The exponential torque/velocity risk formulation, introduced to be more jump-friendly, is **~4000–5000× weaker** than the old squared-norm formulation at explosive motion magnitudes. This removed an implicit anti-twitch regularizer that had been working through the multiplicative reward kernel.

### Reward kernel structure

```
total_reward = positiveSum × exp(0.1 × negativeSum)
```

The kernel has two effects on learning:
1. **Gradient of negative terms** = `positiveSum × 0.1 × exp(0.1 × negSum) × d(negSum)/dθ`  
   → This is proportional to positiveSum. Near zero when positiveSum is small.
2. **Gradient of positive terms** = `exp(0.1 × negSum) × d(positiveSum)/dθ`  
   → This scales the effective learning rate of positive rewards by the exp factor.

The second effect is the key mechanism. The large penalties in 03-27 didn't need their own gradient. They worked by **making smooth behavior a prerequisite for effective positive reward learning**.

### Penalty magnitude comparison (at explosive motion)

| Term | 03-27 formula | 03-27 magnitude | 04-06 formula | 04-06 magnitude | Ratio |
|---|---|---|---|---|---|
| joint_torque (60 Nm/joint) | squaredNorm × −8e-4 | **−34.6** | exp risk mean × −8e-3 | **−0.008** | 4320× |
| joint_speed (20 rad/s/joint) | squaredNorm × −1.6e-3 | **−7.68** | exp risk mean × −1.6e-3 | **−0.0016** | 4800× |
| joint_accel | squaredNorm × −5e-3 | identical | squaredNorm × −5e-3 | identical | 1× |
| haa / hfe / kfe | **not active in 03-27 jump mode** | 0 | new exponential penalties | nonzero | new |

### Effect on kernel during twitching

In 03-27, explosive/twitching motion produced negSum ≈ −34.6 from torque alone:
```
exp(0.1 × −34.6) ≈ 0.031
```
The push reward gradient was suppressed to ~3% during twitching. Smooth behavior gave 34× more effective learning signal. **Smoothness was implicitly required before the policy could learn to push.**

In 04-06, with only `basic_joint_torque = −8e-3` (the only always-on penalty; all others start at 0 via curriculum):
```
exp(0.1 × −0.008) ≈ 0.999
```
The kernel is essentially 1.0 regardless of how explosive the motion is. The policy receives full push reward gradient whether it twitches or not, and consolidates twitching as a viable strategy.

### Why curriculum-zero penalties don't help

All basic penalties except `basic_joint_torque` start at 0.0 via `0.0 >> X` curriculum. During early iterations when twitching behavior is first learned, these penalties are inactive. Once they ramp up, the twitching behavior is already consolidated as a local optimum and is hard to unlearn.

### Additional factor: haa/hfe/kfe are new in jump mode

In 03-27, `nominal_joint_pos`, `haa_joint_pos`, and `foot_slip` were all commented out (zeroed) in jump mode. The 04-06 version introduces `basic_haa_joint_pos`, `basic_hfe_joint_pos`, and `basic_kfe_joint_pos` as new active penalties during jump. These create conflicting gradients with `ph1_push_vertical_vel` since push-off requires leg extension, which deviates from nominal joint angles. This adds gradient conflict on top of the kernel suppression problem.

## Two Design Principles Identified

1. **At least one penalty must be nonzero and large enough from iteration 0** to suppress the kernel's exp factor during physically wrong behavior. A penalty that starts at 0 via curriculum cannot prevent bad behavior from being learned in early iterations.

2. **Every phase must have at least one nonzero positive reward from iteration 0.** Negative penalties only produce gradient when `positiveSum > 0`. Without a nonzero positive, the policy has no incentive to enter the phase, and even when it does, penalties cannot shape behavior. Currently `cmd_linear` (1.5) and `cmd_angular` (1.5) serve this role across all phases.

The two requirements are coupled: a nonzero positive makes negative penalties meaningful, and a strong enough penalty makes the positive reward conditional on good behavior.

## What Needs to Be Fixed

The exponential torque/velocity risk formulation is not wrong in principle, but it cannot serve as the primary kernel suppressor. Either:
- The coefficients need to be large enough so that the exp factor is meaningfully different between smooth and explosive motion, OR
- A separate always-on, never-curriculum penalty with sufficient magnitude needs to be added to fill the role the old squared formulas played.

Note: `cmd_linear` and `cmd_angular` partially help by ensuring positiveSum > 0 across all phases, but the penalty side remains the gap.
