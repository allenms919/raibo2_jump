Let me first update you on the progress from April 8 to April 9.

We succeeded in finding a jumping pattern. The key was using a reverse curriculum on the vertical velocity reward, starting from a very large coefficient. That made jumping possible.

During this process, we found two problems:

1. yaw rate is nonzero
2. jump height is excessive

Problem 1 is almost solved now. By restoring the `cmd_angular` reward, the yaw rate became close to zero. There is still a small amount of yaw during the flight phase, but I think that is mainly a side effect of problem 2. So if the excessive jump height is fixed, the remaining yaw during flight will likely also decrease.

To address problem 2, I first tried clipping the vertical velocity reward. In other words, for vertical velocities above 3 m/s, the reward is no longer increased further, and all velocities above 3 m/s receive the same reward as 3 m/s. However, even with this change, the jump height is still too large.

Right now, I see two main directions for solving problem 2, and I may eventually combine them.

The first idea is to split the vertical velocity reward into two separate terms. The behavior is basically the same as before, but I want different coefficients below and above the clipping threshold.

* `ph1_push_vert_vel_low`: active only for vertical velocities up to 3 m/s
* `ph1_push_vert_vel_high`: active only for vertical velocities above 3 m/s, but without giving larger reward for larger velocity. Any velocity above 3 m/s should simply be treated as 3 m/s and receive the same capped reward.

The main purpose of this split is to assign different coefficients to the below-threshold and above-threshold parts.

The second idea is to strengthen the existing basic penalties. This would be more of a fine-tuning step. The goal there is to find a penalty strength that still allows the policy to discover the jump pattern while keeping the jump height at a more reasonable level.

For now, I want to try the first solution first, while keeping the basic penalties relatively weak. I want to check whether the jump motion is still discoverable under that setup, and how much the jump height changes. After that, I plan to start tuning the penalties more aggressively.
