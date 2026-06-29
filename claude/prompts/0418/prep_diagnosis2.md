basic penalties version1 (~ 04-15-05-14-39)
: old version

basic penalties version2 (04-16-23-49-51 ~ 04-18-04-38-01)
: modified to give dead zone for hfe and kfe, and make joint torque and speed steeper

basic penalties version3 (04-18-05-04-53 ~ 04-18-05-53-14)
: 0.333 at 50Nm and 16rad/s
torque scale 32.7, torque alpha 0.0357
speed scale 12.2, speed alpha 0.0730

basic penalties version4 (04-18-06-27-25 ~ )
: clipped torque and speed to be 10.0 for over 77.6Nm and 27.1rad/s


* 04-18-02-18-01
ph0_prep_nominal_pose is changed from penalty to reward. Fails to stand still in prep.

* 04-18-03-22-08
ph0_prep_nominal_pose: 20.0 >> 5.0

Tested 20.0 >> 5.0 for nominal pose and robot stands still in prep with fast convergence (stands still from iter.100).
This means that a nominal pose big enough will make the robot stand.
So the nominal pose reward works, it was just a matter of magnitude.
But nominal pose reward is too big, so the robot finds local optimum in prep and twitches at push, failing to jump.

* 04-18-03-36-52
ph0_prep_nominal_pose: 10.0 >> 0.3

Same behavior. Fast convergence but push twitch.

* 04-18-04-27-44
ph0_prep_nominal_pose: 8.0 >> 0.3
ph1_push_vert_vel_low: 200.0 >> 5.0
Fast convergence in prep. Does jump, but jump is excessive.

* 04-18-04-38-01
ph1_push_vert_vel_low: 150.0 >> 5.0
Jumps, but back-flips.
Fails to land and find local optimum in prep starting from iter.500.

* 04-18-05-04-53
basic penalties version3, first try
ph0_prep_nominal_pose: 7.0 >> 0.3
ph1_push_vert_vel_low: 120.0 >> 5.0

prep local optimum, push twitch.

* 04-18-05-16-45
ph1_push_vert_vel_low: 140.0 >> 5.0

prep local optimum, push twitch.

* 04-18-05-25-51
ph1_push_vert_vel_low: 150.0 >> 5.0
ph1_push_pitch_penalty: -1.0 >> -3.0

prep local optimum, push twitch.

* 04-18-05-40-10
ph1_push_vert_vel_low: 150.0 >> 5.0
ph1_push_pitch_penalty: 0.0 >> 0.0

prep local optimum, push twitch.
This is same setting as 04-18-04-38-01, except for torque and speed penalties.
This means that torque and speed penalties are excessive at high torque and speed.
They discourage push exploration.


* 04-18-05-53-14
ph1_push_vert_vel_low: 170.0 >> 5.0
ph1_push_pitch_penalty: -1.0 >> -3.0

prep local optimum, push twitch.
Seems like a problem of torque and speed penalties.

* 04-18-06-27-25
basic penalties version4, first try.
ph0_prep_orientation: 0.5 >> 2.0
ph0_prep_foot_contact: 0.3 >> 0.5
ph0_prep_nominal_pose: 7.0 >> 0.3
ph1_push_vert_vel_low: 150.0 >> 5.0
ph1_push_pitch_penalty: 0.0 >> 0.0

iter.200: starts to jump, but tilts sideways.
iter.300: vert vel reward is still too big, regardless of tilt. Starts to side-flip.
iter.400: prep starts becoming unstable. It can't stand still, but still maintains foot contact and side-flips.
iter.500: Stops jumping, vibrates feet and stays in prep phase, moving backwards.

This means that nominal pose reward 0.3 is too small.
Also, vert vel low reward is excessive. It makes the robot jump too high and too quick. The robot can't learn to jump in correct orientation, or land.

* 04-18-06-47-52
ph0_prep_nominal_pose: 7.0 >> 2.0
ph1_push_pitch_penalty: -3.0 >> -5.0

prep local optimum, push twitch.
There are pretty high rewards for random jumping motions until iter.100, but still the robot fails to jump.

* 04-18-07-00-33
ph1_push_pitch_penalty: 0.0 >> 0.0
ph0_prep_nominal_pose: 7.0 >> 2.0
ph1_push_vert_vel_low: 150.0 >> 5.0

prep local optimum, push twitch.
Nominal pose seems excessive. prep well is too deep.

* 04-18-07-11-56
ph1_push_pitch_penalty: 0.0 >> 0.0
ph0_prep_nominal_pose: 7.0 >> 1.0
ph0_prep_orientation: 0.5 >> 2.0
ph0_prep_foot_contact: 0.3 >> 0.5
ph1_push_vert_vel_low: 150.0 >> 5.0

prep local optimum, push twitch.
prep well is too deep.

* 04-18-15-45-06
ph1_push_pitch_penalty: 0.0 >> 0.0
ph0_prep_orientation: 0.0 >> 0.0
ph0_prep_foot_contact: 0.0 >> 0.0
ph0_prep_nominal_pose: 8.0 >> 2.0
ph1_push_vert_vel_low: 150.0 >> 5.0

prep local optimum, push twitch.
prep well is too deep.

* 04-18-15-52-24
ph1_push_pitch_penalty: 0.0 >> 0.0
ph0_prep_orientation: 0.0 >> 0.0
ph0_prep_foot_contact: 0.0 >> 0.0
ph0_prep_nominal_pose: 8.0 >> 2.0
ph1_push_vert_vel_low: 200.0 >> 5.0

prep local optimum, push twitch.
prep well is too deep.

* 04-18-16-02-15
ph1_push_pitch_penalty: 0.0 >> 0.0
ph0_prep_orientation: 0.0 >> 0.0
ph0_prep_foot_contact: 0.0 >> 0.0
ph0_prep_nominal_pose: 6.0 >> 1.0
ph1_push_vert_vel_low: 200.0 >> 5.0

iter.100, 200, 300, 400: Jump motion starting from iter.100.
It does jump, but body frame isn't aligned with the world frame.
It jumps with its front legs first, then pushes more with its back legs to elongate push phase. It jumps upwards, turns backwards in mid-air, and crashes.
Crouch behavior appears very quickly, in the prep phase.
It lifts its feet quickly to lower its body, at about 0.1s.
It drops and starts pushing from almost exactly 0.5s.
iter.500: It stops jumping. Tries to find a prep local optimum.
iter.600~ : prep local optimum. No push twitch. Vibrates its feet and finds a way to stay in the prep phase.

* 04-18-17-26-11
ph0_prep_orientation: 0.0 >> 0.0
ph0_prep_foot_contact: 0.0 >> 0.0
ph0_prep_nominal_pose: 5.0 >> 1.0
ph1_push_vert_vel_low: 150.0 >> 5.0
ph1_push_pitch_penalty: 0.0 >> 0.0

prep local optimum, push twitch.


Diagnosis:
I want you to compare settings of
04-18-06-27-25 (basic penalties version4 first try, jumped, but side-flips)
04-18-07-11-56 (push twitch)
04-18-15-45-06 (push twitch)
04-18-15-52-24 (push twitch)
04-18-16-02-15 (jumped, but back-flips)
04-18-17-26-11 (push twitch)

The quality of the jump doesn't matter. That's a next-step problem.
I can only regulate quality of jump once the robot starts jumping.

1.
I want to find a sweet spot for nominal pose reward and vert vel low reward.
I want to keep nominal pose reward as small as possible, but if it's too small, the robot can't quickly converge to standing upright.
It has to learn to stand still quikcly enough, so it can enter push phase before iter.100.
It also has to end with a coefficient not too small.
For instance, ending with 0.3 is too small. The robot can't maintain standing abilities until iter.500. It starts to fall down.
This is why I kept the end coefficient to 1.0. But it may work for smaller values, I haven't tried for somewhere between 0.3 and 1.0.
The robot quickly converges to standing still even for 5.0 >> 1.0.
So nominal pose coefficients may work for values even smaller than 5.0 >> 1.0
I think I have to find a low-boundary for nominal pose, where the robot starts to fail to quickly converge to standing upright.
After this, I can start tuning vert vel low to a lower value.
If I have vert vel low too big, it tries to jump regardless of the jump quality. It fails to find the land optimum.
Naturally it learns that jumping is too risky and goes back to prep local optimum.
But if ver vel low is too small, it can't escape from the prep local optimum.

2.
I want to know if I need to change the correction curriculum itself.
Maybe the robot doesn't have enough time to explore random motions when it enters push phase.
So maybe coefficients should converge more slowly?
But that would mean that the robot spends more time in the prep local optimum in early stages of training.
Then maybe it just becomes even more difficult to break the well?
Then maybe should I give different correction curriculums for each reward? So that each reward converges at a different speed?
For instance, maybe nominal pose should quickly converge. It should only be active in early stages, just enough to make the robot learn how to stand, and then converge to its end coefficient.
And maybe vert vel low should converge more slowly? So it can spend enough time to explore random motions with extremely high vert vel low coefficients?
This way, I might not have to go for something aggressive like 200.0 >> 5.0.

The point is, I can't be sure if rather a jump motion is a result of nice tuning or just a matter of luck.
I can't believe that a certain setting is good, if whether the jump motion appears or not is just random.
Should I try multiple training with same settings to actually see if its a matter of luck?