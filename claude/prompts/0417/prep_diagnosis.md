2026-04-13-14-54-10
: basic penalties version1, small coefficients.

basic_joint_torque: -0.0 >> -1.0
basic_smoothness: -0.0 >> -0.5
basic_smoothness2: -0.0 >> -0.5
basic_haa_joint_pos: -0.0 >> -1.0
basic_hfe_joint_pos: -0.0 >> -0.3
basic_kfe_joint_pos: -0.0 >> -0.3
ph1_push_vert_vel_low: 60.0 >> 5.0

2026-04-15-05-04-05
: basic penalties version1, larger coefficients. Increased vertical velocity coefficent from 60 to 100 but didn't jump.

basic_joint_torque: -0.0 >> -3.0
basic_smoothness: -0.0 >> -1.0
basic_smoothness2: -0.0 >> -1.0
basic_haa_joint_pos: -0.0 >> -5.0
basic_hfe_joint_pos: -0.0 >> -1.0
basic_kfe_joint_pos: -0.0 >> -1.0
ph1_push_vert_vel_low: 100.0 >> 5.0

2026-04-15-05-14-39
: basic penalties version1, same large coefficients. Increased vertical velocity coefficient to 150 and does jump.
ph1_push_vert_vel_low: 150.0 >> 5.0

2026-04-16-23-49-51
: basic penalties version2, first try. Vertical velocity coefficient still 150. Introduced ph1_push_orientation, but doesn't seem to be the cause of bug. Got rid of push_pitch_penalty, but also doesn't seem to be cause. Robot fails to stand until iter.400, rather than staying in the prep local optimum.

ph1_push_orientation: 0.5 >> 2.0
ph1_push_pitch_penalty: 0.0 >> 0.0
basic_joint_torque: 0.0 >> -2.0
basic_joint_speed: 0.0 >> -2.0
basic_smoothness: 0.0 >> -1.0
basic_smoothness2: 0.0 >> -1.0
basic_haa_joint_pos: 0.0 >> -3.0
basic_hfe_joint_pos: 0.0 >> -3.0
basic_kfe_joint_pos: 0.0 >> -3.0
ph1_push_vert_vel_low: 150.0 >> 5.0

2026-04-17-00-24-11
: basic penalties version2, same coefficients. Tried introducing nominal pose reward in prep. Finds local optimum in prep but fails to find jump pattern. Twitches in push.

ph0_prep_nominal_pose: 3.0 >> 0.3

2026-04-17-00-32-53
: basic penalties version2, same coefficients. Tried reducing nominal pose reward and also orientation and foot contact rewards. I thought the rewards in prep phase shouldn't be too big, since the local optimum well in prep phase becomes even larger. But the robot failed to learn to stand still even until iter.500.

ph0_prep_orientation: 0.0 >> 2.0
ph0_prep_foot_contact: 0.0 >> 0.5
ph0_prep_nominal_pose: 1.5 >> 0.3
ph1_push_vert_vel_low: 200.0 >> 5.0

2026-04-17-22-55-09
: basic penalties version2, same coefficients. Tried increasing rewards in prep phase. Found local optimum in prep and twitched in push phase.

ph0_prep_orientation: 1.0 >> 2.0
ph0_prep_foot_contact: 0.3 >> 0.5
ph0_prep_nominal_pose: 2.5 >> 0.3

2025-04-17-23-15-53
: basic penalties version2, same coefficients. Changed the nominal pose reward to a penalty. Shows twitching behavior of haa joints of front leg, while back legs stay still for haa, hfe, and kfe. Introduced ph3 nominal pose penalty, but it was zero, so no affect.

ph0_prep_nominal_pose: -2.0 >> 0.0
ph3_land_nominal_pose: 0.0 >> 0.0

2026-04-17-23-40-33
: basic penalties version2, same coefficients. Same nominal penalty with different coefficients.
ph0_prep_nominal_pose: -4.0 >> -0.5

iter.100, 200: haa twitch
iter.300: stops twitching, stands still, but slowly leans to one side and falls.
iter.400: twitches before it leans to one side. Seems to be trying random motions to not fall.
iter.500: Stands still, twitches starting from push phase. The twitch motion appears from 0.5s, which is exaclty starting from push.


2026-04-18-01-29-04
: : basic penalties version2, same coefficients. Same nominal penalty with different coefficients.
ph0_prep_nominal_pose: -20.0 >> -5.0

iter. 100, 200, 300: haa twitch, this time back legs.




I believe keeping basic penalties version 1 isn't appropriate. It restricts the posture of the robot to the nominal pose through the whole episode, for all jump phases. I want the robot to naturally find a better posture for each phase.

I want to know what motivated the robot to learn to stand still in basic penalties version1. There was no nominal pose reward, but it still learned to stand still. Penalties started at 0. I can only think that the robot naturally learned to not be terminated and stay in the nominal pose because of the small penalties that slowly grew to nonzero terms in early learning stages.
After changing to basic penalties version 2, the robot failed to stand still. So I'm pretty confident that even though basic penalties started at zero, they did motivate the robot to stand still. The robot couldn't learn to stand still for version because of the dead zones of hfe and kfe joints.

I think I deviated to nominal penalty to quickly, before trying to find a sweet spot of coefficients for the nominal reward. Maybe I could have found appropriate coefficients.
But it's still true that I don't want the early iterations to have a too-large reward for prep. This will make the local optimum well deeper, which means I have to start with a quite violent vert_vel_low coefficient, like maybe 500. This just doesn't seem right, but still may be a solution.
It seems like the nominal pose reward was either too small for the robot to quickly learn how to stand, or too big for the robot to break the prep local optimum.

I also want to know if giving a nominal penalty just doesn't work, or if its a matter of tuning. You said that it takes too much time for the robot to learn a standing pose by nominal penalty, because it has to first deviate from nominal pose, receive penalties, and then return back to nominal pose. But this is same for the basic penalties version1. It had zero penalties for nominal joint positions, and started with zero coefficient.
There are two possible causes.
First, nominal penalties are smaller for same deviations. Basic penalties are shaped to give large penalties exponentially for large deviations. Maybe nominal penalties just aren't that big for the same large deviations, so the robot had more freedom to explore? For instance, if the robot has every other joints perfectly still and just twitches haa joints, it actually doesn't receive that much penalties. But for the same deviation, haa joint pos penalty would be pretty big. Just a theory.
Second, maybe nominal penalties just don't work. I tried a very large and very small nominal penalty, but both don't work.

Another thing we might have to consider is that joint torque and speed penalties have also changed. So maybe joint torque and speed contributed to making the robot stand still in earlier stages more than we anticipated? Personally, this doesn't seem very plausible.
