Revive foot_slip penalties. You can keep the structure identical to the locomotion version.
Currently, smoothness penalties are given 0 coefficient. Change them as the following:
    smoothness: 0.0 >> -3.6
    smoothness2: 0.0 >> -1.8
joint_accel penalties are also given 0 coefficient. Change them as following:
    joint_accel: 0.0 >> -5.0e-3

cmd_linear, cmd_angular, air_time, foot_clearance, base_motion will be kept commented-out.

Also, I want the following rewards to have the prefix 'basic.' Those that already include the prefix basic do not have to be added another one.
- foot_slip
- haa_joint_pos
- hfe_joint_pos
- kfe_joint_pos
- joint_torque
- joint_speed
- joint_accel
- smoothness
- smoothness2

