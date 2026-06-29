* correction: [0, 0.1, 0.993] (change to 0.1)

* commands
- cmd_linear: comment out
- cmd_angular: comment out

* basic rewards
- joint_torque: 0.1 >> 1.0
- joint_speed: comment out
- foot_slip: comment out
- joint_accel: comment out
- smoothness: 0.5 >> 1.0
- smoothness2: 0.5 >> 1.0
- haa_joint_pos: 1.0 >> 3.0
- hfe_joint_pos: 0.1 >> 0.5
- kfe_joint_pos: 0.1 >> 0.3

* ph0 (prep)
- orientation: 1.0 >> 2.0
- foot contat: 0.3 >> 0.5
- time penalty: comment out

* ph1 (push)
- vertical velocity: 2.0 (no curriculum, but just write 2.0 >> 2.0)
- eval_vertical_velocity: comment out
- time penalty: comment out

* ph2 (flight)
- flight increment: 10.0 (no curriculum, but just write 10.0 >> 10.0)
- orientation: 0.5 >> 2.0
- drift: comment out
- eval_peak: comment out
- airborne: comment out

* ph3 (land)
- orientation: 1.0 >> 2.0
- foot contact: 0.3 >> 0.5\

done rewards and active rewards: same as current version.