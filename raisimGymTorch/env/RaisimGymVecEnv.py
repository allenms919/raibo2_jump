# //----------------------------//
# // This file is part of RaiSim//
# // Copyright 2020, RaiSim Tech//
# //----------------------------//

import numpy as np
import platform
import os
import pandas as pd


class RaisimGymVecEnv:

    def __init__(self, impl, normalize_ob=True, seed=0, clip_obs=10.):
        if platform.system() == "Darwin":
            os.environ['KMP_DUPLICATE_LIB_OK']='True'
        self.normalize_ob = normalize_ob
        self.clip_obs = clip_obs
        self.wrapper = impl
        self.num_obs = self.wrapper.getObDim()
        self.num_acts = self.wrapper.getActionDim()
        self._observation = np.zeros([self.num_envs, self.num_obs], dtype=np.float32)
        self.actions = np.zeros([self.num_envs, self.num_acts], dtype=np.float32)
        self.log_prob = np.zeros(self.num_envs, dtype=np.float32)
        self._reward = np.zeros(self.num_envs, dtype=np.float32)
        self._done = np.zeros(self.num_envs, dtype=bool)
        self.rewards = [[] for _ in range(self.num_envs)]
        self.wrapper.setSeed(seed)
        self.count = 0.0
        self.mean = np.zeros(self.num_obs, dtype=np.float32)
        self.var = np.zeros(self.num_obs, dtype=np.float32)

        # optional: Asymmetric observation
        self.num_v_obs = self.num_obs + self.wrapper.getAsymObsDim()
        self._value_obs = np.zeros([self.num_envs, self.num_v_obs], dtype=np.float32)
        self.v_mean = np.zeros(self.num_v_obs, dtype=np.float32)
        self.v_var = np.zeros(self.num_v_obs, dtype=np.float32)

    def seed(self, seed=None):
        self.wrapper.setSeed(seed)

    def turn_on_visualization(self):
        self.wrapper.turnOnVisualization()

    def turn_off_visualization(self):
        self.wrapper.turnOffVisualization()

    def start_video_recording(self, file_name):
        self.wrapper.startRecordingVideo(file_name)

    def stop_video_recording(self):
        self.wrapper.stopRecordingVideo()

    def step(self, action):
        self.wrapper.step(action, self._reward, self._done)
        return self._reward.copy(), self._done.copy()

    def load_scaling(self, dir_name, iteration, count=1e5, tester=False):
        obs_mean_file_name = dir_name + "/obs_mean" + str(iteration) + ".csv"
        obs_var_file_name = dir_name + "/obs_var" + str(iteration) + ".csv"
        self.count = count
        self.mean = np.loadtxt(obs_mean_file_name, dtype=np.float32)
        self.var = np.loadtxt(obs_var_file_name, dtype=np.float32)
        self.wrapper.setObStatistics(self.mean, self.var, self.count)
        if tester:
            return
        vob_mean_file_name = dir_name + "/vob_mean" + str(iteration) + ".csv"
        vob_var_file_name = dir_name + "/vob_var" + str(iteration) + ".csv"
        self.v_mean = np.loadtxt(vob_mean_file_name, dtype=np.float32)
        self.v_var = np.loadtxt(vob_var_file_name, dtype=np.float32)
        self.wrapper.setValueObStatistics(self.v_mean, self.v_var, self.count)

    def save_scaling(self, dir_name, iteration):
        obs_mean_file_name = dir_name + "/obs_mean" + iteration + ".csv"
        obs_var_file_name = dir_name + "/obs_var" + iteration + ".csv"
        vob_mean_file_name = dir_name + "/vob_mean" + iteration + ".csv"
        vob_var_file_name = dir_name + "/vob_var" + iteration + ".csv"
        self.wrapper.getObStatistics(self.mean, self.var, self.count)
        self.wrapper.getValueObStatistics(self.v_mean, self.v_var, self.count)
        np.savetxt(obs_mean_file_name, self.mean)
        np.savetxt(obs_var_file_name, self.var)
        np.savetxt(vob_mean_file_name, self.v_mean)
        np.savetxt(vob_var_file_name, self.v_var)

    def observe(self, update_statistics=True):
        self.wrapper.observe(self._observation, self._value_obs, update_statistics)
        return self._observation, self._value_obs

    def reset(self):
        self._reward = np.zeros(self.num_envs, dtype=np.float32)
        self.wrapper.reset()

    def close(self):
        self.wrapper.close()

    def curriculum_callback(self):
        self.wrapper.curriculumUpdate()

    def overwrite_curriculum_factor(self, name, factor):
        self.wrapper.setCurriculumFactor(name, factor)

    @property
    def num_envs(self):
        return self.wrapper.getNumOfEnvs()

    def get_reward_info(self):
        return pd.DataFrame(self.wrapper.rewardInfo())

    def get_phase_info(self):
        """Per-env jump phase (shape (num_envs,), int), captured at the same instant as
        get_reward_info()'s last-step snapshot — unlike get_jump_phase() (env[0] only), this
        covers every env, so it can be used to mask/group per-env reward samples by phase."""
        return np.asarray(self.wrapper.phaseInfo(), dtype=np.int64)

    def curriculum_stats(self):  # [DEBUG] Returns CommandCurriculum pass rates/sizes/limits as a dict.
        return self.wrapper.getCurriculumStats()  # [/DEBUG]

    def clear_curriculum_buffers(self):
        self.wrapper.clearCurriculumBuffers()

    def advance_curriculum_limits(self):
        self.wrapper.advanceCurriculumLimits()

    def set_curriculum_limits(self, lim_h, lim_px, lim_nx, lim_py, lim_ny):
        self.wrapper.setCurriculumLimits(lim_h, lim_px, lim_nx, lim_py, lim_ny)

    def get_joint_stats(self):
        """Returns (max_torque_Nm, max_speed_rad_s) over 12 joints from the last step."""
        return self.wrapper.getJointStats()

    def get_per_joint_stats(self):
        """Returns (torques, speeds) each shape (12,) in Nm and rad/s (absolute values)."""
        raw = np.array(self.wrapper.getPerJointStats(), dtype=np.float32)
        return raw[:12], raw[12:]

    def get_per_joint_stats_signed(self):
        """Same as get_per_joint_stats(), but signed — needed to tell the driving quadrant
        (torque/speed same sign, clipped by the hardware curve) apart from the braking/regen
        quadrant (opposite sign, unclipped in this simplified motor model)."""
        raw = np.array(self.wrapper.getPerJointStatsSigned(), dtype=np.float32)
        return raw[:12], raw[12:]

    def _unpack_substep_stats(self, raw):
        half = len(raw) // 2
        n = half // 12
        return raw[:half].reshape(n, 12), raw[half:].reshape(n, 12)

    def get_substep_per_joint_stats_signed(self):
        """Every physics substep's signed (torque, speed) from the control step just completed —
        shape (numSubsteps, 12) each, vs. get_per_joint_stats_signed()'s single (12,) snapshot from
        only the last substep. numSubsteps isn't fixed (simulation_dt_rand, episode ending
        mid-control-step), so it's inferred from the returned array's length."""
        raw = np.array(self.wrapper.getSubstepPerJointStatsSigned(), dtype=np.float32)
        return self._unpack_substep_stats(raw)

    def get_body_state(self):
        """Returns (height, vx, vy, vz): body height above ground (m) and world-frame linear
        velocity (m/s), read directly from the environment's cached state — no observation-pipeline
        side effects (unlike calling observe() again, this doesn't draw from the shared RNG used for
        domain randomization, nor touch any history stack)."""
        raw = np.array(self.wrapper.getBodyState(), dtype=np.float32)
        return raw[0], raw[1], raw[2], raw[3]

    def get_last_body_state(self):
        """Same as get_body_state(), but for the step that just ended (saved before auto-reset)."""
        raw = np.array(self.wrapper.getLastBodyState(), dtype=np.float32)
        return raw[0], raw[1], raw[2], raw[3]

    def get_joint_angles(self):
        """Returns (12,) raw joint angles (rad), [LF,RF,LH,RH]x[HAA,HFE,KFE] order — same ordering as
        get_per_joint_stats()/get_per_joint_stats_signed(). Unlike the actor obs's joint-angle slice,
        this is neither noised (randomizeState()) nor normalized — the true simulated pose."""
        return np.array(self.wrapper.getJointAngles(), dtype=np.float32)

    def get_last_joint_angles(self):
        """Same as get_joint_angles(), but for the step that just ended (saved before auto-reset)."""
        return np.array(self.wrapper.getLastJointAngles(), dtype=np.float32)

    def get_vz_required(self):
        """Returns the exact vzRequired value (m/s) ph1_push_vert_vel_aligned/accel_aligned's gating
        used the last time updateJumpReward() ran during Push — read directly from trainManager's
        cache, not recomputed independently, so it can never drift from what the reward actually
        used. Only meaningful while jumpPhase_==1; stale (previous Push visit's value) otherwise."""
        return float(self.wrapper.getVzRequired())

    def get_motor_emf(self):
        """This episode's fixed battery EMF (V), sampled once at reset_env() — see
        trainManager.hpp's getMotorEmf(). The unloaded/best-case ceiling, not the instantaneous
        (load-sagged) terminal voltage."""
        return float(self.wrapper.getMotorEmf())

    def set_fixed_command(self, h, vx, vy):
        """Override command for the next episode. Sets randomize=false in CommandCurriculum."""
        self.wrapper.setFixedCommand(h, vx, vy)

    def set_forced_start_phase(self, phase):
        """[DEBUG] Force reset_env()'s RSI draw to always start at `phase`
        (0=stand,1=push,2=flight,3=land). Persistent until called again; pass -1 to
        clear the override and resume normal RSI sampling."""
        self.wrapper.setForcedStartPhase(phase)

    def get_jump_done_reason(self):
        """Returns jumpDoneReason_ from env[0]: 0=ongoing, 1=success, 2=fall, 3=timeout."""
        return self.wrapper.getJumpDoneReason()

    def get_jump_phase(self):
        """Returns jumpPhase_ from env[0]: 0=stand, 1=push, 2=flight, 3=land."""
        return self.wrapper.getJumpPhase()

    def get_contact_debug_info(self):
        """Returns all current (non-skip) contacts as a string: 'BODY_NAME[self|ext] ...'"""
        return self.wrapper.getContactDebugInfo()

    def get_last_terminal_body_name(self):
        """Returns the body name that triggered the contact-loop terminal last episode (saved before auto-reset)."""
        return self.wrapper.getLastTerminalBodyName()

    def get_last_jump_phase(self):
        """Returns the phase of the step that just ended (saved before auto-reset overwrites jumpPhase_)."""
        return self.wrapper.getLastJumpPhase()

    def get_last_joint_stats(self):
        """Same as get_joint_stats(), but for the step that just ended (saved before auto-reset)."""
        return self.wrapper.getLastJointStats()

    def get_last_per_joint_stats(self):
        """Same as get_per_joint_stats(), but for the step that just ended (saved before auto-reset)."""
        raw = np.array(self.wrapper.getLastPerJointStats(), dtype=np.float32)
        return raw[:12], raw[12:]

    def get_last_per_joint_stats_signed(self):
        """Same as get_per_joint_stats_signed(), but for the step that just ended (saved before auto-reset)."""
        raw = np.array(self.wrapper.getLastPerJointStatsSigned(), dtype=np.float32)
        return raw[:12], raw[12:]

    def get_last_substep_per_joint_stats_signed(self):
        """Same as get_substep_per_joint_stats_signed(), but for the step that just ended (saved
        before auto-reset)."""
        raw = np.array(self.wrapper.getLastSubstepPerJointStatsSigned(), dtype=np.float32)
        return self._unpack_substep_stats(raw)

    def get_last_contact_debug_info(self):
        """Same as get_contact_debug_info(), but for the step that just ended (saved before auto-reset)."""
        return self.wrapper.getLastContactDebugInfo()

    # [TEST] tester.py support ------------------------------------------------------------------

    def set_auto_reset(self, enabled):
        """When False, a terminated env is left as-is inside step() instead of being silently
        reset — call reset() explicitly once ready to continue. Used by tester.py so a fall/
        timeout/flip can actually be observed instead of being overwritten within the same step()."""
        self.wrapper.setAutoReset(enabled)

    def set_disable_success_terminal(self, disable):
        """When True, reaching the phase-dependent success milestone no longer ends the episode —
        lets tester.py watch many jump cycles back-to-back in one long free-running episode."""
        self.wrapper.setDisableSuccessTerminal(disable)

    def set_disable_auto_jump_command(self, disable):
        """When True, suppresses the randomly-timed Stand->Push jump command — Stand persists until
        force_jump_phase(1) is called explicitly. Push->Flight->Land->Stand remain physics-driven."""
        self.wrapper.setDisableAutoJumpCommand(disable)

    def get_live_jump_done_reason(self):
        """Live jumpDoneReason_ from env[0] (0=ongoing, 1=success, 2=fall, 3=timeout, 4=flip).
        Unlike get_jump_done_reason(), this isn't a reset_env()-time snapshot — use this instead
        when auto-reset is disabled, since reset_env() (and thus the snapshot) never runs then."""
        return self.wrapper.getLiveJumpDoneReason()

    def force_jump_phase(self, phase):
        """Immediately force env[0]'s jump phase (0=Stand, 1=Push, 2=Flight, 3=Land), bypassing
        the normal FSM transition legality check."""
        self.wrapper.forceJumpPhase(phase)

    def set_command_live(self, h, vx, vy):
        """Same effect as set_fixed_command(), but takes effect immediately instead of waiting for
        the next reset() — for tester.py's continuous free-running episode, where there is no next
        reset() to wait for."""
        self.wrapper.setCommandLive(h, vx, vy)
