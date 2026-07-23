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

    def set_fixed_command(self, h, vx, vy):
        """Override command for the next episode. Sets randomize=false in CommandCurriculum."""
        self.wrapper.setFixedCommand(h, vx, vy)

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
