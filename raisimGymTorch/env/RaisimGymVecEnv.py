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

    def set_fixed_command(self, h, vx, vy):
        """Override command for the next episode. Sets randomize=false in CommandCurriculum."""
        self.wrapper.setFixedCommand(h, vx, vy)

    def get_jump_done_reason(self):
        """Returns jumpDoneReason_ from env[0]: 0=ongoing, 1=success, 2=fall, 3=timeout."""
        return self.wrapper.getJumpDoneReason()

    def get_contact_debug_info(self):
        """Returns all current (non-skip) contacts as a string: 'BODY_NAME[self|ext] ...'"""
        return self.wrapper.getContactDebugInfo()

    def get_last_terminal_body_name(self):
        """Returns the body name that triggered the contact-loop terminal last episode (saved before auto-reset)."""
        return self.wrapper.getLastTerminalBodyName()
