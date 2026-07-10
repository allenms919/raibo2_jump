// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef RSG_RAIBOT__COMMAND_CURRICULUM_HPP_
#define RSG_RAIBOT__COMMAND_CURRICULUM_HPP_

#include <deque>
#include <random>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <mutex>
#include "Yaml.hpp"

namespace raisim {

class CommandCurriculum {
 public:

  void init(const Yaml::Node& cfg) {
    randomize_   = cfg["randomize"].As<bool>();
    vx_override_ = cfg["vx_override"].template As<bool>(false);
    fixed_h_     = cfg["fixed_h"].As<double>();
    fixed_vx_    = cfg["fixed_vx"].As<double>();
    fixed_vy_    = cfg["fixed_vy"].As<double>();

    h_start_           = cfg["h_start"].As<double>();
    h_max_             = cfg["h_max"].As<double>();
    double xy_start    = cfg["xy_start"].As<double>();
    advance_delta_xy_  = cfg["advance_delta_xy"].As<double>();
    advance_delta_h_   = cfg["advance_delta_h"].As<double>();
    advance_delta_x_   = cfg["advance_delta_x"].template As<double>(advance_delta_xy_);
    quality_thresh_xy_ = cfg["quality_threshold_xy"].As<double>();
    quality_thresh_h_  = cfg["quality_threshold_h"].As<double>();
    quality_thresh_x_  = cfg["quality_threshold_x"].template As<double>(quality_thresh_xy_);
    quality_rate_      = cfg["quality_rate"].As<double>();
    success_threshold_ = cfg["success_threshold"].As<double>();

    // Static state: only initialize limits on the first env's init call.
    static bool initialized = false;
    if (!initialized) {
      double px_start = cfg["px_start"].template As<double>(xy_start);
      lim_px_ = px_start;
      lim_nx_ = lim_py_ = lim_ny_ = xy_start;
      lim_h_  = 0.0;
      initialized = true;
    }

    h_cmd_  = h_start_;
    vx_cmd_ = 0.0;
    vy_cmd_ = 0.0;

    flight_vx_sum_ = flight_vy_sum_ = 0.0;
    flight_steps_  = 0;
  }

  void accumulateFlightVel(double vx_body, double vy_body) {
    flight_vx_sum_ += vx_body;
    flight_vy_sum_ += vy_body;
    flight_steps_++;
  }

  // Called from perAgentStep (OpenMP parallel) — mutex protects shared buffer writes.
  // Buffers accumulate freely; clearBuffers() is called before evaluate() to ensure
  // advanceLimits() sees only greedy-policy episodes.
  void recordEpisodeDone(bool success, double peak_height) {
    double mean_vx = (flight_steps_ > 0) ? flight_vx_sum_ / flight_steps_ : 0.0;
    double mean_vy = (flight_steps_ > 0) ? flight_vy_sum_ / flight_steps_ : 0.0;

    flight_vx_sum_ = flight_vy_sum_ = 0.0;
    flight_steps_  = 0;

    std::lock_guard<std::mutex> lock(buf_mutex_);

    eval_total_count_++;
    if (success) eval_success_count_++;

    // XY quality: >= / <= so that vx_cmd==0 pushes to both px and nx buffers,
    // seeding them with zero-drift evidence before nonzero commands are introduced.
    if (vx_cmd_ >= 0.0)
      buf_px_.push_back(success && std::abs(mean_vx - vx_cmd_) < quality_thresh_x_);
    if (vx_cmd_ <= 0.0)
      buf_nx_.push_back(success && std::abs(mean_vx - vx_cmd_) < quality_thresh_xy_);
    if (vy_cmd_ >= 0.0)
      buf_py_.push_back(success && std::abs(mean_vy - vy_cmd_) < quality_thresh_xy_);
    if (vy_cmd_ <= 0.0)
      buf_ny_.push_back(success && std::abs(mean_vy - vy_cmd_) < quality_thresh_xy_);

    buf_h_.push_back(success && std::abs(peak_height - h_cmd_) < quality_thresh_h_);
  }

  // Call immediately before evaluate() — wipes training-rollout episodes from buffers.
  void clearBuffers() {
    std::lock_guard<std::mutex> lock(buf_mutex_);
    buf_px_.clear(); buf_nx_.clear(); buf_py_.clear(); buf_ny_.clear(); buf_h_.clear();
    eval_success_count_ = 0;
    eval_total_count_   = 0;
  }

  // Override command for next episode — used by debug.py for per-episode keyboard input.
  // Sets randomize_=false so sampleCommand() returns fixed values until changed again.
  void setFixedCommand(double h, double vx, double vy) {
    randomize_ = false;
    fixed_h_   = h;
    fixed_vx_  = vx;
    fixed_vy_  = vy;
  }

  // Set limits directly — used by debug.py to restore the limits saved at a checkpoint.
  void setLimits(double lim_h, double lim_px, double lim_nx, double lim_py, double lim_ny) {
    lim_h_  = lim_h;
    lim_px_ = lim_px;
    lim_nx_ = lim_nx;
    lim_py_ = lim_py;
    lim_ny_ = lim_ny;
  }

  // Call immediately after evaluate() — checks eval-only quality and advances limits.
  void advanceLimits() {
    if (eval_total_count_ == 0 || !randomize_) return;
    double success_rate = eval_success_count_ / (double)eval_total_count_;
    if (success_rate < success_threshold_) return;

    auto passRate = [](const std::deque<bool>& buf) -> double {
      if (buf.empty()) return 0.0;
      return std::count(buf.begin(), buf.end(), true) / (double)buf.size();
    };

    if (passRate(buf_h_)  >= quality_rate_) lim_h_  = std::min(lim_h_ + advance_delta_h_, h_max_ - h_start_);
    if (passRate(buf_px_) >= quality_rate_) lim_px_ += advance_delta_x_;
    // lim_nx_, lim_py_, lim_ny_ never advance in this config
  }

  void sampleCommand(std::mt19937& gen) {
    if (!randomize_) {
      h_cmd_  = fixed_h_;
      vx_cmd_ = fixed_vx_;
      vy_cmd_ = fixed_vy_;
      return;
    }

    std::uniform_real_distribution<double> uni(0.0, 1.0);

    // Step 1 — 5% zero command
    if (uni(gen) < 0.05) {
      h_cmd_  = h_start_;
      vx_cmd_ = 0.0;
      vy_cmd_ = 0.0;
      return;
    }

    // Step 2 — Set vx/vy
    if (lim_py_ == 0.0 && lim_ny_ == 0.0) {
      // x-only: bimodal sampling in [0, lim_px_] (positive only when lim_nx_=0)
      double u = uni(gen);
      double r = (u < (45.0/95.0)) ? uni(gen)*0.8*lim_px_ : 0.8*lim_px_ + uni(gen)*0.2*lim_px_;
      vx_cmd_ = r;
      vy_cmd_ = 0.0;
    } else {
      // General: quadrant + ellipse sampling
      std::uniform_int_distribution<int> quadDist(0, 3);
      int q = quadDist(gen);
      double a, b;
      switch (q) {
        case 0: a = lim_px_; b = lim_py_; break;
        case 1: a = lim_nx_; b = lim_py_; break;
        case 2: a = lim_nx_; b = lim_ny_; break;
        default: a = lim_px_; b = lim_ny_; break;
      }

      double theta = uni(gen) * M_PI_2;
      double cosT  = std::cos(theta);
      double sinT  = std::sin(theta);

      double r_max = 0.0;
      if (a > 0.0 && b > 0.0) {
        double denom = std::sqrt(b*b*cosT*cosT + a*a*sinT*sinT);
        r_max = (a * b) / denom;
      }

      double u = uni(gen);
      double r = (u < (45.0/95.0)) ? uni(gen)*0.8*r_max : 0.8*r_max + uni(gen)*0.2*r_max;

      double raw_vx = r * cosT;
      double raw_vy = r * sinT;
      switch (q) {
        case 0: vx_cmd_ = +raw_vx; vy_cmd_ = +raw_vy; break;
        case 1: vx_cmd_ = -raw_vx; vy_cmd_ = +raw_vy; break;
        case 2: vx_cmd_ = -raw_vx; vy_cmd_ = -raw_vy; break;
        default: vx_cmd_ = +raw_vx; vy_cmd_ = -raw_vy; break;
      }

      // vx_override: fix vx/vy while still sampling h
      if (vx_override_) {
        vx_cmd_ = fixed_vx_;
        vy_cmd_ = fixed_vy_;
      }
    }

    // Step 7 — Height command (independent draw)
    double uh = uni(gen);
    if (uh < 0.05) {
      h_cmd_ = h_start_;
    } else if (uh < 0.50) {
      h_cmd_ = h_start_ + uni(gen) * 0.8 * lim_h_;
    } else {
      h_cmd_ = h_start_ + 0.8 * lim_h_ + uni(gen) * 0.2 * lim_h_;
    }
    // When lim_h_ == 0, all branches give h_start_

    // Quantize to 2 decimal places: reduces the command space so the policy
    // encounters a small discrete set of new commands when limits advance.
    h_cmd_  = std::round(h_cmd_  * 100.0) / 100.0;
    vx_cmd_ = std::round(vx_cmd_ * 100.0) / 100.0;
    vy_cmd_ = std::round(vy_cmd_ * 100.0) / 100.0;
  }

  double getHCmd()  const { return h_cmd_; }
  double getVxCmd() const { return vx_cmd_; }
  double getVyCmd() const { return vy_cmd_; }

  double getLimPX() const { return lim_px_; }
  double getLimNX() const { return lim_nx_; }
  double getLimPY() const { return lim_py_; }
  double getLimNY() const { return lim_ny_; }
  double getLimH()  const { return lim_h_; }

  // [DEBUG] Pass rates, buffer sizes, limits, and eval success stats for wandb logging.
  // Remove together with getCurriculumStats() in trainManager/Environment/VectorizedEnvironment,
  // the pybind def in raisim_gym.cpp, the wrapper in RaisimGymVecEnv.py, and the log call in runner.py.
  std::map<std::string, double> getStats() const {
    auto passRate = [](const std::deque<bool>& buf) -> double {
      if (buf.empty()) return 0.0;
      return std::count(buf.begin(), buf.end(), true) / (double)buf.size();
    };
    double success_rate = (eval_total_count_ > 0)
        ? eval_success_count_ / (double)eval_total_count_ : 0.0;
    return {
      {"h_rate",  passRate(buf_h_)},  {"h_size",  (double)buf_h_.size()},
      {"px_rate", passRate(buf_px_)}, {"px_size", (double)buf_px_.size()},
      {"nx_rate", passRate(buf_nx_)}, {"nx_size", (double)buf_nx_.size()},
      {"py_rate", passRate(buf_py_)}, {"py_size", (double)buf_py_.size()},
      {"ny_rate", passRate(buf_ny_)}, {"ny_size", (double)buf_ny_.size()},
      {"lim_h",  lim_h_},
      {"lim_px", lim_px_}, {"lim_nx", lim_nx_},
      {"lim_py", lim_py_}, {"lim_ny", lim_ny_},
      {"eval_success_rate", success_rate},
      {"eval_total",        (double)eval_total_count_},
    };
  }
  // [/DEBUG]

 private:
  // ── Shared across all 200 envs (inline static) ────────────────────────────
  inline static double lim_px_ = 0.0, lim_nx_ = 0.0, lim_py_ = 0.0, lim_ny_ = 0.0;
  inline static double lim_h_  = 0.0;
  inline static std::deque<bool> buf_px_, buf_nx_, buf_py_, buf_ny_, buf_h_;
  inline static std::mutex       buf_mutex_;
  inline static int eval_success_count_ = 0;
  inline static int eval_total_count_   = 0;

  // ── Per-instance: current episode command ─────────────────────────────────
  double h_start_ = 0.7;
  double h_max_   = 1.5;
  double h_cmd_   = 0.7;
  double vx_cmd_  = 0.0, vy_cmd_ = 0.0;

  // Config (identical across all envs; stored per-instance for local reads)
  double advance_delta_xy_  = 0.0;
  double advance_delta_x_   = 0.0;
  double advance_delta_h_   = 0.1;
  double quality_thresh_xy_ = 0.1;
  double quality_thresh_x_  = 0.1;
  double quality_thresh_h_  = 0.1;
  double quality_rate_      = 0.80;
  double success_threshold_ = 0.50;
  bool   randomize_         = false;
  bool   vx_override_       = false;
  double fixed_h_ = 0.7, fixed_vx_ = 0.0, fixed_vy_ = 0.0;

  // Per-episode flight vel accumulator (per-instance: tracks this env's current episode)
  double flight_vx_sum_ = 0.0, flight_vy_sum_ = 0.0;
  int    flight_steps_  = 0;
};

} // namespace raisim

#endif // RSG_RAIBOT__COMMAND_CURRICULUM_HPP_
