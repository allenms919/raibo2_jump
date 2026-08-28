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
    // Height quality window (07-28): derived from a fixed takeoff-velocity tolerance rather than a
    // flat height-relative ratio — see recordEpisodeDone(). A vertical-takeoff-velocity error of
    // +-quality_thresh_h_vel_ (evaluated at kRefLiftoffHeight, the same reference height
    // trainManager.hpp's vzRequired uses) is converted back to a height window via h = v^2/(2g) +
    // h_ref, so the tolerance widens naturally at higher h_cmd_ (a fixed dv maps to a larger dh
    // when v itself is larger) instead of scaling by a flat ratio of h_cmd_.
    quality_thresh_h_vel_ = cfg["quality_threshold_h_vel"].template As<double>(0.2);
    quality_thresh_x_  = cfg["quality_threshold_x"].template As<double>(quality_thresh_xy_);
    quality_rate_      = cfg["quality_rate"].As<double>();
    success_threshold_ = cfg["success_threshold"].As<double>();
    // Land-discovery curriculum (07-20): Flight-start RSI vertical takeoff speed, independent of
    // the h/px/etc. limits above — see recordFlightEpisodeDone()/advanceTakeoffVz(). Optional with
    // defaults so old checkpoint cfg.yaml copies (debug.py/tester.py reload) don't RSFATAL on a
    // missing key, same pattern as advance_delta_x_/quality_thresh_x_ below.
    v_takeoff_start_ = cfg["v_takeoff_start"].template As<double>(1.0);
    advance_vz_      = cfg["advance_vz"].template As<double>(0.1);

    // Static state: only initialize limits on the first env's init call.
    static bool initialized = false;
    if (!initialized) {
      double px_start = cfg["px_start"].template As<double>(xy_start);
      lim_px_ = px_start;
      lim_nx_ = lim_py_ = lim_ny_ = xy_start;
      lim_h_  = 0.0;
      takeoffVz_ = v_takeoff_start_;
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
  // isLandStart (07-29): in addition to the combined buffers/counters below (which drive lim_h_
  // advancement and are what runner.py's "eval_success_rate"/"h_rate" have always meant), every episode
  // is also tallied into a Land-start-only or Stand-start-only twin, purely for wandb visibility — see
  // getStats(). These do not themselves gate anything; advanceLimits() still reads the combined buffers.
  void recordEpisodeDone(bool success, double peak_height, bool isLandStart) {
    double mean_vx = (flight_steps_ > 0) ? flight_vx_sum_ / flight_steps_ : 0.0;
    double mean_vy = (flight_steps_ > 0) ? flight_vy_sum_ / flight_steps_ : 0.0;

    flight_vx_sum_ = flight_vy_sum_ = 0.0;
    flight_steps_  = 0;

    std::lock_guard<std::mutex> lock(buf_mutex_);

    eval_total_count_++;
    if (success) eval_success_count_++;
    if (isLandStart) {
      eval_total_count_land_++;
      if (success) eval_success_count_land_++;
    } else {
      eval_total_count_stand_++;
      if (success) eval_success_count_stand_++;
    }

    // XY quality buffers only mean anything when vx/vy are genuinely sampled from the curriculum.
    // Under vx_override_ (vx_cmd_/vy_cmd_ pinned to fixed_vx_/fixed_vy_ every episode — see the
    // vx_override_ branch below in sampleCommand()), the robot is never asked to move horizontally,
    // so "mean_vx close to vx_cmd_" is trivially satisfied by near-zero drift and would silently
    // clear quality_rate_ on the very first eval — advancing lim_px_ even though the policy has
    // never practiced tracking a real nonzero xy command. (07-27 bug: lim_px_ jumped straight to
    // advance_delta_x_ at the very first curriculum advancement despite vx_override:true in cfg.yaml.)
    if (!vx_override_) {
      // >= / <= so that vx_cmd==0 pushes to both px and nx buffers, seeding them with zero-drift
      // evidence before nonzero commands are introduced.
      if (vx_cmd_ >= 0.0)
        buf_px_.push_back(success && std::abs(mean_vx - vx_cmd_) < quality_thresh_x_);
      if (vx_cmd_ <= 0.0)
        buf_nx_.push_back(success && std::abs(mean_vx - vx_cmd_) < quality_thresh_xy_);
      if (vy_cmd_ >= 0.0)
        buf_py_.push_back(success && std::abs(mean_vy - vy_cmd_) < quality_thresh_xy_);
      if (vy_cmd_ <= 0.0)
        buf_ny_.push_back(success && std::abs(mean_vy - vy_cmd_) < quality_thresh_xy_);
    }

    // Quality is judged only against the current frontier command (the exact ceiling) for the
    // buf_h_/lim_h_ advancement gate, not every sampled height — 07-17: judging the full range let
    // easy low-height episodes pad the pass rate, letting lim_h_ advance several rungs in quick
    // succession without the frontier itself ever being reliably mastered, then collapsing hard
    // once a genuinely difficult ceiling hit. Epsilon tolerance guards against float drift from
    // repeated lim_h_ += advance_delta_h_ adds.
    //
    // Below-ceiling episodes (h_cmd_ < h_start_+lim_h_ — the 60% "practice" slice from
    // sampleCommand() plus the 5% zero-command branch) are tracked separately in buf_h_below_
    // (07-27) purely for visibility — logged to wandb as h_rate_below_ceiling, alongside h_rate's
    // ceiling-only view — and do NOT drive lim_h_ advancement themselves: a policy that's solid at
    // low/mid heights but not yet at the frontier shouldn't unlock a higher ceiling on that basis.
    bool countsForHGate = std::abs(h_cmd_ - (h_start_ + lim_h_)) < 1e-6;
    // Asymmetric, velocity-derived tolerance (07-28, replaces the flat height-relative ratio) —
    // applies identically whether this episode counts toward the ceiling gate or the below-ceiling
    // view. See isHeightWithinQuality() for the exact window formula.
    bool heightOk = success && isHeightWithinQuality(h_cmd_, peak_height);
    if (countsForHGate) {
      buf_h_.push_back(heightOk);
      (isLandStart ? buf_h_land_ : buf_h_stand_).push_back(heightOk);
    } else {
      buf_h_below_.push_back(heightOk);
      (isLandStart ? buf_h_below_land_ : buf_h_below_stand_).push_back(heightOk);
    }
  }

  // Asymmetric, velocity-derived height-quality window (07-28) — shared by recordEpisodeDone()'s
  // buf_h_/buf_h_below_ gating above and by any caller needing a mid-episode "did this jump's peak
  // land inside the commanded height's quality range" check. kRefLiftoffHeight/kG match trainManager.hpp's vzRequired exactly, so
  // this window judges `height` against the same ballistic model the push reward itself targets:
  // convert h_cmd to its required takeoff velocity, widen by +-quality_thresh_h_vel_, convert back to
  // a height window. h(v) = v^2/(2g) + h_ref is convex, so the upper bound sits farther from h_cmd
  // than the lower bound does (e.g. at h_cmd=0.8: v_req~1.98 m/s -> window ~[0.76, 0.84]; at
  // h_cmd=1.6: v_req~4.43 m/s -> window ~[1.51, 1.69] — both from a flat 0.2 m/s tolerance). Does
  // NOT itself check episode success — callers that need that (e.g. recordEpisodeDone()) AND it in
  // separately.
  bool isHeightWithinQuality(double h_cmd, double height) const {
    constexpr double kG = 9.81;
    constexpr double kRefLiftoffHeight = 0.57;
    double vRequired = std::sqrt(std::max(0.0, 2.0 * kG * (h_cmd - kRefLiftoffHeight)));
    double hLow  = std::pow(std::max(0.0, vRequired - quality_thresh_h_vel_), 2) / (2.0 * kG) + kRefLiftoffHeight;
    double hHigh = std::pow(vRequired + quality_thresh_h_vel_, 2) / (2.0 * kG) + kRefLiftoffHeight;
    return height > hLow && height < hHigh;
  }

  // Land-discovery curriculum (07-20): records the outcome of a Flight-start RSI episode against
  // its own population, independent of recordEpisodeDone()'s push-height-eval bookkeeping above —
  // called from reset_env() whenever the episode that just ended had startPhase_==2. Success reuses
  // the same milestone as everywhere else: jumpDoneReason_==1 (reached Stand after a real landing).
  void recordFlightEpisodeDone(bool success) {
    std::lock_guard<std::mutex> lock(buf_mutex_);
    buf_land_.push_back(success);
  }

  // Call immediately before evaluate() — wipes training-rollout episodes from buffers.
  void clearBuffers() {
    std::lock_guard<std::mutex> lock(buf_mutex_);
    buf_px_.clear(); buf_nx_.clear(); buf_py_.clear(); buf_ny_.clear(); buf_h_.clear();
    buf_h_below_.clear();
    buf_land_.clear();
    buf_h_land_.clear(); buf_h_below_land_.clear();
    buf_h_stand_.clear(); buf_h_below_stand_.clear();
    eval_success_count_ = 0;
    eval_total_count_   = 0;
    eval_success_count_land_ = 0;
    eval_total_count_land_   = 0;
    eval_success_count_stand_ = 0;
    eval_total_count_stand_   = 0;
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

  // Land-discovery curriculum (07-20): advances takeoffVz_ purely off land_rate — deliberately NOT
  // gated by the push-height eval's success_threshold_ below, since Flight-start episodes are a
  // separate population from the Push-from-stand-pose episodes that gate feeds on, and during this
  // pre-lim_h stage the push-height eval may have little or no signal yet. Frozen once lim_h_ has
  // started advancing: forcePushFromStand (trainManager.hpp's reset_env()) means startPhase_ is
  // never 2 again past that point, so land_rate would otherwise just go stale.
  void advanceTakeoffVz() {
    if (!randomize_ || lim_h_ > 1e-9) return;
    if (buf_land_.empty()) return;
    double land_rate = std::count(buf_land_.begin(), buf_land_.end(), true) / (double)buf_land_.size();
    if (land_rate >= quality_rate_) takeoffVz_ += advance_vz_;
  }

  // Call immediately after evaluate() — checks eval-only quality and advances limits.
  void advanceLimits() {
    advanceTakeoffVz();
    if (eval_total_count_ == 0 || !randomize_) return;
    double success_rate = eval_success_count_ / (double)eval_total_count_;
    if (success_rate < success_threshold_) return;

    auto passRate = [](const std::deque<bool>& buf) -> double {
      if (buf.empty()) return 0.0;
      return std::count(buf.begin(), buf.end(), true) / (double)buf.size();
    };

    // First-rung bootstrap (07-17) removed (07-23): it existed to soften the "stutter" caused by
    // one big 0.05m jump in h_cmd_ from a command that had been perfectly constant its whole life.
    // With advance_delta_h_ now 0.01m (a 5x finer grid, matching the original pre-07-16 curriculum),
    // each individual advance is small enough that the bootstrap's own mitigation is no longer needed.
    if (passRate(buf_h_)  >= quality_rate_) {
      lim_h_ = std::min(lim_h_ + advance_delta_h_, h_max_ - h_start_);
    }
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
    }

    // vx_override: fix vx/vy while still sampling h — applies regardless of which branch above ran.
    // Previously only checked inside the General (quadrant+ellipse) branch, so it was silently
    // ignored whenever lim_py_==lim_ny_==0 (this project's config) forced the x-only branch instead,
    // letting vx_cmd_ (and therefore lim_px_, via recordEpisodeDone()'s quality gate) drift upward
    // despite vx_override:true.
    if (vx_override_) {
      vx_cmd_ = fixed_vx_;
      vy_cmd_ = fixed_vy_;
    }

    // Step 7 — Height command (independent draw). 40% of episodes get the exact ceiling
    // (h_start_+lim_h_) — concentrating practice, and recordEpisodeDone()'s quality-gate data, at
    // the actual frontier; the other 60% draw uniformly among grid points (advance_delta_h_ apart,
    // now 0.01m — see cfg.yaml) strictly below the ceiling.
    int nBelowCeiling = static_cast<int>(std::round(lim_h_ / advance_delta_h_));  // grid points strictly below ceiling
    if (uni(gen) < 0.40 || nBelowCeiling <= 0) {
      h_cmd_ = h_start_ + lim_h_;
    } else {
      std::uniform_int_distribution<int> gridDist(0, nBelowCeiling - 1);
      h_cmd_ = h_start_ + gridDist(gen) * advance_delta_h_;
    }
    h_cmd_  = std::round(h_cmd_  * 100.0) / 100.0;  // defensive snap against float drift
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
  double getTakeoffVz() const { return takeoffVz_; }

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
    // 07-29: Land-start-only and Stand-start-only twins of h_rate/h_rate_below_ceiling/
    // eval_success_rate, purely for wandb visibility — see recordEpisodeDone(). "h_rate"/
    // "eval_success_rate" (combined, unsuffixed) remain the ones that actually gate lim_h_.
    double success_rate_land = (eval_total_count_land_ > 0)
        ? eval_success_count_land_ / (double)eval_total_count_land_ : 0.0;
    double success_rate_stand = (eval_total_count_stand_ > 0)
        ? eval_success_count_stand_ / (double)eval_total_count_stand_ : 0.0;
    return {
      {"h_rate",  passRate(buf_h_)},  {"h_size",  (double)buf_h_.size()},
      {"h_rate_below_ceiling", passRate(buf_h_below_)}, {"h_rate_below_ceiling_size", (double)buf_h_below_.size()},
      {"px_rate", passRate(buf_px_)}, {"px_size", (double)buf_px_.size()},
      {"nx_rate", passRate(buf_nx_)}, {"nx_size", (double)buf_nx_.size()},
      {"py_rate", passRate(buf_py_)}, {"py_size", (double)buf_py_.size()},
      {"ny_rate", passRate(buf_ny_)}, {"ny_size", (double)buf_ny_.size()},
      {"land_rate", passRate(buf_land_)}, {"land_size", (double)buf_land_.size()},
      {"lim_h",  lim_h_},
      {"takeoff_vz", takeoffVz_},
      {"lim_px", lim_px_}, {"lim_nx", lim_nx_},
      {"lim_py", lim_py_}, {"lim_ny", lim_ny_},
      {"eval_success_rate", success_rate},
      {"eval_total",        (double)eval_total_count_},
      {"h_rate_land",  passRate(buf_h_land_)},  {"h_size_land",  (double)buf_h_land_.size()},
      {"h_rate_below_ceiling_land", passRate(buf_h_below_land_)},
      {"h_rate_below_ceiling_size_land", (double)buf_h_below_land_.size()},
      {"eval_success_rate_land", success_rate_land},
      {"eval_total_land",        (double)eval_total_count_land_},
      {"h_rate_stand",  passRate(buf_h_stand_)},  {"h_size_stand",  (double)buf_h_stand_.size()},
      {"h_rate_below_ceiling_stand", passRate(buf_h_below_stand_)},
      {"h_rate_below_ceiling_size_stand", (double)buf_h_below_stand_.size()},
      {"eval_success_rate_stand", success_rate_stand},
      {"eval_total_stand",        (double)eval_total_count_stand_},
    };
  }
  // [/DEBUG]

 private:
  // ── Shared across all 200 envs (inline static) ────────────────────────────
  inline static double lim_px_ = 0.0, lim_nx_ = 0.0, lim_py_ = 0.0, lim_ny_ = 0.0;
  inline static double lim_h_  = 0.0;
  inline static double takeoffVz_ = 1.0;  // land-discovery curriculum: current Flight-start RSI takeoff speed ceiling (m/s)
  inline static std::deque<bool> buf_px_, buf_nx_, buf_py_, buf_ny_, buf_h_, buf_h_below_, buf_land_;
  // 07-29: Land-start-only / Stand-start-only twins of buf_h_/buf_h_below_, for wandb visibility only
  // (see getStats()) — not read by advanceLimits(), which still uses the combined buf_h_/buf_h_below_.
  inline static std::deque<bool> buf_h_land_, buf_h_below_land_, buf_h_stand_, buf_h_below_stand_;
  inline static std::mutex       buf_mutex_;
  inline static int eval_success_count_ = 0;
  inline static int eval_total_count_   = 0;
  inline static int eval_success_count_land_  = 0;
  inline static int eval_total_count_land_    = 0;
  inline static int eval_success_count_stand_ = 0;
  inline static int eval_total_count_stand_   = 0;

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
  double quality_thresh_h_vel_ = 0.2;  // m/s tolerance on takeoff velocity (07-28), see init()/recordEpisodeDone()
  double quality_rate_      = 0.80;
  double success_threshold_ = 0.50;
  double v_takeoff_start_   = 1.0;
  double advance_vz_        = 0.1;
  bool   randomize_         = false;
  bool   vx_override_       = false;
  double fixed_h_ = 0.7, fixed_vx_ = 0.0, fixed_vy_ = 0.0;

  // Per-episode flight vel accumulator (per-instance: tracks this env's current episode)
  double flight_vx_sum_ = 0.0, flight_vy_sum_ = 0.0;
  int    flight_steps_  = 0;
};

} // namespace raisim

#endif // RSG_RAIBOT__COMMAND_CURRICULUM_HPP_
