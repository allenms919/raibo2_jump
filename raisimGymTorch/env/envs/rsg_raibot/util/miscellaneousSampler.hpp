#pragma once

Eigen::Vector2d ovalSampler(const double &speed, const double &ang, const double &forward, const double &backward, const double &sideways) {
  Eigen::Vector2d vel;
  vel << ((forward + backward) / 2.) * speed * cos(M_PI * ang) + ((forward - backward) / 2.),
      sideways * speed * sin(M_PI * ang);
  return vel;
}

Eigen::Vector2d eggSampler(const double &speed, const double &ang, const double &forward, const double &backward, const double &sideways) {
  Eigen::Vector2d vel;
  vel << speed * cos(M_PI * ang),
      sideways * speed * sin(M_PI * ang);
  if (vel[0] < 0)
    vel[0] *= backward;
  else
    vel[0] *= forward;
  return vel;
}

Eigen::VectorXd noisyGC(const Eigen::VectorXd &gc_init_,
                        std::normal_distribution<double> &normDist_, std::mt19937 &gen_,
                        const double &randomizationCurriculum) {
  Eigen::VectorXd gc(gc_init_.size());
  for (int i = 0; i < gc.size(); ++i) {
    if (i < 3) { gc[i] = gc_init_[i]; continue; }
    gc[i] = gc_init_[i] + randomizationCurriculum * normDist_(gen_) * 0.2;
  }
  if (normDist_(gen_) < 0)
    gc[6] *= -1;

  gc.segment(3, 4) /= gc.segment(3, 4).norm();
  return gc;
}

Eigen::VectorXd noisyGV(const Eigen::VectorXd &gv_init_,
                        std::normal_distribution<double> &normDist_, std::mt19937 &gen_,
                        const double &randomizationCurriculum) {
  Eigen::VectorXd gv(gv_init_.size());
  bool smallNoise = false;
  if (normDist_(gen_) < -1.) smallNoise = true;

  for (int i = 0; i < gv.size(); ++i) {
    if (i == 0) { gv[i] = gv_init_[i] + randomizationCurriculum * normDist_(gen_) * 0.20; continue; } // x vel
    if (i == 1) { gv[i] = gv_init_[i] + randomizationCurriculum * normDist_(gen_) * 0.15; continue; } // y vel
    if (i == 2) { gv[i] = gv_init_[i] + randomizationCurriculum * normDist_(gen_) * 0.10; continue; } // z vel
    if (i <  6) { gv[i] = gv_init_[i] + randomizationCurriculum * normDist_(gen_) * 0.20; continue; } // rpy vel
    if (smallNoise) { gv[i] = gv_init_[i] + randomizationCurriculum * normDist_(gen_) * 0.25; continue; } // joint speed
    else { gv[i] = gv_init_[i] + randomizationCurriculum * normDist_(gen_) * 5.0; } // joint speed
    if (gv[i] > 10.0) gv[i] = 10.0;
    if (gv[i] < -10.0) gv[i] = -10.0;
  }
  return gv;
}

class SineWaveGenerator {
 private:
  double amp_;
  double freq_;
  double phase_;

 public:
  void set(double amp, double freq, double phase) {
    amp_ = amp;
    freq_ = freq;
    phase_ = phase;
  }

  double eval(const double t) {
    return amp_ * std::sin(2 * 3.14159 * freq_ * t + phase_);
  }
};

/// following notation of Wikipedia
/// https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process
class OrnsteinUhlenbeckProcess {
 private:
  double x_;
  double theta_;
  double sigma_;
  double prev_t_;

 public:
  void init() {
    x_ = 0.;
    theta_ = 0.;
    sigma_ = 0.;
    prev_t_ = 0.;
  }

  void reset(double th, double sig, double t) {
    theta_ = th;
    sigma_ = sig;
    prev_t_ = t;
  }

  double eval(const double t, const double z) { // z ~ N(0, 1)
    double dt = t - prev_t_;
    prev_t_ = t;

    x_ += -theta_ * x_ * dt + sigma_ * z;
    return x_;
  }
};