//
// Created by suyoung on 5/18/23.
//

#ifndef _RAIBO_GYM_FOOT_TRAJECTORY_GENERATOR_HPP
#define _RAIBO_GYM_FOOT_TRAJECTORY_GENERATOR_HPP

namespace robot::raibo2
{

class FootTrajectoryGenerator
{
 private:
  /// fixed
  double freq_ = 0.0;

  /// variable
  double stride_ = 0.0;
  double amplitude_ = 0.0;
  double phaseOffset_ = 0.0;
  double freqOffset_ = 0.0;
  double height_ = 0.0;

  double phase_ = 0.0;

 public:
  void create(const double &defaultFrequency)
  {
    freq_ = defaultFrequency;
  }

  void set(const double &stride,
           const double &amplitude,
           const double &phaseOffset,
           const double &freqOffset,
           const double &height)
  {
    stride_ = std::max(stride, 0.0);
    amplitude_ = std::max(amplitude, 0.0);
    phaseOffset_ = phaseOffset;
    freqOffset_ = freqOffset;
    height_ = height;
  }

  void set(const Eigen::VectorXd &params)
  {
    stride_ = std::max(params[0], 0.0);
    amplitude_ = std::max(params[1], 0.0);
    phaseOffset_ = params[2];
    freqOffset_ = params[3];
    height_ = params[4];
  }
  
  [[nodiscard]] double getZ(const double &time)
  {
    double phase = std::remainder(phaseOffset_ + (freq_ + freqOffset_) * time, 2 * M_PI);
    phase_ = phase < 0 ? phase + 2 * M_PI : phase;
    double k = 2 * (phase_ - M_PI) / M_PI;
    if (k <= 0) {
      return height_;
    }
    if (k < 1) {
      return amplitude_ * (-2 * k * k * k + 3 * k * k) + height_;
    } else {
      return amplitude_ * (2 * k * k * k - 9 * k * k + 12 * k - 4) + height_;
    }
  }
  
  [[nodiscard]] double getX(const double &time) const
  {
    return stride_ * std::cos(phaseOffset_ + (freq_ + freqOffset_) * time);
  }

  void get(const double &time, Eigen::Block<Eigen::Matrix<double, -1, 1>, -1, 1> pos)
  {
    pos << getX(time), 0.0, getZ(time);
  }

  void get(const double &time, Eigen::VectorXd &pos)
  {
    RSFATAL_IF(pos.size() != 3, "pos size should be 3")
    pos << getX(time), 0.0, getZ(time);
  }

  double getPhase()
  {
    return phase_;
  }
};

} // namespace robot::raibo2

#endif //_RAIBO_GYM_FOOT_TRAJECTORY_GENERATOR_HPP
