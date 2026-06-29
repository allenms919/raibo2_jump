//
// Created by jemin on 3/1/22.
//

#ifndef RAISIM_RAISIMGYMTORCH_RAISIMGYMTORCH_ENV_ENVS_COMMON_H_
#define RAISIM_RAISIMGYMTORCH_RAISIMGYMTORCH_ENV_ENVS_COMMON_H_

#include <Eigen/Core>
#include <iostream>

using Dtype=float;
using EigenRowMajorMat=Eigen::Matrix<Dtype, -1, -1, Eigen::RowMajor>;
using EigenVec=Eigen::Matrix<Dtype, -1, 1>;
using EigenBoolVec=Eigen::Matrix<bool, -1, 1>;

extern int threadCount;

std::vector<std::string> split(const std::string &str,
                               const char Delimiter)
{
  std::istringstream iss(str);
  std::string buffer;

  std::vector<std::string> result;

  while (getline(iss, buffer, Delimiter)) {
      result.push_back(buffer);
  }

  return result;
}

std::vector<double> stringYamlToVector(std::string str)
{
  str.pop_back();
  str.erase(0, 1);
  std::vector<std::string> strVec = split(str, ',');
  std::vector<double> vec(strVec.size());
  for (int i = 0; i < strVec.size(); i++) {
    vec[i] = std::stod(strVec[i]);
  }
  return vec;
}

template <typename T>
std::vector<T> stringYamlWithCurriculumFlagToVector(const std::string &str,
                                                    const std::string &flag=">>")
{
  auto found = str.find(flag);
  std::vector<T> vec;
  if (found == std::string::npos) {
    vec.push_back(std::stod(str));
  } else {
    vec.push_back(std::stof(str.substr(0, found)));
    vec.push_back(std::stof(str.substr(found + flag.size() + 1)));
  }
  return vec;
}

class ObservationNormalization
{
 public:
  ObservationNormalization() = default;
  ~ObservationNormalization() = default;

  void create(const int &dim, const int &num_envs)
  {
    dim_ = dim;
    num_envs_ = num_envs;

    mean_.setZero(dim);
    var_.setOnes(dim);
    recentMean_.setZero(dim);
    recentVar_.setZero(dim);
    delta_.setZero(dim);
    epsilon_.setZero(dim);
    epsilon_.setConstant(1e-8);
  }

  void updateAndNormalize(Eigen::Ref<EigenRowMajorMat> ob, bool updateStatistics)
  {
    if (updateStatistics) update(ob);
    normalize(ob);
  }

  void update(Eigen::Ref<EigenRowMajorMat> &ob) {
    recentMean_ = ob.colwise().mean();
    recentVar_ = (ob.rowwise() - recentMean_.transpose()).colwise().squaredNorm() / num_envs_;

    delta_ = mean_ - recentMean_;
    for(int i=0; i<dim_; i++)
      delta_[i] = delta_[i]*delta_[i];

    float totCount = count_ + num_envs_;
    mean_ = mean_ * (count_ / totCount) + recentMean_ * (num_envs_ / totCount);
    var_ = (var_ * count_ + recentVar_ * num_envs_ + delta_ * (count_ * num_envs_ / totCount)) / (totCount);
    count_ = totCount;
  };

  void normalize(Eigen::Ref<EigenRowMajorMat> &ob) {
#pragma omp parallel for schedule(auto)
    for(int i=0; i<num_envs_; i++)
      ob.row(i) = (ob.row(i) - mean_.transpose()).template cwiseQuotient<>((var_ + epsilon_).cwiseSqrt().transpose());

  }

  void getStatistics(Eigen::Ref<EigenVec> &mean, Eigen::Ref<EigenVec> &var, float &count) {
    mean = mean_; var = var_; count = count_; }

  void setStatistics(Eigen::Ref<EigenVec> &mean, Eigen::Ref<EigenVec> &var, float count) {
    mean_ = mean; var_ = var; count_ = count; }

 private:
  int dim_ = 0;
  int num_envs_ = 0;

  EigenVec mean_;
  EigenVec var_;
  float count_ = 1e-4;
  EigenVec epsilon_;
  EigenVec recentMean_;
  EigenVec recentVar_;
  EigenVec delta_;
};

#endif //RAISIM_RAISIMGYMTORCH_RAISIMGYMTORCH_ENV_ENVS_COMMON_H_
