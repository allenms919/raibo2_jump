// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#include "raisim/World.hpp"
#include "raisim/RaisimServer.hpp"
#include "../../../Common.hpp"
#include "joystick/joystick.hh"
#include "torch/script.h"
#include "../../../Yaml.hpp"
#include "../Environment.hpp"

#include <torch/torch.h>
#include <fstream>

Eigen::VectorXf stringToEigenVector(const std::string &str);
std::string yamlFileToString(const std::string &cfgName, const std::string &path);
torch::Tensor eigenVectorToTorchTensor(const Eigen::VectorXf &e);
Eigen::VectorXf torchTensorToEigenVector(const torch::Tensor &t);
void generateCommandFromJoystick (Eigen::Vector3f &command, Joystick &joystick,
                                  JoystickEvent &event, std::function<void()> &reset);

struct joystickLimits {
  static Eigen::Vector4f normalLimits;
  static Eigen::Vector4f boostLimits;
  static Eigen::Vector4f commandLimits;
};
Eigen::Vector4f joystickLimits::normalLimits = {1.0, 1.0, 1.0, 1.0};
Eigen::Vector4f joystickLimits::boostLimits = {2.5, 1.5, 1.5, 2.0};
Eigen::Vector4f joystickLimits::commandLimits = joystickLimits::normalLimits;

int main (int argc, char* argv[]) {
  RSFATAL_IF(argc != 4, "got " << argc << " arguments. "
    << "This executable takes three arguments: 1. resource directory, 2. configuration file, 3. tester config")

  /// parse config
  std::string resourceDir(argv[1]), envCfgFile(argv[2]), testerCfgFile(argv[3]);
  std::string envCfgStr = yamlFileToString("environment", envCfgFile);
  std::string testerCfgStr = yamlFileToString("tester", testerCfgFile);
  Yaml::Node env_cfg, test_cfg;
  Yaml::Parse(env_cfg, envCfgStr);
  Yaml::Parse(test_cfg, testerCfgStr);

  bool recurrentFlag;
  int sleep_time;
  int cur_iter;
  READ_YAML(bool, recurrentFlag, test_cfg["flags"]["enable_recurrent_policy"])
  READ_YAML(int, sleep_time, test_cfg["sleep_time(ms)"])
  READ_YAML(int, cur_iter, test_cfg["curriculum_iteration"])

  /// set environment
  for (auto flag = env_cfg["flags"].Begin(); flag != env_cfg["flags"].End(); flag++) {
    if (test_cfg["flags"][(*flag).first].IsNone()) {
      env_cfg["flags"][(*flag).first] = Yaml::Node("false");
    } else {
      env_cfg["flags"][(*flag).first] = test_cfg["flags"][(*flag).first];
    }
  }
  env_cfg["server_port"] = test_cfg["test_server_port"];

  joystickLimits::normalLimits = stringToEigenVector(test_cfg["cmd_normal_limit"].As<std::string>());
  joystickLimits::boostLimits = stringToEigenVector(test_cfg["cmd_boost_limit"].As<std::string>());

  raisim::ENVIRONMENT env(resourceDir, env_cfg, true);
  env.reset();

  /// set network
  int obDim = env.getObDim();
  std::string networkDir;
  READ_YAML(std::string, networkDir, test_cfg["network_dir"])
  std::unique_ptr<torch::jit::script::Module> actor;
  std::unique_ptr<torch::jit::script::Module> encoder;
  Eigen::VectorXf obsMean(obDim);
  Eigen::VectorXf obsVariance(obDim);

  try {
    actor = std::make_unique<torch::jit::script::Module>(
        torch::jit::load(networkDir + "/actor.pt"));
    RSFATAL_IF(actor == nullptr, "actor is not loaded");
  } catch (std::exception &e) {
    RSFATAL(e.what())
  }

  std::string in_line;
  std::ifstream obsMean_file(networkDir + "/obs_mean.csv");
  std::ifstream obsVariance_file(networkDir + "/obs_var.csv");

  if (obsMean_file.is_open()) {
    for (int i = 0; i < obsMean.size(); ++i) {
      std::getline(obsMean_file, in_line, '\n');
      obsMean(i) = std::stof(in_line);
    }
  }

  if (obsVariance_file.is_open()) {
    for (int i = 0; i < obsVariance.size(); ++i) {
      std::getline(obsVariance_file, in_line, '\n');
      obsVariance(i) = std::stof(in_line);
    }
  }

  obsMean_file.close();
  obsVariance_file.close();

  Eigen::VectorXf observation(obDim);

  Joystick joystick;
  JoystickEvent event;
  Eigen::Vector3f command = {0.0, 0.0, 0.0};
  torch::jit::IValue hidden;
  bool firstStep = true;

  std::function<void()> _reset = [&] () {
    firstStep = true;
    env.reset();
  };

  for (int i = 0; i < cur_iter; ++i) {
    env.curriculumUpdate();
  }

  /// config test_logger
  std::ofstream ofs;
  if (test_cfg["test_logger"]["enable"].As<bool>()) {
    ofs.open(test_cfg["test_logger"]["log_path"].As<std::string>());
    RSFATAL_IF(!ofs.is_open(), "failed to open the log file")
  }

  int maxStep = 100000000;
  for (int i = 0; i < maxStep; ++i)
  {
    /// joystick
    generateCommandFromJoystick(command, joystick, event, _reset);
    RSINFO("command: " << command.transpose())

    /// observe environment
    env.getController()->setCommand(command);
    env.observe(observation);

    /// log
    if (test_cfg["test_logger"]["enable"].As<bool>()) {
      Eigen::IOFormat CSVFormat(Eigen::StreamPrecision, Eigen::DontAlignCols, ", ", "\n");
      ofs << env.getWorld()->getWorldTime() << ", "
        << observation.transpose().format(CSVFormat) << '\n';
    }

    /// normalize the obs
    for (int i = 0; i < observation.size(); ++i) {
      observation(i) = (observation(i) - obsMean(i)) / std::sqrt(obsVariance(i) + 1e-8);
      if (observation(i) > 10) { observation(i) = 10.0; }
      else if (observation(i) < -10) { observation(i) = -10.0; }
    }

    /// forward the actor network
    torch::NoGradGuard no_grad;
    std::vector<torch::jit::IValue> obsIn;
    auto obsTensor = eigenVectorToTorchTensor(observation);
    obsIn.push_back(obsTensor);
    Eigen::VectorXf action;

    if (recurrentFlag)
    {
      if (firstStep) {
        firstStep = false;
      } else {
        obsIn.push_back(hidden);
      }
      auto actorOut = actor->forward(obsIn);
      action = torchTensorToEigenVector(actorOut.toTuple()->elements()[0].toTensor());
      hidden = actorOut.toTuple()->elements()[1];
    }
    else
    {
      action = torchTensorToEigenVector(actor->forward(obsIn).toTensor());
    }

    /// simulate environment with action
    env.step(action);
    std::this_thread::sleep_for(std::chrono::microseconds(sleep_time));
  }
  if (test_cfg["test_logger"]["enable"].As<bool>()) { ofs.close(); }
}

Eigen::VectorXf stringToEigenVector(const std::string &str) {
  std::stringstream ss(str);
  std::string token;
  Eigen::VectorXf vec;
  while (std::getline(ss, token, ',')) {
    vec.conservativeResize(vec.size() + 1);
    vec(vec.size() - 1) = std::stof(token);
  }
  return vec;
}

std::string yamlFileToString(const std::string &cfgName,
                             const std::string &path) {
  std::ifstream myfile (path);
  std::string config_str, line;
  bool escape = false;

  while (std::getline(myfile, line)) {
    if(line == cfgName + ":") {
      escape = true;
      while (std::getline(myfile, line)) {
        if(line.substr(0, 2) == "  ")
          config_str += line.substr(2) + "\n";
        else if (line[0] == '#')
          continue;
        else
          break;
      }
    }
    if(escape)
      break;
  }
  config_str.pop_back();
  return config_str;
}

torch::Tensor eigenVectorToTorchTensor(const Eigen::VectorXf &e) {
  auto t = torch::empty({1, e.size()});
  Eigen::Map<Eigen::VectorXf> ef(t.data_ptr<float>(), t.size(1), t.size(0));
  ef = e.cast<float>();
  t.requires_grad_(false);
  return t;
}

Eigen::VectorXf torchTensorToEigenVector(const torch::Tensor &t) {
  if (t.ndimension() == 1) {
    auto tt = t.unsqueeze(0);
    Eigen::Map<Eigen::VectorXf> e(tt.data_ptr<float>(), tt.size(1), tt.size(0));
    return e;
  }
  Eigen::Map<Eigen::VectorXf> e(t.data_ptr<float>(), t.size(1), t.size(0));
  return e;
}

void generateCommandFromJoystick (
    Eigen::Vector3f &command,
    Joystick &joystick,
    JoystickEvent &event,
    std::function<void()> &reset)
{
  if (joystick.sample(&event)) {
    if (event.isAxis()) {
      if ((int)event.number == 1) {
        command[0] = - joystickLimits::commandLimits[0] * (float)event.value / JoystickEvent::MAX_AXES_VALUE;
      } else if ((int)event.number == 0) {
        command[1] = - joystickLimits::commandLimits[1] * (float)event.value / JoystickEvent::MAX_AXES_VALUE;
      } else if ((int)event.number == 3) {
        command[2] = - joystickLimits::commandLimits[2] * (float)event.value / JoystickEvent::MAX_AXES_VALUE;
      } else if ((int)event.number == 2) {
        auto val = ((float)event.value / JoystickEvent::MAX_AXES_VALUE + 1.f) / 2.f;
        joystickLimits::commandLimits = joystickLimits::normalLimits + val * (
            joystickLimits::boostLimits - joystickLimits::normalLimits);
      }
    } else if (event.isButton()) {
      if ((int)event.number == 3) {
        reset();
      }
    }
  }
}