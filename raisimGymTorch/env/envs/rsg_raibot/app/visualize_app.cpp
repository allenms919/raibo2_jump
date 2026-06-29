// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#include "raisim/World.hpp"
#include "raisim/RaisimServer.hpp"

#include "../robot/inverseKinematics.hpp"
#include "../robot/footTrajectoryGenerator.hpp"

int main(int argc, char *argv[]) {

  auto binaryPath = raisim::Path::setFromArgv(argv[0]);

  double simulation_dt = 0.001;

  raisim::World world;
  world.setTimeStep(simulation_dt);
  world.addGround();

  std::string resourceDir = binaryPath.getDirectory().getString() + "/../../../rsc";
  auto robot = world.addArticulatedSystem(resourceDir + "/raibo2/urdf/raibo2.urdf");
  robot->setName("robot");
  robot->setControlMode(raisim::ControlMode::PD_PLUS_FEEDFORWARD_TORQUE);

  raisim::RaisimServer server(&world);
  server.launchServer();
  server.focusOn(robot);

  Eigen::VectorXd gc_init(robot->getGeneralizedCoordinateDim());
  gc_init << 0, 0, 0.55, 1, 0.0, 0.0, 0.0,
    0.0, 0.559836, -1.119672, -0.0, 0.559836, -1.119672, 0.0, 0.559836, -1.119672, -0.0, 0.559836, -1.119672;
  robot->setGeneralizedCoordinate(gc_init);
  
  Eigen::VectorXd jointPGain(robot->getDOF());
  Eigen::VectorXd jointDGain(robot->getDOF());
  int nJoints = 12;
  jointPGain.tail(nJoints).setConstant(200.0);
  jointDGain.tail(nJoints).setConstant(0.5);
  robot->setPdGains(jointPGain, jointDGain);

  Eigen::VectorXd PTarget(robot->getGeneralizedCoordinateDim());
  Eigen::VectorXd DTarget(robot->getDOF());
  PTarget.tail(nJoints) = gc_init.tail(nJoints);
  DTarget.tail(nJoints).setConstant(0.0);
  robot->setPdTarget(PTarget, DTarget);

  std::vector<Eigen::Vector3d> footNominalFramePos;
  footNominalFramePos.emplace_back(0.0, robot::raibo2::HIP_LENGTH*0.5, -0.45);
  footNominalFramePos.emplace_back(0.0, -robot::raibo2::HIP_LENGTH*0.5, -0.45);
  footNominalFramePos.emplace_back(0.0, robot::raibo2::HIP_LENGTH*0.5, -0.45);
  footNominalFramePos.emplace_back(0.0, -robot::raibo2::HIP_LENGTH*0.5, -0.45);
  robot::raibo2::Kinematics kinematics;
  kinematics.create(robot::raibo2::FrameType::NOMINAL_FOOT_FRAME, footNominalFramePos);

  Eigen::VectorXd targetFootPos(12);
  targetFootPos.setZero();
  Eigen::VectorXd gc(robot->getGeneralizedCoordinateDim());
  gc = gc_init;
  Eigen::VectorXd joints(12);
  joints.setZero();

  std::vector<robot::raibo2::FootTrajectoryGenerator> footTrajGen;
  footTrajGen.resize(4);
  double freq = 1.25;
  double dPhase[4] = {0.0, M_PI, M_PI, 0.0}; // trot
  for (int i = 0; i < 4; ++i) {
    footTrajGen[i].create(freq);
    footTrajGen[i].set(0.2, 0.2, dPhase[i], 0.0, 0.0);
  }

  double maxTime = 10000.0;
  while (world.getWorldTime() < maxTime)
  {
    for (int i = 0; i < 4; ++i) {
      footTrajGen[i].get(world.getWorldTime(), targetFootPos.segment(3*i, 3));
    }
    kinematics.inverse(targetFootPos, joints);
    gc.tail(12) = joints;
    robot->setState(gc, Eigen::VectorXd::Zero(robot->getDOF()));

    server.lockVisualizationServerMutex();
    world.integrate();
    server.unlockVisualizationServerMutex();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return 0;
}