//----------------------------//
// This file is part of RaiSim//
// Copyright 2020, RaiSim Tech//
//----------------------------//

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/eigen.h>
#include "Environment.hpp"
#include "VectorizedEnvironment.hpp"

namespace py = pybind11;
using namespace raisim;
int THREAD_COUNT = 1;

#ifndef ENVIRONMENT_NAME
  #define ENVIRONMENT_NAME RaisimGymEnv
#endif

PYBIND11_MODULE(RAISIMGYM_TORCH_ENV_NAME, m) {
  py::class_<VectorizedEnvironment<ENVIRONMENT>>(m, RSG_MAKE_STR(ENVIRONMENT_NAME))
    .def(py::init<std::string, std::string>(), py::arg("resourceDir"), py::arg("cfg"))
    .def("init", &VectorizedEnvironment<ENVIRONMENT>::init)
    .def("reset", &VectorizedEnvironment<ENVIRONMENT>::reset)
    .def("observe", &VectorizedEnvironment<ENVIRONMENT>::observe)
    .def("step", &VectorizedEnvironment<ENVIRONMENT>::step)
    .def("setSeed", &VectorizedEnvironment<ENVIRONMENT>::setSeed)
    .def("rewardInfo", &VectorizedEnvironment<ENVIRONMENT>::getRewardInfo)
    .def("phaseInfo",  &VectorizedEnvironment<ENVIRONMENT>::getPhaseInfo)  // [DEBUG] per-env jump phase
    .def("close", &VectorizedEnvironment<ENVIRONMENT>::close)
    .def("isTerminalState", &VectorizedEnvironment<ENVIRONMENT>::isTerminalState)
    .def("setSimulationTimeStep", &VectorizedEnvironment<ENVIRONMENT>::setSimulationTimeStep)
    .def("setControlTimeStep", &VectorizedEnvironment<ENVIRONMENT>::setControlTimeStep)
    .def("getObDim", &VectorizedEnvironment<ENVIRONMENT>::getObDim)
    .def("getActionDim", &VectorizedEnvironment<ENVIRONMENT>::getActionDim)
    .def("getNumOfEnvs", &VectorizedEnvironment<ENVIRONMENT>::getNumOfEnvs)
    .def("turnOnVisualization", &VectorizedEnvironment<ENVIRONMENT>::turnOnVisualization)
    .def("turnOffVisualization", &VectorizedEnvironment<ENVIRONMENT>::turnOffVisualization)
    .def("stopRecordingVideo", &VectorizedEnvironment<ENVIRONMENT>::stopRecordingVideo)
    .def("startRecordingVideo", &VectorizedEnvironment<ENVIRONMENT>::startRecordingVideo)
    .def("curriculumUpdate", &VectorizedEnvironment<ENVIRONMENT>::curriculumUpdate)
    .def("getObStatistics", &VectorizedEnvironment<ENVIRONMENT>::getObStatistics)
    .def("setObStatistics", &VectorizedEnvironment<ENVIRONMENT>::setObStatistics)
    .def(py::pickle(
        [](const VectorizedEnvironment<ENVIRONMENT> &p) { // __getstate__ --> Pickling to Python
            /* Return a tuple that fully encodes the state of the object */
            return py::make_tuple(p.getResourceDir(), p.getCfgString());
        },
        [](py::tuple t) { // __setstate__ - Pickling from Python
            if (t.size() != 2) {
              throw std::runtime_error("Invalid state!");
            }

            /* Create a new C++ instance */
            VectorizedEnvironment<ENVIRONMENT> p(t[0].cast<std::string>(), t[1].cast<std::string>());

            return p;
        }
    ))
    .def("setCurriculumFactor", &VectorizedEnvironment<ENVIRONMENT>::setCurriculumFactor)
    .def("getAsymObsDim", &VectorizedEnvironment<ENVIRONMENT>::getAsymObsDim)
    .def("getValueObStatistics", &VectorizedEnvironment<ENVIRONMENT>::getValueObStatistics)
    .def("setValueObStatistics", &VectorizedEnvironment<ENVIRONMENT>::setValueObStatistics)
    .def("getCurriculumStats", &VectorizedEnvironment<ENVIRONMENT>::getCurriculumStats) // [DEBUG]
    .def("clearCurriculumBuffers",  &VectorizedEnvironment<ENVIRONMENT>::clearCurriculumBuffers)
    .def("advanceCurriculumLimits", &VectorizedEnvironment<ENVIRONMENT>::advanceCurriculumLimits)
    .def("setCurriculumLimits",     &VectorizedEnvironment<ENVIRONMENT>::setCurriculumLimits)
    .def("getJointStats",           &VectorizedEnvironment<ENVIRONMENT>::getJointStats)
    .def("getPerJointStats",        &VectorizedEnvironment<ENVIRONMENT>::getPerJointStats)
    .def("getPerJointStatsSigned",  &VectorizedEnvironment<ENVIRONMENT>::getPerJointStatsSigned)
    .def("getSubstepPerJointStatsSigned", &VectorizedEnvironment<ENVIRONMENT>::getSubstepPerJointStatsSigned)
    .def("getBodyState",            &VectorizedEnvironment<ENVIRONMENT>::getBodyState)
    .def("getJointAngles",          &VectorizedEnvironment<ENVIRONMENT>::getJointAngles)
    .def("getLastJointAngles",      &VectorizedEnvironment<ENVIRONMENT>::getLastJointAngles)
    .def("getVzRequired",           &VectorizedEnvironment<ENVIRONMENT>::getVzRequired)
    .def("getMotorEmf",             &VectorizedEnvironment<ENVIRONMENT>::getMotorEmf)
    .def("setFixedCommand",         &VectorizedEnvironment<ENVIRONMENT>::setFixedCommand)
    .def("setForcedStartPhase",     &VectorizedEnvironment<ENVIRONMENT>::setForcedStartPhase)
    .def("getJumpDoneReason",          &VectorizedEnvironment<ENVIRONMENT>::getJumpDoneReason)
    .def("getJumpPhase",               &VectorizedEnvironment<ENVIRONMENT>::getJumpPhase)
    .def("getContactDebugInfo",        &VectorizedEnvironment<ENVIRONMENT>::getContactDebugInfo)
    .def("getLastTerminalBodyName",    &VectorizedEnvironment<ENVIRONMENT>::getLastTerminalBodyName)
    .def("getLastJumpPhase",           &VectorizedEnvironment<ENVIRONMENT>::getLastJumpPhase)
    .def("getLastJointStats",          &VectorizedEnvironment<ENVIRONMENT>::getLastJointStats)
    .def("getLastPerJointStats",       &VectorizedEnvironment<ENVIRONMENT>::getLastPerJointStats)
    .def("getLastPerJointStatsSigned", &VectorizedEnvironment<ENVIRONMENT>::getLastPerJointStatsSigned)
    .def("getLastSubstepPerJointStatsSigned", &VectorizedEnvironment<ENVIRONMENT>::getLastSubstepPerJointStatsSigned)
    .def("getLastBodyState",           &VectorizedEnvironment<ENVIRONMENT>::getLastBodyState)
    .def("getLastContactDebugInfo",    &VectorizedEnvironment<ENVIRONMENT>::getLastContactDebugInfo)
    .def("setAutoReset",               &VectorizedEnvironment<ENVIRONMENT>::setAutoReset)               // [TEST]
    .def("setDisableSuccessTerminal",  &VectorizedEnvironment<ENVIRONMENT>::setDisableSuccessTerminal)  // [TEST]
    .def("setDisableAutoJumpCommand",  &VectorizedEnvironment<ENVIRONMENT>::setDisableAutoJumpCommand)  // [TEST]
    .def("getLiveJumpDoneReason",      &VectorizedEnvironment<ENVIRONMENT>::getLiveJumpDoneReason)      // [TEST]
    .def("forceJumpPhase",             &VectorizedEnvironment<ENVIRONMENT>::forceJumpPhase)             // [TEST]
    .def("setCommandLive",             &VectorizedEnvironment<ENVIRONMENT>::setCommandLive);             // [TEST]

  py::class_<NormalSampler>(m, "NormalSampler")
    .def(py::init<int>(), py::arg("dim"))
    .def("seed", &NormalSampler::seed)
    .def("sample", &NormalSampler::sample);
}
