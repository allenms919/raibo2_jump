## raisim-gym-raibo2

Reinforcement learning framework to train a network controlling Raibo2.

### How to use this repo
There is nothing to compile here. This only provides a header file for an environment definition. Read the instruction of raisimGym. 

### Dependencies
- raisimgym (https://github.com/raisimTech/raisimLib)

If you want to configure cmake path to find above libraries,
you can append CMAKE_PREFIX_PATH in `CMakeLists.txt`
with
```
list(APPEND CMAKE_PREFIX_PATH "/your/path/to/raisimLib/raisim_build")
```

### Run

1. Compile raisimgym: ```python setup develop```
2. run runner.py of the task: ```python raisimGymTorch/env/envs/rsg_raibot/train/runner.py```

### Test policy
#### [REMARK] Currently, joystick interface is not implemented for the python tester. Instead, you can utilize the cpp-tester described below.
1. Compile raisimgym: ```python setup develop```
2. run tester.py of the task with policy: ``` python raisimGymTorch/env/envs/rsg_raibot/train/runner.py -m test -w data/PATH/TO/YOUR/full_XXX.pt```

### Retrain policy

1. run runner.py of the task with policy: ``` python raisimGymTorch/env/envs/rsg_raibot/train/runner.py -m retrain -w data/PATH/TO/YOUR/full_XXX.pt```

### Debugging
1. Compile raisimgym with debug symbols: ```python setup develop --Debug```. This compiles <YOUR_APP_NAME>_debug_app
2. Run it with Valgrind. I strongly recommend using Clion for 

### (Optional) cpp-tester
Optional cpp-tester using libtorch jit engine is available with the following additional dependencies.
- libtorch (https://pytorch.org/)

If you want to configure cmake path, you can append CMAKE_PREFIX_PATH in `CMakeLists.txt` with
```
list(APPEND CMAKE_PREFIX_PATH "/your/path/to/libtorch")
```

1. To enable the cpp-tester, load cmake with argument `-DENABLE_CPP_TESTER=ON`
2. Compile the target policy as a torch jit script: ```python raisimGymTorch/env/envs/rsg_raibot/train/runner.py -m test -j 1 -w data/roughTerrain/FOLDER_NAME/policy_XXX```
3. Configure the path to the policy in `raisimGymTorch/env/envs/rsg_raibot/app/app_cfg.yaml` > ```tester``` > ```network_dir```. You can further configure various test settings here. 
4. run ```rsg_raibot_tester_app```

### Third party libraries
This repo includes the following third party libraries.
- pybind11 (https://github.com/pybind/pybind11)
- joystick++ (https://github.com/drewnoakes/joystick) (for cpp-tester only)


