# Reward Curriculum & Coefficients — How They Are Calculated

## Source files
- `raisimGymTorch/env/Reward.hpp` — `RewardElement`, `RewardCurriculumElement`, `Reward` class
- `raisimGymTorch/env/envs/rsg_raibot/gym/Curriculum.hpp` — `CurriculumElement`, `Curriculum` class
- `raisimGymTorch/env/envs/rsg_raibot/trainManager.hpp` — `curriculumUpdate()`, `updateReward()`
- `raisimGymTorch/env/envs/rsg_raibot/cfg.yaml` — `curriculum:` and `reward:` sections

---

## 1. cfg.yaml format

### Curriculum factors
```yaml
curriculum:
  terrain:    [start, initial_factor, pow]
  correction: [0, 0.1, 0.993]
  noise:      [0, 1.0, 0.0 ]
```
Three values map to `CurriculumElement` fields:
- `start`  — iteration index after which updates begin
- `factor` — initial value of the curriculum factor
- `pow`    — exponent applied each iteration

### Reward coefficients
```yaml
reward:
  ph0_prep_orientation: 1.0 >> 2.0   # startCoefficient >> endCoefficient
  basic_joint_torque:  -0.0 >> -1.0
  done_success:         1e-4          # fixed coefficient (no curriculum)
```
- Single value → fixed coefficient, no curriculum interpolation.
- `start >> end` → curriculum-driven interpolation between the two values.

---

## 2. Initialization (`Reward::initializeFromConfigurationFile`)

```cpp
// Reward.hpp:52
rewards_[name].coefficient = rewardCurriculums_[name].startCoefficient;
```

At startup, every reward coefficient is set to **`startCoefficient`** (the left-hand value of `>>`).  
It is NOT set to 0.

---

## 3. Curriculum factor update (`Curriculum::update`)

Called once per PPO update via `env.curriculum_callback()` → `curriculums_.update()`.

```cpp
// Curriculum.hpp:48-54
void update() {
    ++iteration_;
    for (auto& [name, curriculum]: curriculums_) {
        if (iteration_ > curriculum.start)
            curriculum.factor = std::pow(curriculum.factor, curriculum.pow);
    }
}
```

**Formula: `factor = factor ^ pow`**

Because `factor ∈ (0, 1)` and `pow ∈ (0, 1)`, the result satisfies `factor < factor^pow < 1`.  
The factor **increases monotonically toward 1.0** each iteration.

Example — `correction: [0, 0.1, 0.993]`:
| iteration | factor |
|-----------|--------|
| 0 (init)  | 0.1    |
| 1         | 0.1^0.993 ≈ 0.107 |
| 100       | ≈ 0.47 |
| 440       | ≈ 0.90 |
| ∞         | → 1.0  |

Special case — `noise: [0, 1.0, 0.0]`: `pow = 0`, so `factor = 1.0^0 = 1.0` always. Noise is at full strength from the start.

---

## 4. Reward coefficient interpolation (`Reward::applyCurriculum`)

Called each iteration inside `trainManager::curriculumUpdate()` after the factor is updated.

```cpp
// Reward.hpp:84-87
rewards_[name].coefficient =
    factor * (endCoefficient - startCoefficient) + startCoefficient;
```

**Formula: `coefficient = factor * (end - start) + start`**

This is linear interpolation: factor=0 → start, factor=1 → end.  
Since factor starts at a non-zero initial value (e.g. 0.1), the coefficient **never actually passes through `startCoefficient` again** after the first update — it jumps immediately to `initial_factor * (end - start) + start`.

Example — `ph0_prep_orientation: 1.0 >> 2.0` with correction factor:
| time      | factor | coefficient |
|-----------|--------|-------------|
| init      | 0.1    | **1.0** (hardcoded at init, before any update) |
| iter 1    | 0.107  | 1.107 |
| iter 440  | 0.90   | 1.90  |
| converged | 1.0    | **2.0** |

Example — `basic_joint_torque: -0.0 >> -1.0`:
| time      | factor | coefficient |
|-----------|--------|-------------|
| init      | 0.1    | **0.0**  |
| iter 1    | 0.107  | -0.107   |
| converged | 1.0    | **-1.0** |

---

## 5. End-to-end call chain (per PPO update)

```
runner.py: env.curriculum_callback()
  → Environment::curriculumUpdate()
      → Curriculum::update()              // factor = factor^pow (→ 1.0)
      → trainManager::curriculumUpdate()  // for each reward with >>:
          → Reward::applyCurriculum(name, factor)
              // coefficient = factor*(end-start)+start
```

---

## 6. How `record()` uses the coefficient

```cpp
// Reward.hpp:69
rewards_[name].reward += reward * rewards_[name].coefficient;
```

Each step, the raw reward signal is **multiplied by the current coefficient** before being summed into the total reward. Curriculum thus scales the contribution of each reward term over training.

---

## Summary

| What | Formula | Converges to |
|---|---|---|
| Curriculum factor | `factor = factor ^ pow` | 1.0 |
| Reward coefficient | `factor * (end - start) + start` | `endCoefficient` |
| Coefficient at init | `startCoefficient` (hardcoded) | — |

---
