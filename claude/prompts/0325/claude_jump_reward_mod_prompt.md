# Claude Prompt — Jump Reward / Curriculum Modification Instructions

Apply the following changes to the jump-task code and config while preserving the existing repository style and structure as much as possible.

## Goal
This is an **initial testing** setup for vertical jump learning. Prioritize emergence of the jump behavior over early regularization. Keep the repo's existing curriculum style (`0.0 >> ...`, `updateCurriculum`, existing reward/config conventions) wherever possible.

---

## 1) Episode length
- Set **max_time** to **5.0 seconds**.

---

## 2) Time penalty change
Modify `prep_time_penalty` behavior.

### Current issue
`prep_time_penalty` currently uses `phaseTimer` directly, which penalizes all elapsed time in the phase. This pushes the policy to rush the transition too aggressively.

### Required change
For **phase 0** and **phase 1**, change the time penalty so that:
- it gives **no penalty** until a **hardcoded threshold** for that phase is exceeded,
- and after that, it increases **proportionally to the exceeded amount**.

### Intended form
Use something like:

```cpp
double excess = std::max(0.0, phaseTimer_ - threshold);
rewards_->record("prep_time_penalty", excess);
```

Notes:
- Use **hardcoded thresholds per phase**.
- Apply this thresholded form for **phase 0** and **phase 1** separately.
- Do **not** curriculumize `prep_time_penalty`.
- Keep the reward/item naming consistent with the current repo style.

---

## 3) Rewards that must NOT use curriculum
The following reward terms should remain **fixed (non-curriculum)** in `cfg.yaml`:

- `push_vertical_velocity_reward`
- `flight_absolute_height_reward`
- `landing_max_height_task_reward`
- `landing_stable_contact_reward`
- `prep_time_penalty`

Do **not** convert these to `>>` form.

---

## 4) Rewards to comment out entirely (keep form, but disable for now)
For the following reward terms:
- keep their implementation shape intact,
- but **comment out the reward term and coefficient** for this initial test setup.

Targets:
- `prep_base_angular_velocity_penalty`
- `prep_base_linear_velocity_penalty`
- `push_joint_limit_penalty`
- `push_action_smoothness_penalty`
- `flight_action_rate_penalty`
- `landing_joint_limit_penalty`

Meaning:
- Comment them out in the relevant code/config locations instead of deleting them.
- Preserve readability so they can be easily re-enabled later.

---

## 5) Curriculumize all remaining jump rewards
For **all other jump-related reward terms** not listed in sections 3 and 4:
- convert them to curriculum-based coefficients using the repo's existing convention,
- i.e. use `start >> end` form in `cfg.yaml`,
- and wire them into the repo's normal curriculum update flow.

### Important
- Follow the **existing repo style** for curriculum.
- Add the necessary handling in **`updateCurriculum`** / curriculum update logic.
- Reflect the curriculum form in **`cfg.yaml`** using `>>`.
- Do not invent a brand-new curriculum mechanism if the repo already has a standard pattern.

---

## 6) Keep repository style
Please preserve the current codebase conventions:
- existing reward naming style,
- existing `cfg.yaml` organization,
- existing curriculum application style,
- minimal invasive edits,
- comment out rather than delete where requested.

---

## 7) Deliverables
Please make the actual code/config modifications and clearly summarize:
1. which files were changed,
2. what thresholds were hardcoded for phase 0 / phase 1 time penalties,
3. which rewards remained fixed,
4. which rewards were commented out,
5. which rewards were converted to curriculum.

