# jump_reward_modify_3.md

Please make the following additional modifications to the jump reward design.

## Requested changes

### 1. Add left-right symmetry reward in Phase 3
Please add a **left-right symmetry** reward term for **Phase 3 (landing / stabilization)**.

- Reuse the existing symmetry logic / style already used in other phases if possible.
- Keep repository style consistent.
- The new term should be named consistently with the current jump reward naming scheme, for example:
  - `landing_left_right_symmetry`
or the closest naming style already used in the codebase.

### 2. Apply curriculum to the new Phase 3 symmetry term
This new **Phase 3 left-right symmetry reward** should be included in the curriculum system.

Please implement it in the same style as the rest of the repository:
- add the reward term in code
- add coefficient handling in the existing reward config style
- wire it into the current curriculum flow / update logic
- use `>>` style in `cfg.yaml`

### 3. Make landing_stable_contact_reward a curriculum term
Currently `landing_stable_contact_reward` is not curriculum-scaled.
Please change it so that it **does use curriculum**.

Requirements:
- preserve the current term semantics
- only change its coefficient handling so that it becomes curriculum-based
- integrate it into the existing curriculum/update mechanism
- represent it in `cfg.yaml` using the repository’s `start >> end` style

---

## Intent

The purpose of these changes is:

- In Phase 3, encourage not only stable landing but also **left-right symmetric post-landing posture**
- Gradually strengthen the symmetry/stable-contact preference during training, instead of enforcing it fully from the very beginning

This is intended to support early exploration while still improving landing quality later.

---

## Implementation guidance

Please preserve the current repository style as much as possible:

- do not redesign the reward framework
- use the existing jump reward registration style
- use the current curriculum update path
- keep naming and structure consistent with the codebase

---

## Deliverables

After modifying the code/config, please summarize:

1. the exact new Phase 3 symmetry reward term name
2. how it was added to the code
3. how its curriculum coefficient was configured
4. how `landing_stable_contact_reward` was changed into a curriculum term
5. any small implementation assumptions you made
