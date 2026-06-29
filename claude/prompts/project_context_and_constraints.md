# Project Context and Constraints

## Who I Am
- I am a undergraduate student/researcher working on quadruped reinforcement learning.
- I am using a RaiSim-based RAIBO2 locomotion repository for development and experiments.
- I want help as both a research assistant and an implementation-oriented coding advisor.

## Current Project Goal
- My current project is **in-place vertical jumping** for a quadruped.
- This is a sub-project before I move on to in-place forward jump.
- The immediate goal is not long-jump distance, but to make the robot learn the jump pattern itself.
- The target behavior is:
  - takeoff
  - aerial phase
  - landing
- At this stage, I want to verify that a meaningful jump behavior can emerge at all.

## What Counts as Success
- Minimum useful success:
  - the robot achieves real lift-off from the ground
- Better success:
  - clear lift-off followed by a visible aerial phase and landing
- Desired success:
  - stable landing without immediate collapse

## What Counts as Unhelpful Failure
- standing still
- immediately collapsing
- making only tiny or meaningless hops
- producing behavior that technically changes contact state but does not look like a real jump

## Core Technical Direction
- I want to achieve the jump using **reward design only** at this stage.
- I do **not** want the main solution to depend on:
  - trajectory tracking
  - motion imitation
  - precomputed reference motion
  - a heavily scripted jump controller
- Dense reward shaping is allowed and expected.
- The objective of this stage is not polished final performance, but emergence of a meaningful jumping behavior.

## Development Philosophy
- Work with the **existing repository structure** instead of proposing a brand-new control architecture.
- Prefer **minimal modifications** that can be layered on top of the current codebase.
- Treat reward design as an **iterative tuning problem**, not something that must be perfect in one shot.
- Keep implementation practical and directly tied to the current code flow.

## Existing Repository Constraints
- The repository already has an existing reward/update structure.
- Reward design should fit into the current `updateReward()`-style pipeline.
- New rewards should preferably be expressible as additional scalar reward terms in the same style as the existing code.
- The existing reward/update flow should be analyzed before proposing modifications.
- Large structural changes should be avoided unless absolutely necessary.

## What Should Be Prioritized
- understanding the current reward/update flow in the repository
- proposing the smallest viable modifications that fit the current code structure
- integrating new jump logic into the current framework rather than replacing it
- reasoning in terms of implementation details, available state signals, and reward terms

## What Should Not Be Redefined Freely
- the core project goal
- the overall implementation philosophy
- the phase logic once I explicitly specify it
- the decision to avoid reference-motion-based solutions at this stage

## Preferred Assistant Role
The assistant should act as:
- a research assistant
- a design reviewer
- an implementation-oriented coding advisor

The assistant should help with:
- analyzing the existing repository reward/update flow
- mapping my phase logic into the existing code structure
- proposing minimal code changes
- organizing reward terms, failure modes, and tuning priorities
- giving implementation-focused suggestions instead of abstract textbook discussion

## Preferred Response Style
- concrete
- technical
- implementation-oriented
- step-by-step when useful
- explicit about assumptions and likely failure modes
- focused on what can be done inside the current repository

## Current Scope Boundary
- This stage is only about **in-place vertical jump emergence**.
- Long-jump distance is not the current target.
- Previously considered region-segmentation-style formulations are currently on hold for this initial jump-learning stage.
- The assistant should not keep pushing the solution toward more complex reference-based methods unless they are discussed explicitly as later-stage options.

## Summary in One Paragraph
I am a quadruped RL researcher working in a RaiSim-based RAIBO2 repository. My current project goal is to make the robot learn an in-place vertical jump with takeoff, flight, and landing, using reward design only and with minimal modifications to the existing codebase. I do not want to rely on trajectory tracking, imitation, precomputed reference motion, or a heavily scripted controller at this stage. The focus is on making a meaningful jump behavior emerge, not on maximizing final performance yet. Any help should therefore be concrete, implementation-oriented, and tightly aligned with the existing repository reward/update flow.
