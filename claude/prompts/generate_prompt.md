# Task: Generate CLAUDE.md and summary.md for the Raibo2 Jump Training Repo

## Your Job
Read the files listed below and produce two output files:
1. `CLAUDE.md` — repo-level context file that any new Claude Code session should read first
2. `claude/summary.md` — chronological log of what was done each day

Do NOT modify any existing source files. Only create/overwrite these two files.

---

## Step 1: Read These Files (in order)

Read every file listed below before writing anything. If a file is missing, note it and continue.

### Primary context
- `project_context_and_constraints.md`
- `reward_structure.md`

### Architecture files (read to understand structure, not to summarize line-by-line)
- `Environment.hpp`
- `trainManager.hpp`
- `raibotController.hpp`
- `cfg.yaml`
- `runner.py`
- `train/model.py`
- `train/debug.py`

### Daily prompts (read all files under this directory, sorted by date)
- `claude/prompts/` — every subdirectory and .md file inside

### Daily summaries (read all files under this directory, sorted by date)
- `claude/summaries/` — every .md file inside, sorted by date

---

## Step 2: Write CLAUDE.md

Write `CLAUDE.md` to the repo root. It must contain exactly these sections:

### 2-1. Preamble
A one-paragraph description of what this repo is:
who the researcher is, what robot, what task, what framework (RaiSim + PPO), what the current sub-goal is.

### 2-2. Read These First
Tell any new Claude session to read these two files before doing anything:
- `claude/summary.md`
- `reward_structure.md`

### 2-3. Repo Architecture
A concise description of the key files and their roles. Use a table:

| File | Role |
|---|---|
| ... | ... |

Include: `runner.py`, `Environment.hpp`, `raibotController.hpp`, `trainManager.hpp`, `cfg.yaml`, `train/model.py`, `train/debug.py`

### 2-4. Build Command
Exact build commands, copy from `project_context_and_constraints.md` or confirm from repo. Do NOT paraphrase — these must be exact.

### 2-5. Observation and Action Space
- Actor observation (49-dim): list each group with dimension
- Critic additional observations
- Action space: what 12 outputs mean, scaling formula

### 2-6. Reward Structure Summary
2–3 sentences on the overall reward kernel (plain summation, per-step, signed).
Then refer the reader to `reward_structure.md` for full detail.
Do NOT copy the full reward table here — keep this section short.

### 2-7. Curriculum System
Explain the curriculum scalar system (how factor decays, how `start >> end` interpolation works).
Keep to 5–8 lines.

### 2-8. FSM Overview
List the current phases (0–3), their names, transition conditions, and which reward terms are active per phase.
Use a table or bullet list.

### 2-9. Key Constraints (Do Not Violate)
A bulleted list of things Claude Code must NOT do without explicit instruction. Derive these from `project_context_and_constraints.md`. Examples:
- Do not add trajectory tracking or motion imitation
- Do not restructure the FSM without strong justification
- Do not modify `runner.py` or `model.py` unless explicitly asked
- Always accompany C++ reward changes with corresponding `cfg.yaml` entries

### 2-10. Naming Conventions
Reward term naming pattern: `ph{N}_{phase_name}_{description}`.
Where new reward terms must appear (both `.hpp` and `cfg.yaml`).

### 2-11. Workflow
Describe the researcher's workflow:
- This Claude chat session = discussion and design only
- Local Claude Code session = implementation
- When a concrete idea is ready, it becomes a `.md` prompt file in `claude/prompts/MMDD/`
- After implementation, result is recorded in `claude/summary.md`

---

## Step 3: Write claude/summary.md

Write `claude/summary.md`. It replaces the per-day files in `claude/summaries/` and `claude/prompts/` as the single running log.

### Format

```
# Raibo2 Jump Training — Running Summary

## [Date] — [One-line description of the session's main theme]

### What was attempted
[1–3 sentences]

### What was changed
- File: specific change (reward term added/modified, bug fixed, etc.)
- ...

### Outcome
[1–3 sentences: did it work, what did training show, any wandb observations]

### Open issues from this session
- ...

---
```

### Rules
- One entry per date found in `claude/summaries/` and `claude/prompts/`
- Entries in chronological order (oldest first)
- Do NOT duplicate information across entries — if something was decided on day N and unchanged since, mention it once
- If a prompt and its summary cover the same event, merge them into one entry
- Keep each entry concise: the goal is fast scanning, not complete reproduction
- For open issues that were later resolved, note the resolution date inline: `(resolved MMDD)`

---

## Step 4: Verify

After writing both files, confirm:
- [ ] `CLAUDE.md` exists at repo root
- [ ] `claude/summary.md` exists
- [ ] No existing source files were modified
- [ ] Build commands in CLAUDE.md are verbatim (not paraphrased)
- [ ] summary.md entries are in chronological order with no duplicate content