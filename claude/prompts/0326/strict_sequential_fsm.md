# Claude Prompt — Enforce Strict Sequential Jump FSM

Please modify the jump phase finite-state machine so that the jump phases can **only** progress in the strict order:

`0 -> 1 -> 2 -> 3`

No phase may ever be skipped. In particular:

- **Disallow `1 -> 3`**
- Disallow any other skipped transition such as `0 -> 2`, `0 -> 3`, or `2 -> anything except 3`
- Keep the FSM **forward-only**
- Keep the existing runtime safety idea that phases never decrease

## Required behavior

1. **Phase transitions must only be to the immediate next phase**
   - `0` may only advance to `1`
   - `1` may only advance to `2`
   - `2` may only advance to `3`
   - `3` is terminal-like and must not transition to another phase

2. **Remove the current fallback path from phase 1 to phase 3**
   - The current logic allows `1 -> 3` when takeoff does not happen within 2.0 s
   - This must be removed so that phase 3 always means a real landing phase that came after phase 2

3. **Keep the semantic meaning of each phase clean**
   - `0`: prep
   - `1`: push
   - `2`: flight
   - `3`: landing

   After this change, `phase 3` should never be used as a generic fallback state or timeout state.

## Important note

If phase 1 takes too long and takeoff never happens, do **not** jump directly to phase 3.  
Keep the FSM sequential only.

For this task, focus only on enforcing the strict sequential FSM and removing skipped transitions. Do not reintroduce alternate fallback transitions.

## Deliverable

Please update the relevant jump-phase logic accordingly and briefly explain what changed.
