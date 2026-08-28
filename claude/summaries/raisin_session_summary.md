# Raisin deployment setup — session summary (2026-07-30/31)

Standalone side-track from jump training: setting up RAISIN (Raion Robotics' proprietary
build/deployment system, `github.com/raionrobotics/raisin_master`) to eventually port the
raibo2 jump policy toward real-hardware deployment. Separate repo/workspace from
`raisim-gym-raibo2-main` — lives at `~/allen/raisim/raisin_master`.

**Note:** RAISIN's LICENSE restricts use to "products and projects developed by or for Raion
Robotics Inc." — worth confirming this covers RAILab's raibo2 use before going further, if not
already cleared.

---

## Completed today

1. **Cloned and installed the RAISIN CLI** at `~/allen/raisim/raisin_master`
   (`./raisin --install`) — created a dedicated tool venv at `~/.venvs/raisin_master` (kept
   separate from the `.railab` training venv on purpose, to avoid dependency conflicts; `.railab`
   is reserved for later use via `--raisin-py-exec` when/if building raisin Python bindings).

2. **Credentials sorted out** — two independent auth mechanisms, easy to conflate:
   - **Raisim activation key** (`$HOME/.raisim/activation.raisim`) — already present from the
     existing raibo2 training setup, unrelated to RAISIN.
   - **RAISIN GitHub token** — a classic PAT (scope: `repo` only) generated fresh and added to
     `raisin_master/configuration_setting.yaml`'s `gh_tokens: "raionrobotics": "..."`. Needed
     because `raisin install`'s GitHub-releases fallback path reads this token and sends
     `Authorization: token <token>` (verified in `commands/install.py` source) — OTA (the
     primary source, `raisin-ota-api.raionrobotics.com`) uses a *different*, SSH-key-based
     auth and was skipped since no local SSH keypair exists on this machine yet.
   - Confirmed `raionrobotics/raisin_raibo2_release` and `raibo_controller`/`_release` are real
     packages (listed in `raisin_master`'s `repositories.yaml`, and directly referenced in the
     official quickstart doc's `raisin install raisin_raibo2 raisin_gui` step) — access was
     initially blocked (404 on the releases API, and unresolvable even via authenticated `gh`
     CLI) until a Raion Robotics contact granted collaborator access; token + access together
     resolved it.

3. **`raisin install raisin_raibo2 raisin_gui`** — succeeded.

4. **`sudo bash install_dependencies.sh`** and **`raisin setup`** — both completed.

5. Confirmed via filesystem check: built binaries land at
   `~/allen/raisim/raisin_master/install/bin/`. Note the actual binary name is
   **`raisin_raibo2_node`**, not `raisin_raibo2` as the quickstart doc's prose states.

6. **Found (not yet hit in practice) a real blocker for launching the binaries**: `ldd` on
   `raisin_raibo2_node` shows ~16 of RAISIN's own shared libraries unresolved
   (`libraisin_controller.so`, `libraisin_network.so`, `libraisim.so.1.1.8`, etc.) —
   `LD_LIBRARY_PATH` isn't set by default. Fix: `source ld_prefix_path.sh` (in
   `raisin_master/`) in every terminal before running either binary — appends `install/lib` to
   `LD_LIBRARY_PATH`. Confirmed this is independent of which Python venv is active in the
   terminal (both target binaries are native compiled executables, not Python).

7. **Confirmed this session/tool is running over SSH** (no `DISPLAY`, plain `pts` session) —
   `raisin_gui` and Raisim Unreal (the visualization step, port 7000) both need an actual
   display and won't render over a bare SSH terminal. Found the machine also has a live local
   GNOME desktop session (`allen`, seat `:2`, running since 2026-06-02) with **AnyDesk**
   already attached to it (`anydesk --tray` running as `allen`) — a possible remote-GUI path
   that doesn't require physically being at the machine, *if* unattended access is already
   configured (unverified — untested whether it'd actually let a first-time connection in
   without someone at the console to accept).

---

## Decision: paused here, resuming tomorrow with physical access

User will have physical access to the machine tomorrow and would rather use that than debug
AnyDesk's unattended-access state blind tonight — reasonable given AnyDesk likely hits the same
"someone needs to be at the console once" wall as just waiting.

**Worth trying tomorrow, in order of effort:**
- User's existing `ssh -L <port>:localhost:<port>` habit (already used for RaisimUnity in the
  raisim-gym-raibo2-main workflow) might work for the **Raisim Unreal visualizer specifically**
  — if it follows the same thin-client/state-streaming architecture as RaisimUnity (renderer
  runs locally on the user's own laptop GPU, connects to a lightweight port on the remote
  server), forwarding port 7000 could avoid needing any remote-GUI solution at all for that
  piece. **Not yet verified against the actual Raisim Unreal binary/protocol.**
- Whether `raisin_gui` itself supports connecting to a **remote** robot over the network
  (the quickstart's "select robot, connect" language, and the separate `raisin_example` SDK's
  `robot_id`/IP-based connection pattern, both hint this might be supported) — if so, `raisin_gui`
  could potentially run on the user's own laptop instead of needing display access to the
  remote machine at all. Unverified — check `raisin_gui --help` or its docs.
- Otherwise, physical console access tomorrow is the fallback and is guaranteed to work.

---

## Next steps (quickstart doc steps 5–7, tracked as tasks #3–#5 in this session)

1. `source ld_prefix_path.sh` then `install/bin/raisin_raibo2_node` in one terminal.
2. `source ld_prefix_path.sh` then `install/bin/raisin_gui` in another terminal (needs a real
   display — see above).
3. In `raisin_gui`: select robot → connect → enable node → load vision controller → control via
   gamepad (Logitech F710 recommended; must be plugged into the physical machine's USB — AnyDesk
   would not forward it).
4. Launch Raisim Unreal (v1.1.5+), connect to port 7000, for the simulation world view.
5. Once the simulation-side pipeline is confirmed working end-to-end: figure out what actually
   goes into a raisin deployment package for the jump policy — **not** the whole
   `raisim-gym-raibo2-main` training repo, just the deployment-relevant slice (trained weights,
   `raibotController.hpp`'s observation-construction + action-scaling logic, the actor network's
   forward pass). Where exactly this lives (inside `raisin_raibo2`/`raibo_controller`, or a new
   package) is still to be determined — likely needs a conversation with the Raion Robotics
   contact once basic access/build is confirmed working.

---

## 2026-08-01 — Sim pipeline confirmed end-to-end; controller-plugin architecture found;
## remote-access setup; camera-plugin segfault fixed; cross-machine mesh-path debugging

Physical-access day (as planned at the end of 07-30/31). Picked up from yesterday's pause point
and got considerably further — the sim pipeline is now genuinely working, the deployment
architecture for the jump policy is understood, and a remote (laptop, no physical access) workflow
is set up for continuing this asynchronously.

### Sim pipeline confirmed working end-to-end
`raisin_raibo2_node` + `raisin_gui` launched, connected via TCP, robot node enabled, `blind
locomotion` controller loaded, confirmed moving in RaisimUnity (connected to port 7000) — first
time the full node→GUI→visualizer chain was confirmed working with an actual moving robot, not
just processes staying alive.

### Controller-plugin architecture for the future jump-policy port (research, no code written)
- `raisin_controller::Controller` (`raisin_master/install/include/raisin_controller/controller.hpp`)
  is the abstract base every deployed behavior implements: `create()`/`init()`/`advance()` (called
  every tick — read `robotHub_`'s state, call `setPdTarget()`)/`reset()`/`terminate()`/`isDone()`
  (already has an `isEpisodic_` flag, a good fit for jump's discrete cycle vs. continuous
  locomotion).
- Each behavior is a **separate shared library**, loaded at runtime via `extern "C" Controller*
  create(...)` (`dlopen`, `ControllerManager::load()`) — matches the GUI's "load controller"
  button. A scaffold template already exists:
  `raisin_master/templates/developer/raisin_empty_controller` (CMakeLists + params.yaml + stubbed
  header/cpp).
- **Deployed inference does not use libtorch/TorchScript.** `raisin_blind_locomotion_controller`'s
  resource folder ships flattened comma-separated weight arrays (`GRU_<iter>.txt`/`MLP_<iter>.txt`)
  plus `mean<iter>.csv`/`var<iter>.csv` (obs normalization), produced by a `pt_to_txt.py` script
  reading a `full_<iter>.pt` checkpoint — the exact same format `runner.py` already saves. The
  deployed controller does its own from-scratch matmul forward pass against these arrays. Since
  this project uses `observation_history_input: True` (MLP-only, no GRU), the export/port is
  simpler than blind-locomotion's GRU+MLP case.
- Planned next steps (not started): scaffold `raisin_jump_controller` from the empty-controller
  template; write a `pt_to_txt.py`-equivalent for the jump policy's `full_N.pt` + its
  `env.mean`/`env.var`; reimplement `raibotController.hpp`'s obs construction (cmd(5) + 6-frame-
  stacked 42-dim proprio, including the jump-toggle signal) + action scaling in `advance()`; wire
  `isDone()` to the jump cycle's natural completion; test in sim before real hardware.
- **Open, unresolved:** RAISIN's LICENSE restricts use to "products and projects developed by or
  for Raion Robotics Inc." — still unconfirmed whether this covers RAILab's use. Worth checking
  with the Raion Robotics contact before writing a real `raisin_jump_controller` package.

### Remote-access setup (laptop, no physical access to the lab PC)
- **RustDesk 1.4.9 installed** on the lab PC (systemd service, enabled at boot; ID `2994923`) —
  chosen over the AnyDesk instance already running on this machine (which turned out to belong to
  a different user, not this session's user, who already has RustDesk set up on their laptop).
  Permanent/unattended-access password must be set via the already-running tray icon's Settings →
  Security (unlock with OS login password) — a fresh CLI `rustdesk --password ...` invocation spawns
  a second, non-"installed" instance and fails with "Installation and administrative privileges
  required."
- **SSH-launched terminals work fine for both binaries**, no need to physically open terminals via
  RustDesk:
  - `raisin_raibo2_node`: works over plain SSH unchanged (headless network server, no display).
  - `raisin_gui`: needs `export DISPLAY=:2` before launching (verified with a clean-env test using
    only `HOME`+`DISPLAY` — `~/.Xauthority` already has the right cookie for the same user, no
    extra `xhost` setup needed). Renders onto the physical desktop `:2` that RustDesk is watching,
    so the workflow is: SSH to type commands, RustDesk only to see/click the resulting window.
    Deliberately not using `ssh -X`/X11 forwarding — that would forward rendering to the laptop's
    own (worse, indirect) GL context instead of letting it render natively on `:2`.
  - RaisimUnity: unaffected either way — it's a thin TCP client to a `raisim::RaisimServer`
    (confirmed via `raisin_robot/robot.hpp`: `serverHub_.launchServer()` on default port 8080 /
    "World Hub", `serverSim_.launchServer(7000)` / "simulation world" — plain, unmodified
    `raisim::RaisimServer` instances, so RaisimUnity works exactly as it does with the training
    repo's own server; no need for RaisimUnreal). `ssh -L 7000:localhost:7000` (and optionally
    `8080`) from the laptop, same pattern already used for the training repo.
- Confirmed RustDesk doesn't forward USB HID devices (gamepad) from the laptop — physical F710
  control still requires someone at the lab PC console.

### Real bug found and fixed: segfault on controller switch while camera plugins active
- **Symptom:** pressing "blind locomotion" in the GUI right after enabling the robot node crashed
  `raisin_raibo2_node` (segfault) partway through a plugin-unload sequence (`base_imu`,
  `d430_front` unloaded, then crash) — and coincided with a RustDesk disconnect (plausibly a GPU/
  X-session disruption from the same crash, since the camera plugins hold an EGL/GL context).
- **Root cause:** `raisin_raibo2`'s own `params.yaml` auto-starts camera/IMU plugins at node launch
  (`plugin.d430.active_instances_at_start: [d430_front, d430_rear]`, `modules: [d455_front, ...]`).
  Switching controllers appears to trigger a plugin-manager reset (unload current plugins, load
  whichever the new controller needs) whose teardown path has a real bug — not something caused by
  misconfiguration.
- **Fix applied:** edited
  `~/allen/raisim/raisin_master/install/config/raisin_raibo2/config/params.yaml` —
  `plugin.d430.active_instances_at_start: []` (was `[d430_front, d430_rear]`), removed
  `d455_front` from the top-level `modules:` list. Left `microstrain_imu`'s `base_imu` active
  (scope limited to the vision-related plugins implicated in the crash). **Caveat:** this file
  lives under `install/`, so a future `raisin setup` re-run could regenerate/overwrite it — worth
  re-checking if the crash ever reappears after a reinstall.
- **Separate, distinct issue also found:** pressing "blind locomotion" *through RustDesk* toggled
  the robot off, but the identical click done directly at the physical PC worked fine. Diagnosed as
  a RustDesk input-latency race against `raisin_gui`'s ImGui dynamic button relayout (the button in
  that screen position likely changes the instant the load succeeds; a delayed/duplicate click over
  the network can land on the new button instead). Mitigation: click deliberately with pauses;
  reduce RustDesk's quality/frame-rate settings or use a direct LAN connection to cut latency. Not
  a code bug — orthogonal to the segfault above, just easy to conflate since both surfaced in the
  same testing session.

### Cross-machine RaisimUnity mesh-loading debugging (lab PC vs. laptop clones)
- **Root cause:** the training repo is cloned at different absolute paths on each machine — lab PC:
  `/home/allen/allen/raisim/raisim-gym-raibo2-main` (double "allen"); laptop:
  `/home/allen/raisim/raisim-gym-raibo2-main` (single "allen"). RaisimUnity's "Resource Directory"
  is a per-machine client-side setting pointing at that machine's own `rsc/raibo2/meshes/` — both
  are independently valid, just different depths, which caused a lot of back-and-forth confusion
  before being pinned down (including one wrong "OCR misread" self-correction on my part that
  turned out to be right the first time — worth being skeptical of screenshot text-reads when a
  path has a repeated substring like `allen/allen`).
- **The actual bug:** raisin's generated URDF/mesh-loading convention constructs lookups like
  `meshes/raisin_raibo2/../TORSO.STL` — a `raisin_raibo2` package-name subdirectory that doesn't
  exist in the training repo's flat `meshes/` folder. The mesh loader (Assimp, via Unity) resolves
  paths by walking components literally rather than lexically canceling `..` first, so a
  non-existent intermediate directory causes `Unable to open file` even though the final resolved
  file genuinely exists.
- **Fix attempts, in order (first two both wrong, instructive for next time this pattern shows
  up):**
  1. Empty `raisin_raibo2/` directory — got past "directory doesn't exist," but the loader then
     looked *inside* `raisin_raibo2/` directly for the mesh (not applying `..`), failing since it
     was empty.
  2. Symlink `raisin_raibo2 -> .` (self-reference) — wrong due to POSIX symlink+`..` semantics: the
     resolver substitutes the symlink's target *before* processing the following `..`, so
     `meshes/raisin_raibo2/..` becomes `meshes/./..` = one level too high (`rsc/raibo2/`, not
     `rsc/raibo2/meshes/`).
  3. **Working fix:** a real `raisin_raibo2/` directory containing one symlink per mesh file
     (`raisin_raibo2/TORSO.STL -> ../TORSO.STL`, etc.) — robust regardless of whether the loader
     honors `..` or looks directly inside the subfolder, since both paths lead to the same real
     file. Applied on both machines' `meshes/` folders.
- **Additional missing files found the same way:** raisin's camera/lidar sensor modules reference
  6 mesh files that never existed in the training repo at all (no camera simulation there):
  `cam_mount_xyz_part.STL`, `d430.STL`, `d435.STL`, `d455.STL`, `mid360.STL`, `os1_64.dae`. Copied
  from `raisin_master/install/resource/raisin_raibo2/resource/mesh/` into the training repo's
  `meshes/` (plus matching per-file symlinks in `raisin_raibo2/`) on both machines.

### Movement/joystick investigation — resolved, no bug
- After the camera-plugin fix above, the robot stopped responding to "joystick" control. Traced
  through: (1) GUI's Command section had drifted to **Autonomy**/`path_planning` instead of
  **Manual**/`gui` — fixed by clicking Manual, but robot still didn't move; (2) checked for a
  physical gamepad on the lab PC (`/dev/input/js*`, `lsusb`, `/proc/bus/input/devices`) — **none
  connected**, confirming RustDesk/SSH can't forward USB HID devices, so Manual/joystick mode has
  no actual input source right now regardless of correct GUI configuration.
- **User's own diagnosis, confirmed correct:** the movement seen earlier in the session was via
  **vision locomotion** (camera-driven autonomous perception), not joystick — and since the camera
  plugins are now disabled (the segfault fix above), there's currently no movement path at all: no
  cameras for perception, no gamepad for manual. **Decision: leave cameras disabled.** The actual
  near-term goal (porting the jump controller, which needs zero vision) doesn't depend on
  locomotion/perception validation, so this is deprioritized rather than treated as a blocker.

### Open items carried into 08-05 (see that session's entry below for resolution)
- RAISIN LICENSE scope for RAILab's use — unconfirmed, ask Raion Robotics contact. **Still open.**
- `raisin_jump_controller` package not yet started (scaffold, weight-export script, `advance()`
  port of obs-construction/action-scaling/jump-toggle logic). **Done 08-05, see below.**
- `params.yaml`'s camera-plugin-disable edit lives under `install/` — re-check after any future
  `raisin setup` reinstall. **Still open, not touched 08-05.**
- RustDesk permanent password / unattended-access setup — was in progress via the GUI Security tab
  unlock flow, confirm it's actually completed before relying on it for a fully unattended
  reconnect. **Still open — 08-05 hit exactly this: RustDesk can't capture the physical display at
  all once it loses HDMI signal (no dummy plug), see below.**
- Vision locomotion / camera plugins intentionally left disabled — revisit only if a future need
  actually requires them (not on the jump-controller critical path). **Still open, not touched 08-05.**

---

## 2026-08-05 — `raisin_jump_controller` scaffolded, weight export + full inference pipeline
ported and numerically verified end-to-end, jump-trigger mechanism redesigned twice, command safety
limits added — all code-only (no display access this session)

Picked up exactly where 08-01 left off: no display available (RustDesk needs an active HDMI signal
or a dummy plug on the lab PC, neither present this session), so this entire session was scoped to
what's verifiable without `raisin_gui`/RaisimUnity — package scaffolding, weight export, the
inference math, and static code review. Nothing has been run against the real (or even simulated,
via `raisin_gui`) robot yet.

### Package scaffolded: `raisin_master/src/raisin_jump_controller/`
- Confirmed via the README that `src/` is exactly where in-development packages belong (analogous
  to a colcon/ament workspace's `src/`) — it had been empty since 07-30/31.
- Copied `templates/developer/raisin_empty_controller`'s structure (`CMakeLists.txt`,
  `config/params.yaml`, header+source for a `Controller` subclass), renamed to
  `raiboJumpController`. **Found a real gap in the reference template**: it declares `bool
  isDone() final;` but never defines it in the `.cpp` — would very likely fail to link (only
  `create()` is pure-virtual in the `Controller` base; everything else, including `isDone()`, has a
  default body, so a `final` redeclaration with no definition is a dangling vtable entry). Gave
  `raiboJumpController` a real `isDone()` from the start instead of copying that gap.
- `raisin build` initially failed on a missing `src/raisin_jump_controller/release.yaml` (repo-level
  dependency declarations, checked by `commands/repo_dependency_check.py`). Traced which pre-built
  repo actually provides each of our `raisin_find_package()` dependencies by grepping
  `release/install/**/lib/cmake/<pkg>` directly (`raisin_controller` → `raisin_robot_packages`;
  `raisin_data_logger`/`raisin_util` → `raisin`) rather than guessing, and wrote `release.yaml` by
  hand. Builds clean (`raisin build --type debug`); `nm -D` confirmed the `.so` exports `create`/
  `destroy`, the symbols `ControllerManager::load()`'s `dlopen`/`dlsym` needs.

### Weight export: `resource/pt_to_txt.py`
- Explicit-path version (checkpoint dir + iteration as CLI args) rather than
  `raisin_blind_locomotion_controller`'s own `pt_to_txt.py`, whose `"./../config/params.yaml"`
  relative-path convention didn't actually resolve consistently across that package's own example
  resource subfolders when checked.
- Exports under prefix `'net'`, not blind locomotion's `'MLP'`/`'GRU'` — confirmed directly against
  `full_78000.pt`'s real `state_dict` keys (`net.architecture.0.weight`, ...) before writing the
  script, since this project's `MLPActorNetwork` (no GRU, history-stacked input instead) names its
  one submodule `net`.
- Currently points at `confused-sea-516`'s `full_78000.pt` (2026-08-01) — an explicitly
  pipeline-validation checkpoint, not a final trained policy, chosen specifically to test the
  deployment mechanics independent of policy quality.
- `mean<iter>.csv`/`var<iter>.csv` are copied byte-for-byte from the training run's own
  `scale/obs_mean<iter>.csv`/`obs_var<iter>.csv` — confirmed identical format to
  `raisin_blind_locomotion_controller`'s shipped mean/var files by inspection, no reformatting
  needed.
- **Verified, not just assumed correct**: reconstructed the weight matrices from the exported text
  file and diffed against the original checkpoint tensors — exact bit-for-bit match on both the
  first and last layer, running byte offset landing exactly on the file's total length (297,868
  scalars, matching the architecture's parameter count exactly).

### Full inference pipeline ported into `advance()`
- Found `raisin_util/neuralNet.hpp`'s `raisim::nn::Linear<dtype, ActivationType>` already provided
  as a shared utility — a plain feedforward MLP reader/forward-pass class — rather than needing to
  write one from scratch. Confirmed its flatten/column-major convention exactly matches
  `pt_to_txt.py`'s transpose+flatten trick, and its per-layer activation placement (every hidden
  layer, none on the output) exactly matches `ppo_module.MLP`'s construction.
- Observation construction (`updateObservation()`) is a direct port of `raibotController.hpp`'s
  `updateObservation()`/`updateHistory()`: 5-dim command + 6-frame ring-buffered 42-dim
  proprioception, command velocity rotated world→body using the live orientation, "previous action"
  channel sourced from `p_target_` (which the controller sets itself, avoiding an extra
  `robotHub_` round-trip). Normalization matches `Common.hpp`'s `ObsNormalizer` exactly:
  `(raw - mean) / sqrt(var + 1e-8)`, applied to the whole assembled vector (command channels
  included), confirmed by reading that file rather than assuming.
- Action scaling hardcodes the same nominal pose + 7deg HAA flare + 0.5 rad std as
  `raibotController.hpp` — a fixed reference the network was trained against, not read from
  whatever pose the robot happens to be in at `create()` time.
- Jump-toggle timer (3s linear decay, matching `trainManager.hpp`'s `getJumpToggle()` formula
  exactly) is implemented **without** reimplementing the training-side Stand/Push/Flight/Land FSM —
  the actor was never given ground-truth phase during training, only this toggle, so it infers where
  it is in the jump purely from its own proprioceptive history. Deployment only needs the toggle's
  timing, triggered externally.

### End-to-end numerical verification (checked into the package as `test/`)
Wrote a standalone test (`test/test_forward.cpp` + `test/generate_reference.py`, no raisin build
system or display dependency — pure Eigen + the checkpoint) that runs an identical test observation
through both the C++ pipeline and the original PyTorch checkpoint directly. **Result: max absolute
difference 6.6e-5** — pure float32 summation-order noise, confirming exported weights,
normalization, and the forward pass all compute the identical function PyTorch does. This is the
single most load-bearing check from this session: it validates the entire numerical pipeline
without needing the robot, sim, or a display at all.

### Jump-trigger mechanism — redesigned twice
1. **First attempt (rejected by user immediately)**: repurpose `Command.msg`'s `body_height` field
   as both the continuous height target and the trigger, via a 0→nonzero rising-edge check. Flagged
   in code as a placeholder, not a considered UX decision.
2. **Correct mechanism, found by tracing the actual RAISIN joystick pipeline**: every `Controller`
   can override `joySigCallback(std_msgs::msg::Int16)`, carrying one of `raisin_joy_interface.hpp`'s
   `JoySignal` enum values (`SIGHALT`, `SIGLISTEN`, `SIGACTION0`, `SIGACTION1`) —
   `SIGACTION0`/`SIGACTION1` are explicitly generic, per-controller discrete-action slots, exactly
   built for this. Traced the full path: a gamepad/GUI button press is pattern-matched (debounced —
   `null`/instant, `consecutive_press`×N, or `triple_tap`, configurable per input source in
   `raisin_joy_interface/config/params.yaml`; the RF remote's default is `consecutive_press`×3) by
   `JoyInterface`, then published as the resolved `Int16`. Confirmed the F710's actual button mapping
   (`raisin_joy/config/joy_map.yaml`: `button_map: [2,3,0,1]` for `[HALT,LISTEN,ACTION0,ACTION1]` —
   physical button 0 fires `ACTION0`). Implemented: jump now fires on `SIGACTION0`;
   `commandCallback`'s `body_height` is purely the continuous height parameter, no trigger logic
   left in it.

### Command safety limits added (`params.yaml`)
- `vx_fixed`/`vy_fixed`/`yaw_fixed` (all `0.0`): vx/vy/yaw-rate command conditioning was never
  actually trained or validated for this policy (`cfg.yaml`'s `vx_override` pins vx/vy throughout
  training; yaw is never commanded at all — Stage 1 is vertical-jump-only). Hard-locked in code, not
  just defaulted — `commandCallback()` rejects any nonzero incoming `x_vel`/`y_vel`/`yaw_rate`
  outright and logs via `RSWARN`, then sets `velCommand_` from the fixed params regardless.
- `h_start`/`h_max`/`h_grid` (`0.8`/`1.6`/`0.01`, matching `cfg.yaml`'s `command.h_start`/`h_max` and
  `commandCurriculum.hpp`'s sampling grid exactly): every incoming height command is snapped to the
  grid and clamped to the range, so `maxHeightCmd_` is always a value the policy was actually
  evaluated on. Controller's own default (before any command ever arrives) starts at `h_start`, not
  `0.0` — `0.0` would sit outside the trained range if a jump were somehow triggered before any
  height command was ever received.

### Data logging explained (no code changes, informational)
Walked through `robotHub_->lockMutex()`/`unlockMutex()` (protects the shared `robotHub_` object
against concurrent access from other threads — state-estimation plugins, network/GUI — since
`raisim::ArticulatedSystem` has no internal thread-safety of its own) and
`dataLogger_.append(logIdx_, ...)` (a CSV-style timestamped telemetry recorder — confirmed by
reading `raisin_data_logger.hpp` directly — registered once via `initializeAnotherDataGroup()` in
`create()`, appended every `advance()` tick). Confirmed the logger accepts scalars, `Eigen::Matrix`,
`std::vector`, `raisim::VecDyn`/`Mat` via its template overloads, so adding e.g. torque or other
signals later is a two-line change (extend both the `initializeAnotherDataGroup()` label list and
the matching `append()` call). Not implemented this session — user wants to decide what to add once
back at the GUI.

### Open items carried into next session
- **Blocked on display access**: everything in `raisin_gui`/RaisimUnity — loading the controller,
  confirming the sim-side forward pass produces sensible (not just numerically-correct) motion,
  testing the `SIGACTION0` trigger and button mapping for real, confirming `body_height`'s
  slider/GUI behavior matches the snapping/clamping now in code. Needs either the HDMI dummy plug
  fix (flagged 07-30/31, still not applied) or physical presence.
- **Two unverified assumptions, flagged in the controller's own header comment, need confirming once
  there's display/robot access**:
  1. `robotHub_`'s joint ordering assumed to match training's `[LF,RF,LH,RH] x [HAA,HFE,KFE]`
     convention (same `raisim::ArticulatedSystem` type, but not yet confirmed against the real
     robot/`raisin_raibo2`'s URDF).
  2. None remaining on the jump-trigger question — resolved this session (see above) — but the
     `SIGACTION0` button mapping/pattern (3 consecutive presses on the RF remote) hasn't been tried
     by a human yet.
- `isDone()` still just returns `done_`, which nothing ever sets `true` — what "done" should mean
  for a controller meant to run continuously waiting for jump commands is undecided.
- `yaw_rate` was initially left unlocked when vx/vy were hard-limited (an inconsistency flagged
  proactively rather than silently fixed) — user confirmed lock it too; done same session.
- Torque/speed/other telemetry logging discussed (mechanism confirmed) but not added — deferred to
  next session at user's request.
- All previously-carried-forward items (RAISIN LICENSE scope, `params.yaml`'s install-dir
  camera-plugin edit surviving a future `raisin setup`, RustDesk unattended access, vision
  locomotion) remain untouched and still open.

---

## 2026-08-05 (continued) — Orientation-freeze bug root-caused and fixed; PD-gain-revert symptom
patched (cause unconfirmed); MOR action-clipping (`pTargetApplied_`) implemented and validated;
`h_fixed` stale-deployment bug fixed; two real bugs found and fixed in `torque_speed_plot.py`

Display/robot access restored this session (gamepad + `raisin_gui` + sim). Picked up from 08-05's
first entry above with the two items it flagged as still needing human verification: the joint-order
assumption and the `SIGACTION0` trigger. This entry covers what was actually diagnosed and fixed —
several real bugs, one still-open question, and one hypothesis explicitly flagged as unconfirmed per
the user's instruction not to assert causes that weren't actually nailed down.

### Bug: `robotHub_`'s floating-base state (`gc_[0:7]`/`gv_[0:6]`) froze permanently after loading
`raisin_jump_controller` — root cause confirmed, fixed
- **Symptom**: orientation/position/velocity fields stopped updating entirely, from the moment the
  jump controller was loaded onward.
- **Hypothesis tested and ruled out**: IEKF divergence triggering a `reset()` (there is a real
  `"Filter diverged! Vel: "` → `reset()` path in `libraisin_iekf_plugin.so`, found via disassembly).
  Disproven via a live `gdb -p <pid>` backtrace across all ~87 threads while frozen: no thread had
  IEKF code on its call stack at all.
- **Root cause, confirmed**: `ControllerManager` unloads the currently-active state-estimator plugin
  (`iekf`) every time *any* controller is loaded — confirmed directly from the GUI's own log pairing
  (`[+] load controller: jump` immediately followed by `[-] unload plugin: iekf:1`). Every other real
  locomotion controller (`blind_locomotion`, `rph_controller`, `pitch_height_controller`,
  `blind_bounding_controller`) re-requests `iekf` itself, declaratively, via a `plugin: iekf: rate:
  <n>` section in its own `params.yaml` (confirmed `raisin_blind_locomotion_controller.so` has no
  hardcoded `PluginManager::load()` call or even an `"iekf"` string in it, via disassembly) —
  `raisin_jump_controller` was simply missing that section and the corresponding
  `pluginManager_->load("iekf", ...)` call in `create()`.
- **Fix**: added the `plugin: iekf: rate: 500` section to `raisin_jump_controller/config/params.yaml`
  (rate matches `blind_locomotion`'s own convention and `base_imu`'s native rate) and the matching
  `pluginManager_->load(...)` call in `create()`. Verified fixed across multiple runs post-fix
  (orientation/velocity fields show continuous distinct values instead of freezing).
- **Debugging pitfalls hit along the way, worth avoiding next time**:
  - `gdb -p <pid>` pauses the *entire* process (all threads, via ptrace) on attach — a before/after
    liveness comparison (e.g. hashing shared memory) done while still attached is meaningless; must
    `detach` first.
  - `pgrep <name>` silently fails to match for process names longer than 15 characters (kernel `comm`
    truncation) — use `pgrep -f <name>` instead.
  - Accidentally launched `raisin_raibo2_node` with the `real` argument (copied from `raisin_up.sh`
    without checking it matched the actual sim-testing workflow) — this attempts real EtherCAT/serial
    hardware discovery, confirmed from the log (`real robot: true`, `Interface name: ethercat`,
    repeated IMU serial-port-not-found errors). Caught from the log output, not from any crash.
    **Correct sim-mode invocation**: `install/bin/raisin_raibo2_node` with **no arguments** in one
    terminal, `export DISPLAY=:2 && install/bin/raisin_gui` in another.

### Symptom observed and patched: Kd gain reverting to 1.0 mid-run — root cause NOT confirmed
- A now-removed readback diagnostic showed `d_gain_` persistently reverting to `1.0` instead of the
  intended `0.5`, matching `raisin_recovery_controller`'s own `d_gain`, not ours.
- **Fix applied (defensive, not diagnostic)**: `advance()` now re-asserts
  `robotHub_->setPdGains(p_gain_, d_gain_)` every tick instead of relying on the one-time call in
  `create()`.
- **Explicitly unconfirmed**: the working hypothesis floated during debugging — that
  `recovery_controller` isn't necessarily torn down cleanly before jump loads, so its leftover gains
  on `robotHub_` were winning over our one-time `create()`-time call — was never verified via logs or
  disassembly the way the `iekf` bug above was. Treat it as a plausible guess, not a diagnosed cause,
  if this ever needs revisiting (e.g. if the fix ever stops being sufficient).

### MOR action-clipping (`pTargetApplied_`) — implemented and tested this session
This is the deployment-side implementation of the mentor's ask #1 from the 2026-08-05 meeting (see
`claude/summaries/0805.md` for the meeting itself and the test results/implications).
- **Design**: per joint, back-solve the PD target that yields exactly the MOR-bounded torque at that
  joint's current position/velocity, using the same implicit-PD formula raisim's own
  `ArticulatedSystem` uses (`Kp·(target−pos) − Kd·vel`). Added as a new member `pTargetApplied_`,
  computed each control step in `advance()`, sent to `robotHub_->setPdTarget()` instead of the
  network's raw `p_target_`.
- **Explicit design decision (user-directed)**: the raw, unclipped `p_target_` is what's fed back into
  the observation's "previous action" channel — never overwritten with the clipped value. Reasoning
  discussed and settled explicitly: training only ever clipped *torque*, never the action itself, so
  feeding the clipped target back as "previous action" would be out-of-distribution for the network.
  `pTargetApplied_` is logged separately (`dataLogger_.append()`) purely for after-the-fact analysis.
- **Verified this session** (see `torque_speed_plot.py` fix below): recomputing torque directly from
  the logged `p_target_applied_`/`gc_`/`gv_` (self-consistent, no cross-process log alignment
  involved) confirms the MOR bound holds at the instant the target is computed, to within ~6e-4 Nm of
  floating-point noise, across the runs checked.
- **Still open, not checked either way this session**: whether the *actually-applied* torque could
  still drift past the MOR bound within the ~10ms between control decisions, since raisim's own
  substep integration continuously re-evaluates torque against the joint's real, evolving
  position/velocity while `pTargetApplied_` is held fixed for the full control step. No substep-level
  telemetry is logged, so this can't currently be checked directly either way — flagged as an open
  question, not a confirmed problem (a prior diagnosis session initially treated this as the
  confirmed cause of an unrelated plotting artifact — see below — that turned out to have a different,
  fully-diagnosed cause instead).

### Bug: `h_fixed` config edit not taking effect — root cause confirmed, fixed
- **Symptom**: user set `h_fixed: 0.8` in `raisin_jump_controller/config/params.yaml`, saved, ran a
  new test, robot still jumped to 1.4m.
- **Root cause, confirmed**: `install/config/raisin_jump_controller/config/params.yaml` (the copy
  actually read at runtime) is a separate file from the `src/` copy, only synced by
  `raisin build --type release --install raisin_jump_controller` — the source edit alone never
  touched it. Confirmed via `grep` that the installed copy still read `h_fixed: 1.4` after the source
  edit.
- **Fix**: re-ran `raisin build --type release --install raisin_jump_controller`; confirmed via `grep`
  that the installed copy updated to `0.8`. **General lesson**: any `params.yaml` edit needs this
  rebuild/install step before it takes effect on a run, same as any `.hpp`/`.cpp` change.

### Estimated vs. true body height — confirmed via data; the mechanism behind it is plausible, not confirmed
- `stateEstimation_0.csv` logs both IEKF-estimated (`position_2`, etc.) and ground-truth
  (`positionTrue_2`, etc.) state. Confirmed concretely for run `raibo2_2026-08-05-22-52-11`:
  estimated peak height 1.24m vs. true peak height 1.33m, a ~9cm gap.
- This does not affect the trained policy's actual behavior — confirmed from
  `raibo_jump_controller.cpp`'s observation construction that body height/position is never part of
  the observation — but does affect any height number read from `gc_`/`position_2` for evaluation
  purposes; use `positionTrue_2` for any height reporting instead.
- **Plausible but not confirmed**: IEKF losing contact-based correction during the airborne
  (no-ground-contact) flight phase and drifting via pure IMU integration. This is a reasonable
  explanation, not something independently verified this session (e.g. no direct comparison of IEKF's
  internal correction-active flag against the flight window was done).

### `torque_speed_plot.py` — two real, distinct bugs found and fixed this session

**Bug 1 — plotted pre-clamp demand instead of the torque raisim actually applied.**
`raisin_0.csv`'s `targetTorque_*` field (from `raisin_raibo2_node`'s own `Raibo` class) is a
standalone, independently-computed member — confirmed via disassembly to be logged *before* any
clamp, not what physically drove the robot. Disassembly of `raisin::Raidrive::setPdTargetAndFeedForwardTorque()`/`applyRxPdo()`
confirmed those do no clamping at all (pure PDO packing/quantization for EtherCAT — a red herring).
The real, physically-enforced clamp is raisim's own `ArticulatedSystem`: its implicit-PD path
(confirmed by directly reading `ArticulatedSystem.hpp`) computes
`genForce = Kp·posErr − Kd·vel` then clamps every substep to `[tauLower_, tauUpper_]`, sourced from
`raibo2.urdf`'s `effort="90.8558"` on every joint — a flat limit, independent of and much looser than
the MOR curve. **Fix at the time**: clip `targetTorque_` to `±90.8558` before plotting, to approximate
what was actually applied. (Superseded by Bug 2's fix below, which sidesteps `raisin_0.csv` for this
purpose entirely.)

**Bug 2 — the real cause of an apparent MOR-violation "diagonal line" in some runs' plots, not others.**
- **Symptom**: `torque_speed_combined.png` for run `raibo2_2026-08-05-23-27-42` showed a diagonal
  line of points clearly violating the MOR boundary by tens of Nm; the identical clip code, run
  `raibo2_2026-08-05-22-47-03`, showed no such artifact.
- **Wrong initial explanation (rejected by the user)**: that this was legitimate multi-leg landing
  physics with overlapping trajectories. It was not — the user directly pushed back and asked for the
  actual cause.
- **Also ruled out**: that per-control-step downsampling (`merge_asof(direction='nearest')` against
  `raisin_jump_controller_N.csv`'s own ~100Hz timestamps, already in place) was insufficient because
  raisim's substep integration could let torque drift past MOR within a single ~10ms control step.
  This was the standing hypothesis going into the diagnosis, and the user correctly pointed out the
  downsampling should already rule that out. It did — the real cause was elsewhere.
- **Actual root cause, confirmed via direct data tracing**: `torque_speed_plot.py` computed "applied"
  torque from `raisin_0.csv`'s `targetPosition_`/`genCoordinate_`/`genVelocity_`, matched to each
  control-step timestamp via `pd.merge_asof(direction='nearest')`. `raisin_0.csv` is written by a
  logging path independent of and differently-clocked from `raiboJumpController`'s own
  `dataLogger_.append()` call. "Nearest" can land on either side of the instant a new PD target
  actually takes effect. Traced concretely at run `23-27-42`'s single largest target jump (row
  201→202, `p_target_applied_` jumping 1.25 rad — evidently a phase-transition step): the matched
  `raisin_0.csv` row's timestamp was 617µs *before* the control step, and its `targetPosition_`
  exactly equaled the *previous* control step's `p_target_applied_` — a stale-target/fresh-state
  mismatch producing a torque number that never physically occurred. Run `22-47-03` never showed the
  artifact because its matched `raisin_0.csv` rows landed consistently ~80µs *after* each control
  step instead of before, even at its own largest target jumps — always fresh, never stale.
  **Not diagnosed, left open**: why the two runs' relative timing phase differs at all — this looks
  like it's determined by real-time process/thread scheduling between two independently-clocked
  loops, but that's an inference, not something traced through `raisin_raibo2_node`'s own (closed,
  binary-only — no `src/raisin_raibo2` in this workspace) source.
- **Fix**: rewrote the script to compute torque directly from `raisin_jump_controller_N.csv`'s own
  logged `p_target_applied_`/`gc_`/`gv_` columns (self-consistent — same row's target paired with
  that same row's state, no cross-log timestamp matching involved at all). Verified: genuine MOR
  violations across both runs dropped to ≤~7e-4 Nm (floating-point/CSV-rounding noise), from the
  tens-of-Nm spikes the old plot showed. `raisin_0.csv` is no longer read by this script.
- **Also added this session**: peak *true* body height (from `stateEstimation_0.csv`'s
  `positionTrue_2`, restricted to the jump-controller-active time window — not the IEKF-estimated
  `position_2`, per the estimated-vs-true gap documented above) and the commanded height for the run
  (decoded from the logged `obsInput__0` command channel by de-normalizing against the currently-
  configured checkpoint's `mean`/`var` CSVs — assumes the checkpoint hasn't changed since the run was
  recorded, since `params.yaml` doesn't record per-run provenance) are both annotated directly on the
  combined plot. Script kept in sync between `src/` and `install/` (same stale-copy hazard as
  `params.yaml` above — this is a plain Python script so no rebuild is needed, just re-copying).

### Open items carried into the next session
- Whether substep-level torque (not just the once-per-control-step target computation) can drift past
  the MOR bound within a 10ms window — genuinely unresolved, no substep-level telemetry exists to
  check it either way.
- Kd-gain-revert root cause (recovery-controller-teardown hypothesis) — unconfirmed, see above.
- Why `raisin_0.csv`'s logging phase relative to control decisions differs run-to-run — not
  diagnosed, though no longer load-bearing now that the plot script doesn't depend on it.
- Training-side action clipping (mentor's ask #2) — not started, see `claude/summaries/0805.md`.
- All previously-carried-forward items (RAISIN LICENSE scope, `params.yaml`'s install-dir
  camera-plugin edit surviving a future `raisin setup` reinstall, RustDesk unattended access, vision
  locomotion, the `robotHub_` joint-ordering assumption) remain untouched and still open.

---

## 2026-08-13 — New physics-based MOR + battery water-filling clip ported into
`raisin_jump_controller`, replacing the old flat-curve action clip; live `robot_state` battery
telemetry wired in (with a real dead-end found and fixed along the way); an always-live simulated
fallback added for sim testing; deployed against a fresh training checkpoint; several new open
questions surfaced (raidrive vs. training parameter mismatch, per-motor continuous current rating,
sim/real mode switching) — no real-hardware testing this session, everything validated in sim

Continuation of the `claude/summaries/0810.md`/`0811.md`/`0812.md` (training repo) newMOR work,
now ported to the deployment side. Full design discussion happened in this session's own
conversation (not separately documented) — this entry records what was actually built, tested, and
found.

### `robot_state` live battery telemetry — a real dead end found and fixed
Investigated whether `raiboJumpController` (running in-process inside `raisin_raibo2_node`) could
read real battery voltage/current at all. Confirmed via the RAIBO2 marathon paper
(`~/Downloads/RAIBO2_Highly_efficient_quadruped_robot_completing.pdf`) that the real hardware
measures **terminal voltage** (not EMF — confirmed by the paper's own `Ptotal = Vbat×Ibat` power
calc, which is only correct for the loaded/sagged reading) via a voltage divider + hall-effect
current sensor, sampled at 15kHz, transmitted at 2kHz over EtherCAT. Found the actual plumbing in
`raisin_master`: a real `Powerboard` EtherCAT device (`raisin_powerboard/powerboard.hpp`) feeds a
`RobotState` message (`voltage`/`current`/`max_voltage`/`min_voltage`/`max_current` fields,
matching `raisin_raibo2`'s own `params.yaml` top-level `max_voltage: 84`/`min_voltage: 64`/
`max_current: 45`) published on a topic literally named `"robot_state"` — confirmed via `strings`
on the installed binaries, not guessed.

**First subscription attempt failed silently — root-caused via a standalone probe, not by staring
at the code.** Built a `Subscriber<RobotState>` directly (constructed with `network=nullptr`,
bypassing `Network::createSubscriber()`'s normal call path, which always routes through
`Remote::Connection`-backed delivery meant for genuinely separate processes like `raisin_gui`) to
reach the title-keyed `raisin_shared_memory` ring buffer that `Publisher<T>::publish()` always
writes to unconditionally. Zero messages ever arrived (`msg_count` stuck at 0 across the whole
`raisin_jump_controller_0.csv` log, confirmed via `raisin_data_logger_convert_to_csv`). Wrote a
tiny standalone C++ program (not part of the package — a throwaway probe) that reads
`/dev/shm/pub___robot_state___{header,stats}` directly, bypassing all of this project's own code,
and found: `subscriber_count=1` (our subscriber *did* register) and `version`/`stats.publish_msg_count`
both actively incrementing at exactly **10.00 msg/s** (later independently corroborated by
`raisin_gui`'s own built-in Traffic panel, unprompted confirmation of the same number) — so the
publisher and the registration were both genuinely healthy. The actual break: `Subscriber<T>`'s
`startLocalListener()` dispatches via `triggerTask(taskId)` (routing through `Message`'s
`threadPool`/task-registration machinery), which is apparently only fully wired up inside
`Network::createSubscriber()`'s own call path — a direct construction skips that wiring, so the
callback never fires even though the underlying shared-memory delivery works. **Fix**: dropped
`Subscriber<T>` entirely; drive `raisin::SharedMemorySubscriber<T>` directly (a fully
self-contained, public, thread-pool-independent class — `readFront()`/`waitForNotificationTimeout()`)
with our own dedicated `std::thread`. Confirmed working: real messages arriving, `msg_count`
climbing continuously (955 within a few minutes), `[robot_state diag]` console prints showing real
timestamps. `raiboJumpController` also gained a proper destructor (`robotStateThreadRunning_.store(false)`
+ `robotStateSub_.shutdown()` + `.join()`) to stop this thread cleanly — the earlier version had no
destructor at all, a real use-after-free risk if the controller were ever unloaded while the thread
was still running.

**`robot_state`'s publish rate is 10Hz, not the paper's 2kHz** — confirmed live via both the
standalone shared-memory probe and independently via `raisin_gui`'s Traffic panel (10.00 msg/s,
unprompted match). Circumstantial evidence (a `Sensor_Display_Callback` profiling thread name found
in `/dev/shm`, plus the exact numeric match) points at `raisin_raibo2`'s own `params.yaml`
`sensor_display_rate: 10` throttling this specific topic for GUI display purposes, separate from
the raw EtherCAT-rate Powerboard read underneath — but this is **not confirmed from source**:
`raisin_raibo2`'s actual implementation (`raibo.cpp`) does not exist anywhere in this workspace,
only as a compiled binary from a `_release`-suffixed GitHub repo
(`raionrobotics/raisin_raibo2_release`, confirmed via `repositories.yaml`) — genuinely closed
source, not just unread. Judged acceptable regardless: battery voltage/EMF is a slowly-varying
quantity, doesn't need sub-100ms freshness the way joint position does.

Also confirmed (`joint_states`' own Traffic-panel rate, 1400-1800Hz, closely matching
`Controller::advance()`'s previously-measured ~1800Hz call rate) that RaiSim physics likely
integrates on nearly every `advance()` call in sim mode too, not just that `advance()` polls often
while state lags underneath — this directly informed the battery-simulation design below (see next
section).

### Physics-based MOR + battery water-filling clip implemented
Ported `raisim-gym-raibo2-main/robot/Raibo_MOR.hpp` nearly verbatim into `raiboJumpController`
(anonymous-namespace free functions: `currentToTorque`/`torqueToCurrent`/`copperLoss`/
`voltageTerms`/`reachableTorqueBounds`/`motorPowerRange`/`solveCurrentForPower`/`waterFillPower`,
operating on a new `ActuatorParams` struct), replacing the old flat ±80Nm/taper-to-30rad/s curve
(`morSaturatedTorqueAtSpeed()`, 2026-08-05) entirely. `advance()`'s clip now mirrors training's own
`raibotController::advance()` action-level clip exactly: stage 1 per-joint `reachableTorqueBounds()`
clip on the expected torque, stage 2 battery water-filling across all 12 joints (no pre-exclusion,
matching the training-side 2026-08-11 design) only if stage 1's result violates the pack's current
budget, then `pTargetApplied_` back-solved once — `p_target_` (raw) stays untouched, still feeding
"previous action" exactly as the network output, unchanged from the 2026-08-05 design decision.

**Voltage/EMF source — two-path design, decided directly from this session's own earlier
discussion:** live `robot_state` voltage when plausible (`>1.0V` — 0V means sim mode or no message
received yet, not a real reading), else an always-live simulated fallback. EMF for the
water-filling stage is back-derived from the live `(voltage, current)` pair when both are
plausible (`emf = V + I×R`, the model's own `V = emf − I×R` relation solved for `emf` — 
self-consistent with the same physics, not a separate guess); otherwise a fixed `battery_fallback_emf`
constant.

**Simulated battery fallback runs uncapped, not gated at the 100Hz policy rate.** New
`advanceSimulatedBattery()`, called at the very top of every `advance()` call (before the
`control_dt_` gate) — mirrors training's own `MotorModel::updatePower()` exactly (mechanical +
electrical demand from whatever torque/velocity `robotHub_` actually just integrated, solved
against a fixed `fallbackEmf_` for the implied pack current, terminal voltage from
`V=emf−I×R`), but evaluated at `advance()`'s own natural rate (~1400-1800Hz, per the `joint_states`
finding above) instead of once per 100Hz decision. Deliberately not gated the same way the
policy/clip block is: battery voltage sag has no trained-cadence assumption to respect, and running
it near physics resolution mirrors training's substep-resolution model far more faithfully than a
100Hz update would. Uses dedicated pre-sized scratch buffers (`battGc_`/`battGv_`), not the
100Hz-gated `gc_`/`gv_` the policy block owns, so the two update rates stay decoupled.

All new motor/battery constants (`motor_reduction_ratio` through `battery_fallback_emf`) added to
`params.yaml` as independently tunable fields — not hardcoded — matching training's `cfg.yaml`
`motor:` block by default.

Built and installed clean (`raisin build --type release --install raisin_jump_controller`);
confirmed via `strings`/`nm` and installed-file timestamps that both the binary and config actually
picked up each change, not just cached — this was checked explicitly after the `h_fixed`
stale-install bug from 08-05 cont.

### Deployed against a fresh checkpoint: `2026-08-12-22-34-50/full_20000.pt`
Switched from the old pipeline-validation checkpoint (`confused-sea-516`, `full_78000.pt`,
2026-08-01) to `raisim-gym-raibo2-main`'s `2026-08-12-22-34-50` run (the "reduced MOR" run —
`num_envs=400`, `driver_current_limit=37A`, `battery_current_max=39A`,
`basic_joint_speed` strengthened — see `claude/summaries/0812.md`, training repo), iteration
20000 — this run is still ongoing separately, not concluded; 20000 was just a convenient point to
pull a deployable checkpoint from. Exported via `pt_to_txt.py --checkpoint-dir ... --iteration
20000 --out-dir resource/jump_20260812_223450` (new directory, `jump_v1`'s old checkpoint left
alone for reference) — 297,868 weight/bias scalars, matching every prior checkpoint's count exactly
(same `[512,256,128]`, 257→12 architecture). Read this checkpoint's own archived `cfg.yaml`
`motor:` block directly before exporting — confirmed it matches the `motor_*`/`battery_*` values
already in `raisin_jump_controller`'s `params.yaml` exactly (37A/39A/77.5V), so no retuning was
needed to keep the deployed clip consistent with what this specific checkpoint was actually trained
under.

### Tested in sim: reduced current limits still jump
With the new clip live (simulated-battery fallback path, sim mode has no real Powerboard),
reducing `motor_driver_current_limit`/`battery_current_max` below the trained values still produced
a normal jump — `h_fixed=1.0` commanded, peak height landed at ~0.93-0.94m, jump form/quality
subjectively unaffected. Confirms real headroom exists to test with a more conservative current
budget than the trained 37A/39A if there's ever a want to reduce risk for an early real-hardware
test, without expecting the jump to break.

### Tested in sim: raising control rate alone does not work
Tried `control_dt: 0.01 → 0.001` (100Hz → 1000Hz) purely as a deployment-side experiment, keeping
the same 100Hz-trained checkpoint — motivated by curiosity about whether a faster control rate
would help, not by any specific hypothesis that it should work (flagged in advance as likely
out-of-distribution). Result: bad pitch, land, re-jump, terminate. Root cause confirmed, not just
suspected: the 6-frame observation history window (`kHistoryLen`, `updateObservation()`) is
trained-in at 0.01s/frame spacing (spanning 0-0.05s of real time) — at 0.001s the same 6 frames
span only 0-0.006s, so the velocity/orientation-change cues the network learned to read at 10ms
spacing arrive nearly flat between frames, badly out-of-distribution rather than just noisier.
Reverted to `control_dt: 0.01`, rebuilt, reinstalled, confirmed reverted in the installed config.
Getting a genuinely faster control rate to work would require retraining with a redefined history
window (more frames spanning a comparable real-time span at the new spacing — a new network input
dimension, not a fine-tune) — also touches `control_dt`/`simulation_dt` coupling and RaiSim's raw
`integrate()` throughput ceiling on the training side (same constraint flagged in
`claude/summary.md`'s 08-12 entry), and PPO `gamma`/reward-timescale retuning. Not pursued this
session — logged as a real future option, not attempted further.

### New open question: raidrive_app.yaml vs. training's motor parameters disagree
Reading `raisin_master/install/config/raisin_raidrive/config/raidrive_config/raidrive_app.yaml`
(the real motor driver's own datasheet config, headed "ILM 115x25 datasheet" — the exact motor
named in both the RAIBO2 paper and `Raibo_MOR.hpp`'s own comment) found real, unresolved
discrepancies against what training's `cfg.yaml`/this project's `Raibo_MOR.hpp` have been using:
`torque_const` 0.281 (raidrive) vs. `torque_constant` 0.311 (training); `rated_current` 14.1A vs.
11.95A; `R` 0.07 vs. `phase_resistance` 0.068 (close). The saturation fit coefficients (`I_to_tau0/
1/2`, i.e. `c0/c1/c2`) are identical between both sources, so that part is solid. Produced two
comparison plots to visualize the practical effect (`~/Downloads/torque_current_ours_vs_raidrive.png`
— joint torque vs. rotor current, both parameter sets side by side, matching the existing
`torque_current_handover.png` visual convention; also showed the two sources' handover-discontinuity
"jump" differs sign and magnitude: ours +2.36 Nm, raidrive's -0.18 Nm). **Not resolved this
session** — don't know which source is more authoritative, or whether the discrepancy matters
enough in practice to chase, given the saturation region (where both converge) is where the policy
actually spends most of its high-torque time.

### New open question: per-motor continuous current rating is 20A, far below what's been assumed
Same `raidrive_app.yaml` file: `cont_max_current: 20.0` A vs. `peak_max_current: 45.0` A — both
confirmed **per-motor** (the file describes one actuator, not the pack), not per-pack. Flagged a
real concern: training's `cfg.yaml` `battery_current_max: 45.0` (pack-level, shared across 12
joints via water-filling) numerically matches raidrive's *per-motor* `peak_max_current` exactly —
worth independently confirming this was never actually sourced from/confused with the per-motor
number rather than a genuine pack-level spec. Produced
`~/Downloads/newMOR_20A_vs_40A_emf_72_77.5_83.png` (both torque-speed envelopes overlaid, color =
EMF, linestyle = current limit) showing the practical effect: capping at the continuous 20A rating
roughly halves the achievable torque ceiling (~39.7 Nm vs. the ~71.7 Nm this whole project has
designed around at 40A) — though the envelope's *speed* range at reduced torque is barely narrower,
since the high-speed taper is purely voltage/back-EMF-limited, independent of the current cap.
**Not resolved**: how dangerous sustained (not just transient, jump-duration) current above 20A
actually is — a jump's high-current window is brief, not continuous, so the 20A *continuous* rating
may not be the operative constraint at all, but this hasn't been checked against any real thermal
/duty-cycle model.

### Also investigated: `RaiboSafetyController`, a real independent safety supervisor
Found (via demangled `nm`/`objdump` symbols, not headers — no header ships for this raibo2-specific
class, unlike the generic `SafetyController`/`DefaultSafetyController` base that `raisin_controller`
does expose) `raisin::controller::RaiboSafetyController`, which runs independently of whichever
behavior controller is loaded (`ControllerManager::advanceSafetyControllerOnly()` exists as a
distinct entry point) and exports a real `setJointSpeedLimit(double const&)` — near-certainly fed
from `raisin_raibo2`'s `params.yaml` `joint_speed_limit: 60` (rad/s), with a `" speed is above the
limit: "` log string and `HALT_MODE: ZERO_TORQUE` (a sibling params.yaml key) together suggesting a
genuine independent halt-to-zero-torque enforcement, separate from and in addition to our own MOR
clip. `joint_torque_limit: 70` (Nm) has **no matching evidence** — the literal string doesn't even
appear in the binary, and no `setJointTorqueLimit`-style symbol exists — genuinely unclear whether
torque has any equivalent independent backstop, or whether that params.yaml key is simply unused in
the current build (a pattern this project has seen before with stale-but-present config keys on the
training side).

### Open items carried into the next session
- **Sim/real mode switching not implemented.** Currently the voltage/EMF source is an *implicit*
  threshold-based auto-fallback (`liveVoltage > 1.0V` → trust telemetry, else simulate) — fine for
  sim-testing convenience, but the user flagged wanting an *explicit* switch for real deployment: if
  real telemetry is expected and silently drops out, falling back to a simulated/assumed voltage
  without any signal could be a real safety problem, not just a testing inconvenience. Needs a
  deliberate mode flag (and probably a loud warning/fault behavior on unexpected fallback), not
  just the current auto-detect. Not started.
- **No real-hardware testing yet at all** for the new clip — everything validated this session was
  either sim-mode (simulated battery, since sim has no real Powerboard) or the standalone
  shared-memory probe confirming the *subscription mechanism* works (with necessarily-zero sim
  values). Live, real (voltage, current) flowing through the actual clip has never been observed.
- raidrive vs. training motor-parameter discrepancy (torque_constant, rated_current) — unresolved,
  see above.
- Per-motor 20A continuous current rating vs. the ~37-45A this project has designed around — safety
  implication unresolved, see above.
- `joint_torque_limit: 70`'s enforcement path (or lack thereof) inside `RaiboSafetyController` —
  unconfirmed.
- `robot_state`'s 10Hz rate being tied to `sensor_display_rate` specifically (vs. some other
  explanation) — circumstantial, not confirmed from source.
- All previously-carried-forward items (RAISIN LICENSE scope, `params.yaml`'s install-dir
  camera-plugin edit surviving a future `raisin setup` reinstall, RustDesk unattended access, vision
  locomotion, the `robotHub_` joint-ordering assumption, substep-level torque drift within a 10ms
  window, Kd-gain-revert root cause, training-side action clipping/mentor's ask #2) remain untouched
  and still open.

---

## 2026-08-18 — Battery telemetry source made an explicit switch (`battery_source_real`),
checkpoint swapped to `2026-08-16-01-34-32/full_77000.pt`, a real stale-install bug caught via
direct log-file parsing, sim/real node-launch mode clarified

Continuation of the 08-10/08-11/08-12 (training repo) and 08-13 (this repo) newMOR/battery work.
All work this session was in `raisin_jump_controller`; no `raisim-gym-raibo2-main` source was
touched (only its `2026-08-16-01-34-32` checkpoint directory was read, to cross-check `cfg.yaml`'s
`motor:`/`h_start`/`h_max` block before exporting).

### Battery telemetry: implicit auto-fallback replaced with an explicit `battery_source_real` switch
The code already computed `emf = liveVoltage + liveCurrent * batteryResistanceTotal_` (from 08-13)
— exactly the formula wanted — but only behind an implicit `liveVoltage > kMinPlausibleVoltage_`
(1.0V) heuristic, silently falling back to the simulated model
(`advanceSimulatedBattery()`/`fallbackEmf_`) otherwise. This was the exact open item flagged at the
end of 08-13 ("a deliberate mode flag... not just the current auto-detect"). Design decisions made
(prose discussion, one topic at a time, per this user's established preference):
1. **Explicit `battery_source_real: false` bool switch**, `params.yaml` (lowercase `true`/`false`,
   this repo's convention, vs. training's `True`/`False`) — replaces the heuristic outright.
2. **No staleness/freshness check** on `robot_state` messages. User's reasoning: no other
   `robotHub_`-sourced signal this controller reads (joint angles, IMU) has one either, so singling
   out battery telemetry would be an unjustified asymmetry. The mechanism was explained (a
   `steady_clock` "last message" timestamp + max-age compare) in case wanted later, but not built.
3. **Sign convention of `robot_state.current`** (positive = discharging, matching
   `battery_current_max`/`min`'s convention) left unverified — flagged in `params.yaml` as a
   pre-real-hardware-experiment checklist item, not blocking.
4. **`robot_state.max_voltage`/`min_voltage`/`max_current` fields NOT read** — confirmed via
   `RobotState.msg` these exist but (a) have no regen/charge-limit counterpart to replace
   `battery_current_min` with, and (b) were judged (not confirmed from source — `raisin_raibo2` is
   closed-source) to just mirror `raisin_raibo2`'s own static `params.yaml` rather than compute
   anything live. Static `battery_current_min`/`max`/`battery_voltage_max` params kept as the sole
   source, unchanged.
5. **Simulated fallback stays in the code, gated to `battery_source_real:false` only** — both
   `advanceSimulatedBattery()`'s call and the `robot_state` subscriber thread's startup are now
   conditioned on the switch. The latter was an implementation call made without explicit
   discussion: in sim mode there's no real Powerboard to publish to it, so starting the thread would
   just idle it.

Implementation: `advance()`'s `supplyVoltage`/`emf` now branch directly on `batterySourceReal_`
instead of the old `telemetryPlausible` heuristic; `create()` gates `robotStateThread_` startup and
reads the new param; the logged diagnostic field was renamed `clip_telemetry_plausible` →
`clip_battery_source_real`. Built clean, installed (`raisin build --type release --install
raisin_jump_controller`), confirmed picked up.

### Verification methodology discussed, not automated
Walked through how to confirm live telemetry is actually arriving: the existing `robotStateLoop()`
console print (first 20 messages, then every 500th, with rate) and the data logger's
`robot_state_diag_voltage/current/msg_count` fields distinguish two failure modes — no messages ever
arriving (`msg_count` flat) vs. messages arriving but reading exactly 0 (`msg_count` incrementing,
values pinned at 0). Proposed an automatic one-time `RSWARN` if `battery_source_real:true` and no
message ever arrives within some window — **declined by the user**, consistent with the
no-staleness-check decision above.

Clarified `battery_fallback_emf` (77.5V) and the live-computed real-mode `emf` never blend or
cross-check — `battery_source_real` picks one code path wholesale. Flagged that this controller has
no `battery_voltage_min` param at all (only `battery_voltage_max`, unlike training's `cfg.yaml`,
which has both) — so there is currently no plausibility bound on the live-computed emf. Proposed
re-adding `battery_voltage_min` plus a one-time out-of-range warning — **also declined**.

Enumerated the full `raisin_jump_controller` `raisin_data_logger` row schema on request:
`p_target_`(19)/`p_target_applied_`(19)/`gc_`(19)/`gv_`(18)/`obsInput_`(257) plus 7 battery/clip
diagnostic scalars (`robot_state_diag_voltage/current/msg_count`, `clip_supply_voltage_used`,
`clip_emf_used`, `clip_battery_source_real`, `simulated_terminal_voltage`) — 340 scalars/row
including `time`, logged once per 100Hz-gated `advance()` tick. Flagged (not yet resolved) that
`simulated_terminal_voltage` now freezes in real mode since `advanceSimulatedBattery()` is gated
off — its meaning depends on which mode was active when a given log was recorded.

### Sensor meshes explained (visualization question, no code change)
User asked why a front camera and something on top appear when visualizing in sim. Traced
`raisin_raibo2`'s generated URDF
(`generated_raibo2_d455_front_livox_lidar_sensor_head_set_1.urdf`): `d455_front` (Intel RealSense
D455) at `xyz="0.270 0.0 0.16957"` on `TORSO` (front), `livox_lidar_0` (model `mid360`) at
`xyz="-0.0579 0.0 0.20932"` — the highest-z mount on the robot, i.e. genuinely on top. Also present:
`d430_front`/`d430_rear`, `boson_front` (thermal), `base_imu`, `flashlight`. These are the real
physical Raibo2's actual sensor payload, shared by every `raisin_raibo2`-hosted controller (e.g.
`blind_locomotion`), not something the jump controller added — it just inherits the same robot
description. Confirmed these are passive visual/collision geometry only: the camera *plugins* that
would actually simulate output are disabled (`plugin.d430.active_instances_at_start: []`,
`d455_front` removed from `modules:`), per the 08-01 segfault-on-controller-switch fix — nothing is
actually being computed for them.

### Checkpoint switched: `2026-08-16-01-34-32/full_77000.pt`
User-directed switch. Cross-checked the checkpoint's own archived `cfg.yaml` — `motor:` block and
`h_start`/`h_max` both match `raisin_jump_controller`'s `params.yaml` exactly, no retuning needed
(unlike the 08-13 switch, which also required none — two-for-two now). Exported via `pt_to_txt.py
--checkpoint-dir .../2026-08-16-01-34-32 --iteration 77000 --out-dir
resource/jump_20260816_013432` — 297,868 weight/bias scalars, same `[512,256,128]`/257→12
architecture as every prior checkpoint. `network_path`/`model_number` updated in `params.yaml`;
previous checkpoint directories (`jump_v1`, `jump_20260812_223450`) left in place. Rebuilt and
installed.

### Sim vs. real: clarified this is a `raisin_raibo2_node` launch-time argument, separate from `battery_source_real`
User asked where the sim/real switch lives "not the battery, the mode itself." Confirmed via
`raisin_up.sh` (`./install/bin/raisin_raibo2_node real`) and `strings` on the binary (contains
`"real"`, `"real robot: "`, `"Interface name: "`) that this is a positional CLI argument to the node
executable, not a config value — `real` triggers EtherCAT/Powerboard hardware discovery, no argument
is sim mode (RaisimUnity/simulated physics). Entirely independent of `battery_source_real`; the two
need to move together for a meaningful real-telemetry test (the real node without
`battery_source_real:true` never uses the real reading it has; `battery_source_real:true` without
the real node has no real reading to read).

### Real bug caught: `battery_source_real:true` never actually took effect in a user-run test, due to a stale install
User ran `raisin_raibo2_node` with no argument (sim mode) after editing `src/config/.../params.yaml`
to `battery_source_real: true`, and asked whether `robot_state` voltage/current were "steadily 0" in
the resulting log
(`log/raisin_data_logger/raibo2/raibo2_2026-08-18-14-48-45/log_1.raisin_data`).

The prebuilt `raisin_data_logger_convert_to_csv` tool (`DataReader::exportToCsv()`) was unusable for
this — ran clean (exit 0) against the whole log directory but only ever printed "Data length does
not match with the label" (14,881 times) and wrote no CSV anywhere findable. Not investigated
further (closed-source binary) — instead parsed the raw `.raisin_data` file directly: confirmed by
inspection it's a plain-text format, one header line per data-group (`<idx>,0,<groupname>,
label1[dim],...`) declared once, then per-row lines `<idx>,<seq>,<timestamp>,val1,val2,...`
multiplexing every registered group's rows together in one file by arrival order —
`raisin_jump_controller` is group index 4 in this log. A small standalone Python parser (filtering
rows starting with `4,`, reading the fixed 7 trailing fields) answered the question directly,
matching this project's established pattern of writing a standalone probe when a prebuilt tool
doesn't cooperate (same pattern as 08-13's shared-memory probe for `robot_state`).

**Result**: `robot_state_diag_voltage`/`current` were `0` in all 5,377 real data rows, as the user
suspected — but critically, `clip_battery_source_real` was **also `0` (false) in every row**,
meaning `battery_source_real:true` was never actually engaged during this run at all.

**Root cause, confirmed via timestamps**: `install/config/raisin_jump_controller/config/params.yaml`
was last written at 14:47:35 (from the earlier checkpoint-swap rebuild this session,
`battery_source_real:false` at that point); the user's source edit to `true` landed at 14:48:29; the
log run started at 14:48:45 — after the source edit, but the installed config was never
rebuilt/reinstalled in between, so the running controller silently used the stale `false` copy. Same
class of bug as the `h_fixed` stale-install issue from 08-05 — a source-only `params.yaml` edit does
not take effect until `raisin build --type release --install raisin_jump_controller` reruns.

**Not yet fixed**: `install/`'s copy still reads `battery_source_real: false` as of session end — a
rebuild+install was offered but not done (the user moved on to asking about the sim/real
node-launch switch instead). This must happen before any log is treated as evidence about real-mode
telemetry.

### Open items carried forward
- `install/config/raisin_jump_controller/config/params.yaml`'s `battery_source_real` still stale
  (`false`) — needs `raisin build --type release --install raisin_jump_controller` before the switch
  means anything at runtime.
- Current sign convention (`robot_state.current`, positive=discharging assumption) still unverified
  against real hardware.
- `robotHub_` joint-ordering assumption (flagged since 08-05) still unconfirmed.
- No plausibility bound on the live-computed real-mode `emf` (no `battery_voltage_min` param in this
  controller) — raised, user declined adding a check for now.
- `simulated_terminal_voltage`'s meaning now depends on which mode was active when logged (frozen in
  real mode) — raised, not resolved.
- raidrive vs. training motor-parameter mismatch, per-motor 20A continuous current rating vs.
  ~37-45A design assumption, `RaiboSafetyController` torque-backstop uncertainty, RAISIN LICENSE
  scope, RustDesk unattended access — all still open from prior sessions, untouched this session.
- No real-hardware testing happened this session — everything was sim-mode investigation and log
  analysis.

---

## 2026-08-24 — Battery pack-level water-filling removed from `raisin_jump_controller`'s action clip
(matching the training repo's own 08-19 removal); MOR/battery parameters synced to the
`2026-08-22-04-59-53` training run; checkpoint deliberately NOT switched, creating a known,
documented mismatch — no real-hardware testing, code-only session

Direct instruction from the user: the training repo's `raibotController::advance()` had already had
its battery water-filling stage removed (08-19, see `claude/summary.md`'s 08-18/19 entry — the
per-joint MOR clip stayed, only the pack-current correction stage was disabled), and the most recent
training run built on that (`2026-08-22-04-59-53`). This session ported that same removal to the
`raisin_jump_controller` deployment side and resynced its MOR physics parameters to that specific
run — explicitly scoped by the user to touch only the battery-limit clipping and MOR parameters, not
`CMakeLists.txt` or any other core scaffolding.

**`raibo_jump_controller.cpp`/`.hpp`**: `advance()`'s action clip previously ran two stages — stage 1
(per-joint `reachableTorqueBounds()`, unchanged) then stage 2 (battery pack-level water-filling,
correcting stage 1's result whenever the implied pack current violated `battery_current_min/max`).
Stage 2 is now gone entirely — not just disabled/commented, actually deleted, along with every free
function that existed solely to serve it: `motorPowerRange()`, `solveCurrentForPower()`,
`waterFillPower()`, `PowerQuadratic`/`motorPowerQuadraticAt()`/`evalPowerQuadratic()`,
`powerSegmentBoundaries()`, and the `PowerRange` struct (confirmed via grep that nothing else called
any of them). `currentToTorque()`/`torqueToCurrent()`/`copperLoss()` were kept — still consumed by
`reachableTorqueBounds()` (stage 1) and `advanceSimulatedBattery()` respectively. `pTargetApplied_`
is now back-solved directly from stage 1's `clippedTorque`, no intervening correction.
`batteryCurrentMin_`/`batteryCurrentMax_` members and their `param_("battery_current_min"/"_max")`
reads in `create()` were removed too — they had no other consumer once stage 2 was gone (unlike the
training repo, this controller has no `basic_battery_limit`-style soft reward to keep them alive
for). `emf`/`supplyVoltage` computation in `advance()` is unchanged — `supplyVoltage` still feeds
stage 1's clip, and `emf` is still computed and logged (`clip_emf_used`) purely as a diagnostic now
that its only consumer (stage 2's demand-bound check) is gone; the data-logger schema
(`initializeAnotherDataGroup()`/`append()` field list) was left untouched on purpose, to not break
existing log-reading tooling (`torque_speed_plot.py`) that assumes a fixed column layout.

**`config/params.yaml`**: `motor_phase_resistance`/`motor_phase_inductance`/`motor_torque_constant`/
`motor_rated_current`/`motor_driver_current_limit`/`battery_resistance_total` updated to match
`raisim-gym-raibo2-main`'s `data/raibot2_vertical_jump/2026-08-22-04-59-53/cfg.yaml` `motor:` block
exactly: `0.07`/`0.0003`/`0.281`/`14.1`/`45.0`/`0.1216` (the last being
`battery_resistance_cells(0.12) + battery_resistance_fuse(0.0016)`, i.e. the training repo's 08-21
resistance correction — see that repo's own `claude/summary.md` 08-21 entry). These are exactly the
raidrive-firmware-matched values from the training side's 08-20 characterization pass (see this
file's own 08-13/08-20 entries above for the discrepancy that motivated that pass), now finally
carried over to the deployment side. `battery_current_min`/`battery_current_max` entries were deleted
from the file (no longer read by any code path).

**Deliberate, documented mismatch — checkpoint NOT switched**: `network_path`/`model_number` still
point at `2026-08-16-01-34-32/full_77000.pt` (the 08-18 checkpoint switch), which was NOT re-checked
against the user's instruction — only the MOR/battery *clip* parameters were asked to change. That
checkpoint's own archived `cfg.yaml` `motor:` block predates the training repo's 08-20/21
corrections (old `phase_resistance`/`torque_constant`/`rated_current`/`driver_current_limit`/
`battery_resistance_cells` values, confirmed via a direct diff of the two runs' archived cfg.yaml
files). This means the MOR clip's physics are now intentionally more accurate/current than the
motor model the deployed network was actually trained under — flagged explicitly in both
`params.yaml`'s header comment (`network_path`'s own comment block) and in this project's Claude
memory system, not silently left as a latent inconsistency. Judged acceptable because the MOR clip is
a deployment-side safety envelope, not part of the trained policy itself — tightening/correcting it
independently of which checkpoint's weights are loaded is a reasonable thing to do, but worth
revisiting if the checkpoint is ever advanced past this one (re-check whether the *new* checkpoint's
own archived motor: block still needs a separate sync, same as this session did for
`2026-08-16-01-34-32`).

**Build verification**: `raisin build --type debug raisin_jump_controller` — clean, zero warnings or
errors (checked explicitly by forcing a rebuild of the touched `.cpp` and grepping for
`warning|error`). `CMakeLists.txt`/`release.yaml` untouched, per the user's explicit scope
instruction.

**Open**: no real-hardware or even sim/`raisin_gui` testing of this session's changes yet — purely a
source-level edit + clean-build verification. Whether the now-parameter-only-per-joint clip (no pack
current backstop at all on the deployment side) still keeps the robot within a safe current draw in
practice is unverified — the training side's own `basic_battery_limit` soft reward is the only thing
now discouraging excessive battery current, and it only shapes *training*, not deployment; deployment
has no equivalent soft or hard pack-current safeguard left at all after this change. The
checkpoint/motor-parameter mismatch documented above is unresolved (by design, not oversight) and
should be re-examined whenever the deployed checkpoint next changes. All previously-carried-forward
items (RAISIN LICENSE scope, `robotHub_` joint-ordering assumption, raidrive vs. training parameter
mismatch — now largely resolved on the deployment side by this session's sync, but the *training*
repo's own cfg.yaml vs. raidrive_app.yaml reconciliation history should still be treated as the
authoritative record — per-motor 20A continuous current rating, `RaiboSafetyController` torque
backstop, RustDesk unattended access) remain open, untouched this session.
