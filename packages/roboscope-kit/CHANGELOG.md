# Changelog

Platform-only release notes from earlier versions are omitted; other changes relevant to the Kit are retained.

## Unreleased

### Added

- Opt-in LIBERO diagnostic replay (`roboscope replay libero <suite> --replay-manifest <file>`, `roboscope_kit.runtime.benchmarks.libero.replay`): work items may supply a SHA-256-verified custom initial state (`init_state`: `.npy`/`.npz`/`.hdf5` path + index), per-item `settle_steps` (including `0`) and `max_steps` overrides, and a SHA-256-verified Policy-free `action_tape` (preserving `float32`/`float64` precision through `env.step`). Adds `--no-render` to run LIBERO's headless `ControlEnv` without OpenGL/EGL or camera rendering for tape replay. Every record and result produced with any diagnostic option is marked `diagnostic: true` (with `diagnostic_reasons` and `final_state` digests), written to `diagnostic_result` without `official_result`, and refused by official aggregation (`LiberoBenchmarkAdapter.aggregate`, `LiberoPlusBenchmarkAdapter.aggregate`, `aggregate_standard_results`) and shard merging (`roboscope merge`, `merge_shard_results`). Default `roboscope eval` behavior is unchanged.
- LIBERO-Pro2.0 (`roboscope eval libero_pro_2`, protocol `libero-pro-2-v1`): the held-out test split of LIBERO-Pro2.0, 339 task-perturbation instances (BASE, 22 static and 20 runtime perturbations of eight held-out LIBERO tasks) in four suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`), 30 seeded episodes each from initial state 0. `benchmarks/libero_pro_2/build-runtime.sh` builds the pinned upstream commit with its checksummed Git LFS assets and checks every BDDL file against the task manifest; the worker reproduces one upstream evaluation session per episode and sends the Policy the instruction in force at every step. `--trace` and `--videos` are supported.
- `examples/xvla/xvla_lerobot_policy.py`: a LeRobot X-VLA Policy (`lerobot/xvla-libero`) for LIBERO-Pro2.0 that follows upstream's reference xVLA runner, with per-episode seeded noise; `examples/xvla/libero_pro_2/` runs the same model through upstream's evaluator and pairs its episodes with the Kit's.
- Add VLA-Arena (`vla_arena`, protocol `vla-arena-v1`) benchmark integration covering all 11 upstream suites across 3 difficulty levels (170 tasks, 1,700 episodes), including `ArenaChunkCameraGate` for lossless chunk-level render gating on `robosuite==1.5.1`, deterministic `RandomizationError` reset retries, upstream scoring (default seed `7`, `safety_hazard_avoidance` cost scaled by `0.05`, optional `cost <= 10.0` gating with `safety_cost_gating`, `safe_success_rate` always reported), equal-weight level aggregation, shard result reduction, video recording support, the `examples/vla_arena_openvla_oft/` public Policy example with SHA-256 checkpoint downloader and native parity comparison script, and drift gates: a SHA-256 list of all 794 upstream protocol files checked by the build, `roboscope check` and every Worker, and a fully hashed runtime lock.
- Add LIBERO-Max (`libero_max`, protocol `libero-max-v1`) paired dynamic robustness benchmark integration for both frozen tracks (`max8000`: 8,000 pairs, `lite`: 800 pairs). Each case runs upstream LIBERO-MAX's own episode, intervention and pair-validity code in its source-isolated substrate (LIBERO-plus `4976dc30`, LIBERO-PRO `2b910b5b` with the pinned dataset files), replays the Base arm's action chunks exactly until the change, passes the case's `policy_seed` and a `query_interval` negotiated from `PolicyCapabilities.supported_action_chunk_sizes` (default 16) to the Policy, and reports complete-denominator paired metrics (`base_sr`, `dynamic_sr`, `sr_drop_pp`, `conditional_regression_rate`) with lossless shard reduction. Drift gates: SHA-256 lists of the 29 upstream files and the 670 LIBERO-Pro task files, checked by the build, `roboscope check` and every Worker, and substrate source revisions checked by `roboscope check`.
- Interactive Policy protocol (`EpisodeControl("wait" | "observe" | "finish")`, `ActionChunk.observe_images`, `Observation.metadata`, `Policy.poll()`, `Policy.episode_outcome()`, and `PolicyCapabilities.interactive_benchmarks` / `max_workers_per_replica`) for asynchronous multi-turn Robot-Use Agent (RUA) Policies whose tool calls drive simulator steps directly. `RoboDojoBenchmarkAdapter` wires `--interactive-policy` (`ROBOSCOPE_ROBODOJO_INTERACTIVE=1`), forces `envs_per_worker=1` for interactive Policies even under `--eval-mode fast` while keeping `fast_reset` and `fast_render_warmup_frames`, `InferencePool` skips the CUDA MPS attach requirement for interactive CPU/API-driven Policy replicas while still passing MPS client env to replicas and Workers, and `BenchmarkAutotuneController` enforces `max_workers_per_replica` during diagonal `K`/`G` scaling (`K=1, G=1 -> K=2, G=2`).
- Interactive Policy support for LIBERO, LIBERO-Plus, and LIBERO-Pro (`interactive_benchmarks` allowlist, `--interactive-policy` worker loop, `ChunkCameraGate.render_current()` for zero-step on-demand RGB capture on `EpisodeControl("observe")`, and robot kinematics metadata in `Observation.metadata["libero_kinematics"]`).
- `examples/hexashell/`, `examples/pyrua_lean/`, `examples/fast_rua/`, and `examples/pear/`: thin, model-agnostic RUA Policy adapters — wrapping unmodified `HexaFuture/HexaShell`, `DAGroup-PKU/PyRUA-Lean`, and `roboterax/Fast-RUA` (RoboDojo `arx_x5` / `arx_x5_randomized` with SAM3 and on-demand RGB-D capture), plus a standalone PEAR / TurboRUA protocol and controller adapter (`examples/pear/` for LIBERO / LIBERO-Plus / LIBERO-Pro with `ActionChunk(observe_images=False)` + `EpisodeControl("observe")`), each with one-command `install.sh` under `~/.roboscope` and CLI-only flags.

### Performance

- General RoboDojo simulator and Kit runtime optimizations for RUA workloads (zero model-specific patches; stratified cleanly across `--eval-mode strict` and `--eval-mode fast`; verified on Colab NVIDIA L4 24 GB with RoboDojo `a2bf7a7e`):
  - **Protocol-level on-demand visual capture (`ActionChunk(observe_images=False)` + `EpisodeControl("observe")`)**: during closed-loop motion trajectories, `_state_only_raw` suppresses `obs_manager.capture_manager` to return exact upstream joint/EE/gripper state without GPU→CPU camera readback or 2.76 MB frame IPC; `--eval-mode strict` renders every step exactly once (reusing the already-rendered camera buffer on `EpisodeControl("observe")` to avoid double-rendering and match native RTX pixel noise floor), while `--eval-mode fast` skips intermediate RTX renders and flushes `fast_render_warmup_frames` (`3`) renders before each on-demand `get_obs()`.
  - **Disable unused native `ffmpeg` video streams (`ROBOSCOPE_ROBODOJO_SKIP_VIDEO=1`)**: Kit's RoboDojo Worker skips upstream's 3 per-worker `libx264` `ffmpeg` encoders when native scratch videos are discarded (`0` `ffmpeg` processes per worker).
  - **Cross-task persistent warm Isaac Sim Worker (`persistent_simulator: true`, `persistent-worker.patch`; enabled in both `strict` and `fast`)**: keeps one warm `SimulationApp` alive per Worker across tasks over a Unix control socket, replacing `~31–36 s` cold process restarts with `~0.16 s` stage swaps and clean `SimulationContext`/`Replicator`/CUDA teardown.
  - **Per-worker Vulkan shader cache isolation & high-density `K=4` scheduling (`worker.py`, `queue.py`, `autotune.py`, `simulator_start_slots: 4`; enabled in both `strict` and `fast`)**: seeds an isolated `driverShaderCachePath` per concurrent Worker from the canonical warm `GLCache` (eliminating NVIDIA `GLCache` lock contention that caused 12-core RTX shader recompilation hangs at `K >= 4`), balances single-wave multi-worker batches evenly in `WorkQueue.claim_batch`, and guards `autotune` against spawning redundant replicas beyond pending items.
  - **Per-step `RewardManager` pose/polygon cache & fast rigid-body Fabric/CPU PhysX pipeline (`fast-rigid-physics.patch`, `fast_rigid_physics: true`)**: caches repeated per-step object pose/polygon lookups in `Func_Parser` and fast-paths CPU joint-target writes across all tasks (`strict` + `fast`); under `--eval-mode fast` only, enables `use_fabric=True` + `overwrite_gpu_setting(0)` on pure rigid-body tasks (43/55) to eliminate per-substep USD writeback (`65.6%` of step time) while automatically preserving the upstream GPU PhysX path on all 12 Garment/Fluid/Articulation/Deformable tasks.
  - **Combined L4 verification across unmodified `HexaShell` & `PyRUA-Lean` (strict parity audit across all 6 physics categories + full-length real long-run speedup):**
    - **6-category strict/fast parity (`PyRUA-Lean`, 3 cameras `head`/`left_wrist`/`right_wrist`, `t0..t3`, `K=1` + `K=4` 4 layouts):** `strict` matches native `0.000000 mm` / `0.0000000 rad` across pure rigid (`cover_blocks`, `make_toast`), dynamic conveyor (`match_and_pick_from_conveyor`), articulation (`store_laptop_and_headphones`), garment cloth (`fold_clothes`), and all 4 `K=4` workers, and `0.221 mm` on nondeterministic fluid (`pour_liquid_into_cup`, below native repeat variance `0.614 mm`); after deduplicating `render_for_capture()`, `strict` 3-camera pixel MAE (`head 0.39–0.49`, `lw 0.31–0.42`, `rw 0.29–0.43`, `p95=1, max=20, >10 0.01%`) sits directly on the native repeat noise floor (`head 0.39–0.53`, `p95=1, max=20, >10 0.01%`). `fast` matches step counts identically across all 6 categories (`0.000439 mm` on pure rigid, `0.000000 mm` auto-fallback on articulation/cloth, `0.350 mm` on fluid; 3-camera MAE `1.66–2.65/255`).
    - **Full-length real long-run speedup on one 24 GB L4 (zero extrapolation, `0` excluded, `0` `ffmpeg`):**
      - 20-ep 5-task pure simulation (`cover_blocks`, `make_toast`, `align_blocks`, `store_laptop_and_headphones`, `fold_clothes`; `1,675` steps): native `K=1` `1,001.15 s` → `strict K=4` **`400.75 s` (`2.50×`, `16.8 GiB`)** / `fast K=4` **`262.99 s` (`3.81×`, `16.5 GiB`)**.
      - 24-ep 3-task with 24 s/ep simulated LLM think (`576 s` serial LLM wait, `1,299` steps): native `K=1` `1,469.69 s` → `strict K=4` **`508.79 s` (`2.89×`, `16.0 GiB`)** / `fast K=4` **`430.73 s` (`3.41×`, `15.9 GiB`)**.

## 0.15.0b1 - 2026-12-14

### Added

- RoboDojo honors `PolicyCapabilities.observation_strides`: `observe()` receives every Nth control-step observation (default 1), and `examples/xpolicylab` gains `--observation-stride`. Skipped intermediate steps still call `obs_manager.render_for_capture()` every step to preserve RTX temporal state while omitting unused GPU-to-CPU readbacks, deep copies, and native video frame writes.
- RoboDojo re-evaluates layouts abandoned after a PhysX break or unstable reset (up to three passes per shard), watches simulator logs for Vulkan `ERROR_OUT_OF_DEVICE_MEMORY` and CUDA MPS teardown hangs (`Wait for external semaphore failed`, `CUDA libs are present, but no suitable CUDA GPU was found`) to classify hangs as OOM and scale down concurrency, and gates concurrent simulator launches per GPU through `simulator_start_slots` (default 2) and optional `simulator_start_free_gpu_mib` (default 0).

### Changed

- Pin RoboDojo to `a2bf7a7e` and its asset dataset revision `72891601` (the previous asset revision is no longer published). Removed the obsolete `async_video` switch and patch (upstream now writes videos on a background thread itself). Rebuild RoboDojo runtimes; results are not comparable with the previous pin.
- RoboDojo episodes that raise inside the simulator count as failed episodes (recording `error` in metadata), and layouts RoboDojo still does not evaluate after three passes are excluded rather than failing the run (`excluded` in `result.json`, `result.excluded_episodes`, and shard merges; success rates count evaluated episodes only). Other benchmarks still fail if a Worker returns fewer records than expected.

### Performance

- Speed up `roboscope build robodojo` cold builds by **2.68×** on Colab L4 (`1,937.2 s → 722.6 s`, `roboscope check robodojo` passed, 15,018/15,018 assets SHA-256 verified, identical 302-line `pip freeze`) and cut weak-network small-file download time by **8.1×** (250 ms RTT / 20 Mbps: `82.3 s → 10.2 s` on 300 <1 MiB files, 600 → 10–35 TLS connections; shallow submodules `167 s / 360 MB → 80 s / 162 MB`):
  - `benchmarks/robodojo/download_assets.py`: resolve deduplicated LFS blobs 100 at a time via the Git LFS batch API (`POST .../info/lfs/objects/batch`) over per-thread keep-alive HTTP(S) connections (default 32 workers, wired to `roboscope build -j`/`--jobs`), automatically refreshing expired signed URLs and falling back to per-file `/resolve/` with keep-alive when a mirror/server lacks LFS batch support.
  - `benchmarks/robodojo/build-runtime.sh`: launch asset downloads immediately after source checkout in parallel with Miniforge/Conda/pip (`229.3 s` background vs. `1,317.2 s` serial, hidden behind env install), fetch each submodule's pinned commit shallowly (`--depth 1`), and pass `--no-fetch` to upstream's `submodule update --remote`.
- `--cuda-mps` also runs RoboDojo's simulator Workers under the run's CUDA MPS daemon (manifest default `simulator_cuda_mps: true`), recording `cuda_mps.simulator_workers` in `result.json`. Other benchmarks still attach only Policy replicas.
- Enable RoboDojo's pixel- and physics-equivalent optimization stack by default in `benchmark-manifest.json` and `build-runtime.sh`:
  - `headless_experience` (`roboscope.headless.exact.kit`): preserves exact RTX, Fabric and PhysX settings while removing the unused 1280 × 720 editor viewport and GUI extensions, cutting Vulkan↔CUDA MPS preemption.
  - `deferred_batch_planner`: lazily constructs each arm's `CuroboPlanner` (and batch planner) on first `ik_solver`/`planner` lookup, eliminating cuRobo startup warm-up and VRAM for joint-position Policies while constructing identically on demand for end-effector Policies.
  - `compact_physx_buffers`: sizes PhysX GPU buffers for one table with per-step overflow checks (audited across all 54 tasks, <= 15.2% peak utilization, 0 overflows).
  - `bbox-cache.patch`, `unpaced_render`, `control_state_reuse`, `fast-inner-loop.patch`, and horizon-first shard ordering (`TASK_STEP_LIMITS`).
- Add benchmark-agnostic runtime scheduling (`WorkQueue.update_schedule` / `claim_batch` + `WorkerLoop.run_batch` + live orchestrator duration tracking seeded from `run_cache` `task_seconds`) combining Online LPT (`queue/schedule.json`, p75 fallback for unmeasured groups), live running-age straggler work-stealing, and `align_to`-preserving Guided Self-Scheduling. Wired into RoboDojo (`episode_shard_size: 1`, `group_id=task`, `max_episodes_per_launch: 10`), cutting cold 144-ep `arx_x5_randomized` evaluation time from `3,813.3 s` to `3,410.8 s` (−10.6%, last-worker tail `368.9 s → 24.0 s`, mean worker idle `459.9 s → 74.1 s`, `2.52×` vs. `strict` at identical `34/144` successes) and warm `--run-cache use` 126-ep `arx_x5` evaluation time from `2,480.4 s` to `2,262.5 s` (last-worker tail `260.7 s → 14.0 s`, `4.03×` vs. `main`).
- Add opt-in RoboDojo `--eval-mode fast` optimizations (`--eval-mode strict` unchanged; zero model code changes), delivering `4.03×` eval-time speedup vs pre-optimization Kit `main` on 126-ep `arx_x5` (`--run-cache use`, `2,262.5 s`, `31/126` vs `32/125`, `92.0%` exact match vs `strict`, McNemar *p* = 0.75 vs `strict` / 0.77 vs `main`; `3.68×` / `2,480.4 s` cold `--run-cache off`, `33/126`, *p* = 1.00) and `2.45×` vs `strict` across all 54 tasks (646 paired episodes at `N=3`, Δ = −0.15 pp, *p* = 1.0000; validated post-fix at `N=10` across all 54 tasks / 538 paired episodes: `125/538` vs `130/538`, Δ = −0.93 pp, 95% CI [−4.18, +2.32] pp, McNemar *p* = 0.6530, `47.30 steps/s` steady on `arx_x5`):
  - `fast_envs_per_worker` (default 10): batched per-worker evaluation (`eval_one_episode_batch`) with automatic single-env retry for missed layouts and `--episodes`-clamped autotune probes (auto-capped to `--episodes` on smaller runs and to `5` on `_random` tasks by upstream RoboDojo).
  - `fast_reset` (default `true`): keeps the 10 pre-settle `render()` frames, all 300 stability-check steps, and all 200 post-stability settle physics steps (`198` unrendered + `2` rendered) plus 14 `render_for_capture()` warm-up frames (26 total reset renders vs. 250 in `strict`, eliminating 40 discarded reset `get_obs()` readbacks while preserving Step 0 lighting, textures, and cloth/fluid meshes).
  - `fast_render_warmup_frames` (default 3, 4-frame window, configurable in `benchmark-manifest.json`): renders the last `w` intermediate steps before each observed step so RTX denoising converges, automatically rendering 100% of steps for high-frequency Policies (`stride <= w + 1` or short chunks).
  - PyTorch TF32 in `examples/xpolicylab/xpolicylab_policy.py` when `eval_mode == "fast"` (`--no-tf32` CLI flag opts out).

### Fixed

- `roboscope eval` live progress UI: read `autotune/selection.json` (`status: "complete"`, top-level `k`/`g`) and stop scanning probe directories once `manifest.json` exists so the autotune stage marks complete instead of overriding evaluation; count `excluded_episodes` toward completion progress and hide `ETA` once finished; reflect `worker-oom-scale-down` concurrency drops live in the Config line; proxy `sys.stderr` while the TTY dashboard is active so runtime notices print cleanly above the frame without leaving ghost borders; emit compact periodic plain-text progress lines on non-TTY streams; and avoid inflated `steps/s` spikes when re-attaching `MultiHostEvalDashboard` to an in-progress run.

## 0.14.0 - 2026-12-13

### Added

- `roboscope eval` accepts `--autotune` to explicitly request K/g autotuning and clear any earlier `--concurrency` and `--replicas` flags (last scheduling flag wins, so wrapper scripts with fixed defaults can opt into autotuning with a trailing CLI flag).
- `roboscope build` renders a live zero-dependency ANSI/Unicode progress dashboard on interactive TTYs (benchmark header, mirror/concurrency summary, stage checklist with elapsed timers, animated spinners, smooth per-file download progress bars with transfer speed, ETA, stream count, resume indicators, SHA-256 verification progress, and a rolling log tail, while saving the full raw output to `<install-dir>/.roboscope-build.log`). Non-TTY streams, CI, `NO_COLOR`, `TERM=dumb`, `--json`, and `-v`/`--verbose` cleanly fall back to plain output. `roboscope build --hosts` renders a live multi-host status dashboard on interactive TTYs.
- Added `roboscope_kit.build_fetch`, a concurrent resumable HTTP downloader with multi-connection `Range` chunking (default 8 streams, configurable via `-j`/`--jobs 1..16` on `roboscope build` and forwarded with `--hosts`), chunk-level `.part` + `.part.meta.json` persistence, automatic fallback to single-stream `Range` resume when a server ignores byte ranges, SHA-256 verification, mirror fallback, and batch parallel file fetching.
- Wired concurrent resumable downloads and live build progress into the asset-heavy benchmark build scripts (`robotwin`, `libero_plus`, `libero_pro`, `rlbench`, `robocasa`, `robocasa365`, `roboinf`, `maniskill`, and `robodojo`), upgrading `libero_pro` (320 task files), `rlbench` (18 PerAct task archives), `robocasa365` (6 archives), `robotwin` (3 archives), and `roboinf` (3 archives) from serial downloads to concurrent resumable batches.
- `roboscope eval` renders a live zero-dependency ANSI/Unicode progress dashboard on interactive TTYs showing the benchmark/suite header, K/g configuration, stage checklist (Policy load, autotune candidate probing, Worker startup, episode evaluation), episode progress bar with ETA and resume indicator, live success rate, total steps, and throughput (`steps/s`). `roboscope eval ... --hosts` renders a live multi-host dashboard with an aggregate bar and per-shard progress bars. Non-TTY streams, CI, `--json`, `NO_COLOR`, and `TERM=dumb` keep plain text output unchanged.
- `roboscope eval --videos none|all|failures|successes` and `--max-videos N` also work for RoboTwin, RoboCasa GR-1 Tabletop and RoboCasa365, with the LIBERO naming: `<output-dir>/videos/<record_id>--<success|failure>.mp4` and the video's path in the record's `metadata.video`. RoboTwin keeps its native head-camera ffmpeg recording (the `ffmpeg` executable must be on `PATH`, checked before the Policy loads) and RoboCasa GR-1 encodes the frames StarVLA's recorder used with PyAV as the episode runs; both write every episode to a temporary file and keep or delete it by the outcome and the cap, and a video whose encoder failed is never kept. RoboCasa365 encodes the frames its native recorder used on a background thread. RoboTwin central rendering still refuses videos before the Policy loads.

### Fixed

- ManiSkill CLI summaries keep return-only episodes out of the success denominator, including multi-suite and multi-host totals. The JSON summary includes the success-scored and return-only episode counts when available.

- LIBERO, LIBERO-Plus and LIBERO-Pro: every episode starts from the same scene as in native serial evaluation, whichever Worker runs it and for every concurrency, shard, `--resume`, `--tasks`, `--episodes` and `--repeats`. Workers share the RNG state each reset leaves in `worker-state/libero-reset-history/` and restore it, replaying resets only for states no Worker has reached; episodes that needed this record `replayed_resets`, `reset_replay_s` and `reset_history_restored` in their metadata, and `result.json` totals them under `official_result.runtime_metrics`. Reduced and resumed LIBERO runs no longer warn that they may not reproduce the full evaluation's episodes.

### Performance

- RoboTwin loads each robot visual mesh once per Worker process and gives later scenes a clone of it, so an episode no longer reloads the robot after the render cache is cleared (about 6 s per episode for aloha-agilex on an L4). Images, results and steps are unchanged, and the render cache is still cleared on the same schedule. Rebuild existing runtimes to enable the updated launcher.

## 0.13.0 - 2026-12-10

### Added

- Experimental LIBERO failure attribution: `roboscope eval` accepts experimental `--trace` and `--repeats N` flags (also supported as LIBERO manifest defaults `trace: true` and `repeats: N`; other benchmarks refuse them before Policy load, autotune probes keep them off, and `--quick-test` enables them only when explicitly passed). Tracing records per-step privileged simulator state (BDDL goal predicates, gripper contacts and grasps, movable-object and goal-destination poses, and full observation and dtype-preserving action digests) to `trace/<record>.json.gz`, and `--repeats N` reruns each episode N times from the same initial state. `python -m roboscope_kit.runtime.benchmarks.libero.attribution <trace-dir>` assigns each failed episode a cause, classifies repeated episodes as stable or flaky, and attributes bitwise and material divergence to `initial_state`, `policy`, `simulator`, or `length`.
- `python -m roboscope_kit.runtime.benchmarks.libero.attribution <trace-dir> --html report.html` writes a self-contained, offline HTML failure-attribution report (no web fonts; print-ready PDF layout) with an episode inspector. `--video-dir` (default `<trace-dir>/../videos` or `../video`) links each attempt's MP4, in both the `<record_id>--...--<outcome>.mp4` and the legacy `task-TT-episode-EE-<outcome>.mp4` naming, to its timeline with a jump to the decisive step; with `ffmpeg` available, three keyframes per attempt are embedded so the PDF shows the decisive moment. `--video-fps` (default 10) maps policy steps to video time.
- RoboTwin central rendering supports Policy-negotiated camera sizes from 64 to 1024 pixels per side, sharing one size across the head and both wrist cameras. Incompatible per-camera preferences fall back to 240 x 320 when every camera accepts it, or fail during negotiation. Rebuild existing runtimes to enable the updated launcher and render service.
- `roboscope build` probes upstream download endpoints (`pypi.org`, `download.pytorch.org`, `github.com`, `huggingface.co`, `conda.anaconda.org`) at startup and automatically switches unreachable or degraded channels to faster verified mirrors (`PIP_INDEX_URL`, `UV_DEFAULT_INDEX`/`UV_INDEX_URL`, `ROBOSCOPE_PYTORCH_INDEX_BASE`, `UV_PYTHON_INSTALL_MIRROR`, `ROBOSCOPE_GITHUB_MIRROR`/`GIT_CONFIG_PARAMETERS`, `HF_ENDPOINT`, `ROBODOJO_ASSET_TRANSPORT=modelscope`, and an isolated `CONDARC`/`MAMBARC`), appending selected mirror hosts to `no_proxy`/`NO_PROXY` when a proxy is active while keeping all pinned commits, lock files, and SHA-256 checks unchanged. Explicit user mirror and proxy variables are preserved, `--no-mirror` opts out, and all 14 benchmark build scripts honor these mirror settings with upstream fallback (including SHA-256-verified Hugging Face fallbacks for RoboCasa GR-1 and RoboCasa365 Box archives and RLBench's PerAct test split).
- `roboscope build BENCHMARK [INSTALL_DIR] --hosts a,b` runs `roboscope build` across every registered or SSH host in parallel, detached from SSH, supporting all 14 buildable benchmarks and built-in `toy`. A host that is unreachable, runs another kit version, lacks required OS support (e.g., glibc >= 2.35 for `robodojo`) or has too little disk is skipped while the others build; rerunning follows active builds, keeps built hosts, and retries failures. Failed host summaries trim the trailing disk-relocation hint and show up to 10 lines of stderr (plus 5 lines of stdout) so real build errors are visible directly. Supports `--env NAME=VALUE` and host-scoped `--env HOST:NAME=VALUE` (which always overrides global variables), `--detach`, `--dry-run`, `--json`, and single-prompt / forwarded `--accept-licenses`.
- `roboscope hosts add` installs this machine's `roboscope-kit` version on the host in `~/.local/share/roboscope-kit/<version>` unless the host's `PATH` already provides it (`--wheel` copies a wheel from this machine, printing a status line before transfer, `--index-url` sets the package index, `--env NAME=VALUE` sets variables such as `https_proxy=` for the installation, `--no-install` skips auto-install, `--roboscope` uses an existing command as given).
- `roboscope eval ... --hosts a,b` runs shard *i* of `len(hosts)` on host *i* over SSH across one, multiple, or default benchmark suites and merges the shards on the first host; `roboscope hosts add NAME DESTINATION` sets up key login, probes the kit there and registers the host in `~/.roboscope/hosts.json` (`$ROBOSCOPE_HOME/hosts.json`), `roboscope hosts` lists registered hosts, `roboscope hosts remove NAME` forgets one, and `roboscope hosts probe` inspects the local machine. Before starting, `--dry-run` verifies identical kit versions, manifests, checkpoints, and GPU availability (skipped when `requires_gpu` is false, such as `toy`) across hosts using consistent login-directory resolution for `--policy`, `--checkpoint`, and `--runtime`. Shard polling ramps up from 5 s to 30 s so fast runs and early failures report promptly, unreachable hosts time out gracefully after 600 s instead of polling forever, and rerunning the same `--output-dir` resumes live or already-finished attempts and retries incomplete shards.
- `roboscope eval --dry-run` validates arguments and prints the resolved evaluation configuration (kit version, manifest SHA-256, checkpoint summary, `requires_gpu`, output-directory status, GPUs, and runtime argv) as JSON without requiring a GPU or writing `./roboscope-runs/.gitignore`.
- `roboscope build --dry-run` validates the host OS, disk space, license status, and install directory without building.
- `roboscope eval ... --output-dir RUN --resume` continues an interrupted evaluation in its directory: it keeps the completed work items, requeues the ones that were running, and refuses before the Policy loads a directory without a run, a running run, a complete run, or a command that differs from the run's `manifest.json` (naming the differing fields). MetaWorld and RoboCasa365 also keep the finished episodes of an interrupted task and replay their resets to continue with the next one. With several suites, complete suites are skipped. `result.json` records every resume under `resume`.
- A killed `roboscope eval` no longer leaves its Workers, Policy Servers or CUDA MPS daemon running: a watcher process stops them and keeps the directory locked until they exit. The run lock is an `flock`, so the lock file of a killed run no longer blocks the directory.
- `roboscope eval` takes `--videos none|all|failures|successes` (default `none`) and `--max-videos N` for LIBERO, LIBERO+ and LIBERO-Pro: the chosen episodes are saved as `<output-dir>/videos/<record_id>--<task_slug>--<success|failure>.mp4`, the episode's record names its video under `metadata.video`, and `--max-videos` holds across all Workers. Videos are encoded on a background thread from the frames the simulator already rendered, so dropped episodes cost no copy, flip or encode, and LIBERO-Pro keeps `chunk_camera_rendering` while recording. Other benchmarks refuse `--videos` before the Policy loads; autotune probes never record; a quick test records only when `--videos` is given.

### Performance

- RoboTwin's standalone Policy client negotiates MessagePack by default, sending NumPy arrays as raw binary instead of JSON/base64. Older servers and environments without msgpack retain JSON; set `ROBOSCOPE_POLICY_ENCODING=json` to force it.

### Changed

- RoboTwin's launcher now loads `roboscope_kit/protocol.py` directly via `ROBOSCOPE_PROTOCOL_MODULE` (matching `ROBOSCOPE_PROFILING_MODULE`) instead of maintaining a separate codec copy; `protocol.py` remains Python 3.8 compatible and keeps JSON fallback when `msgpack` is unavailable.
- LIBERO-family videos moved from `<output-dir>/video/task-<TT>-episode-<EE>-<outcome>.mp4` to the flat `<output-dir>/videos/` with the names above; a manifest's `save_videos: true` means `--videos all`.
- The XPolicyLab example's `compare_native.py` describes every option in `--help`.

### Fixed

- RoboTwin CPU evaluators in central-render mode leave render-cache cleanup to the service, avoiding a SAPIEN segmentation fault when a task finishes without a local renderer.
- RoboTwin, LIBERO-Plus, and RoboCasa GR-1 Tabletop `build-runtime.sh` keep multi-gigabyte asset downloads in a persistent `<install-dir>/downloads` directory with outer-loop `curl -C -` resume and HTTP 416 / range-error recovery instead of inside an ephemeral staging directory wiped on exit; RoboTwin also clones and verifies `cuRobo` before downloading its ~14.9 GB assets, tracks extraction with per-archive markers, and prints per-archive progress lines. Removed unreliable `gh-proxy.com` from the GitHub mirror candidates.
- The Policy socket keeps 0-d NumPy arrays 0-d in both JSON and MessagePack frames, including the RoboTwin launcher's own encoder; they used to arrive with shape `(1,)`.
- `roboscope merge` accepts shard manifests reordered longest-first by autotune or the run cache while validating the exact shard partition and restoring canonical workload order.
- RoboInF shards write partial results and merge cleanly instead of failing with `Incomplete RoboInF workload`.
- robomimic marks per-shard and incomplete results as `formal: false`, reserving `formal: true` (and `initial_states_verified: true`) for complete full-suite and merged results.
- ManiSkill native comparison scripts exit cleanly after successful evaluation, avoiding SAPIEN 3 renderer teardown crashes; the upstream PPO source remains checksum-verified and runs through a clean-exit launcher.
- LIBERO, LIBERO-Plus, LIBERO-Pro, MetaWorld, RoboCasa GR-1 Tabletop and RoboCasa365 Workers choose their MuJoCo EGL device themselves: each asks EGL which device is its CUDA device 0 (`EGL_CUDA_DEVICE_NV`) instead of taking the physical GPU index, so Workers on any GPU but the first no longer fail at import when the driver's EGL applies `CUDA_VISIBLE_DEVICES` (as in multi-GPU containers), and no longer depend on EGL and CUDA listing GPUs in the same order.
- CALVIN Workers choose PyBullet's EGL device themselves: each sets `EGL_VISIBLE_DEVICES` to the EGL device that reports its CUDA device 0 (`EGL_CUDA_DEVICE_NV`) instead of the hardcoded `0`, so a Worker on any GPU but the first no longer renders on the first GPU when the driver's EGL lists every GPU on the host.
- ManiSkill asset preparation keeps download failure reasons in structured CLI diagnostics, cleans abandoned staging directories under the download lock, accepts read-only foreign-owned lock files, and records on-demand asset provenance.

## 0.12.1 - 2026-12-03

### Fixed

- `roboscope eval`, `roboscope check` and `roboscope merge` write a `*` `.gitignore` into the default `./roboscope-runs` directory when none exists, so results written inside a Git checkout stay untracked. An explicit `--output-dir` is left as given.

## 0.12.0 - 2026-12-02

Promotes `0.12.0rc1` to the stable `0.12.0` release (see `0.12.0rc1` below for full `roboscope build` coverage across all benchmarks, LIBERO-Pro performance defaults, and ManiSkill/RoboDojo improvements), and adds the RoboTwin `demo_randomized` v3 seed regeneration and long-run worker fixes:

### Changed

- Regenerate RoboTwin `demo_randomized` fixed evaluation seeds starting from upstream evaluation seed `100000` (`st_seed = 100000 * (1 + seed)` for `seed=0`, 0 / 5,000 overlap with official `aloha-agilex_randomized_500` training demonstrations) under frozen protocol `robotwin2-native-step-lim-v3` and archive `seed-cache-v3.tar.gz`, keeping all 50 `demo_clean` `.pkl` files byte-for-byte unchanged. `RoboTwinBenchmarkFactory` explicitly refuses existing runtimes still pointing to the retired v2 `demo_randomized` generation (`6def2325…`) and directs users to refresh in place with `roboscope build robotwin <install-dir>`.

### Fixed

- `benchmarks/robotwin/roboscope_robotwin_seed_scan.py` snapshots and restores cuRobo's post-warmup `HaltonGenerator` and `graph_planner` state before every seed and passes fresh copies of `Base_Task.get_cluttered_table` default bounds (`xlim`/`ylim`/`zlim`), keeping warm-process seed scanning identical to cold single-seed native expert checks.
- `benchmarks/robotwin/prepare_seed_cache.py` defaults `--seed-start` to `100000`, advances its batch cursor monotonically without rescanning failed tail candidates, caps initial stagger to active workers, and rejects partial caches containing seeds below `--seed-start`.
- `benchmarks/robotwin/roboscope_robotwin_launcher.py` calls `sapien.render.clear_cache()` after `namespace.clear()` and `gc.collect()` in `_release_task_scene()`, preventing per-episode Vulkan VRAM growth during long-lived `demo_randomized` worker sessions, and patches `Base_Task.get_cluttered_table` to pass fresh default `xlim`/`ylim`/`zlim` lists so `dump_bin_bigbin` and `put_bottles_dustbin` cannot drift the cluttered-table bounds across tasks in a shared worker process.

## 0.12.0rc1 - 2026-12-01

### Added

- `roboscope build` builds MetaWorld, robomimic and RoboCasa365 from the installed package. Their build scripts read what they need from `roboscope_kit` in `KIT_PYTHON` (default `python3`) instead of the repository, so they need a Python with `roboscope-kit` installed, and the robomimic and MetaWorld builds always end with the self-test.
- `roboscope build robodojo` builds RoboDojo from the installed package. Its simulator is under the NVIDIA Omniverse License Agreement: the build asks on a terminal, or takes `--accept-licenses` or `OMNI_KIT_ACCEPT_EULA=YES`, and records the acceptance in `<install-dir>/accepted-licenses.json`, so `roboscope eval robodojo` needs no `OMNI_KIT_ACCEPT_EULA`.
- `roboscope build` now covers the remaining three benchmarks — `simpler_env`, `maniskill`, and `rlbench` — so every benchmark in `roboscope-kit` builds directly from the installed package:
  - `simpler_env`: automatically selects `nvidia_icd.json` via `VK_ICD_FILENAMES` for builds, `roboscope check`, Workers, and the RT-1/StarVLA native scripts when other Vulkan ICDs (such as `nvidia_icd_vksc.json` or Mesa) are present and the user has not set `VK_ICD_FILENAMES` or `VK_DRIVER_FILES`.
  - `maniskill`: automatically prepares and atomically installs missing task assets via `<runtime>/prepare-assets.py --download` before Policy loading and timing, and automatically selects `nvidia_icd.json` via `VK_ICD_FILENAMES` when other Vulkan ICDs are present.
  - `rlbench`: integrates CoppeliaSim Edu and RLBench license confirmation with `--accept-licenses`, interactive prompts, and `<install-dir>/accepted-licenses.json`; installs pinned `xorg-xvfb-server` and `mesalib` from conda-forge into `<install-dir>/tools` without root when host `Xvfb` is absent, and checks headless Xvfb/GLX rendering before downloading the 15 GB test split. Also respects `ROBOSCOPE_PYPI_INDEX_URL` in `benchmarks/rlbench/build-runtime.sh`.

### Changed

- The ManiSkill runtime venv no longer installs `roboscope-kit`; `roboscope eval` and `roboscope check` inject the running kit via `PYTHONPATH` (with `python -P` so the current directory cannot shadow runtime packages). Direct invocations of `<runtime>/env/bin/python -m roboscope_kit ...` are no longer supported: use `roboscope eval maniskill ... --policy "<runtime>/env/bin/python examples/maniskill/ppo_policy.py"`, and pass `PYTHONPATH=packages/roboscope-kit/src` when running the native comparison scripts in `examples/maniskill/`.
- The robomimic, MetaWorld, RoboCasa365, ManiSkill, RLBench and SimplerEnv build scripts and the ManiSkill Octo examples no longer require uv 0.11.14. When uv cannot install the CPython they need, the build scripts and the Octo environment builder say how to update it.
- Decouple PyPI and GitHub Releases from merges to `main`: releases now publish from version tags (`vX.Y.Z` or pre-release `vX.Y.Z{a,b,rc}N`) after validating package metadata, `uv.lock`, and `CHANGELOG.md`, and attach the checked wheel, sdist, and `SHA256SUMS` to the GitHub Release.
- `roboscope build` writes a `*` `.gitignore` into the runtime install directory when none exists (skipping Git repository roots), so building a runtime inside a Git checkout leaves `git status` clean.
- The RoboDojo build no longer needs Debian or Ubuntu, `dpkg`, or preinstalled `gcc`, `cmake`, or `ffmpeg`: it installs `cmake` and an `ffmpeg` with libx264 from conda-forge into `<install-dir>/tools` (and a conda-forge C compiler into `<install-dir>/build-tools` when the host lacks `gcc`). It stops before prompting or downloading when the host has glibc older than 2.35 (Ubuntu 22.04 or later, required by Isaac Sim 5.1 wheels). The RoboDojo Worker imports the running kit via `PYTHONPATH`, automatically bypasses selective HTTP proxies that block NVIDIA's Omniverse extension registry when direct HTTPS works, and reports a clear root cause when Isaac Sim 5.1 hits its `librtx.scenedb.plugin.so` crash on Blackwell GPUs with NVIDIA 595.x drivers.

### Performance

- Includes the `0.11.1b1` LIBERO-Pro performance defaults (`chunk_camera_rendering` lossless camera gating and `policy_encoding: "msgpack"` with automatic JSON fallback; see `0.11.1b1` below for details).

### Fixed

- `benchmarks/maniskill/prepare-assets.py` serializes concurrent downloads with `flock` on `<asset-dir>/.prepare-assets.lock` (using a lock-free fast path when all assets are already present), downloads into a staging directory before `os.replace` so interrupted or concurrent runs never leave partial assets marked as installed, and also resolves external robot asset groups declared only via `robot_uid` in custom manifests.
- `roboscope_kit.runtime.benchmarks.maniskill.worker` flushes stdio and exits cleanly after `main()` returns to avoid NVIDIA `[vkrt] Analysis` background thread teardown segfaults in SAPIEN 3 on Linux.

## 0.11.1b1 - 2026-12-01

- Enable lossless LIBERO-Pro camera gating and MessagePack defaults in
  `benchmarks/libero_pro/benchmark-manifest.json` while keeping Autotune and canonical `256 × 256`
  observations as defaults: `chunk_camera_rendering` skips unconsumed RGB sensor calls during the first
  `settle_steps - 1` settle steps and intermediate action-chunk steps (verified against `robosuite 1.4.0`
  without corruptors, filters, or delays; disabled when `save_videos: true`), and `policy_encoding: "msgpack"`
  negotiates MessagePack framing with automatic JSON fallback.

## 0.11.0 - 2026-12-01

- Promote `0.11.0b1` to the stable `0.11.0` release (no code changes from `0.11.0b1`).

## 0.11.0b1 - 2026-11-30

- `roboscope eval BENCHMARK [SUITE ...]` runs several suites one after another, and the benchmark's default
  suites when none is given. Everything is checked before the first suite starts. See the package README.
- `--tasks A,B` on `roboscope eval` and `roboscope merge` (and the module commands they replace) selects tasks.
- `--episodes N` runs the first `N` episodes of every task of the full evaluation, on RoboTwin too, where it
  had to equal 100. The fixed seeds, their validation and each seed's instruction stay as they are. Wrong tasks
  and counts are refused before the Policy loads.
- Changed `--episodes`: RoboInF counts cases per task instead of per suite; LIBERO (50), LIBERO-Plus (1) and
  RoboCasa GR-1 Tabletop (50) refuse more than the full evaluation has. A LIBERO-Plus count above 1 used to be
  accepted and failed in the Worker on variants with a single initial state.
- A RoboTwin manifest whose `defaults.episodes` is below the protocol's count runs that many and is partial; it
  was refused before. A `defaults.episodes` above the full evaluation is refused before the Policy loads, on
  LIBERO, LIBERO-Plus and RoboCasa GR-1 Tabletop too, which accepted it.
- `result.json` has a `selection` object that says whether the run is partial, and the summary line of a run
  reduced by `--tasks` or `--episodes` says so. Such a run reuses the `K`/`g` of this host's full evaluation.
- Shards merge only when their tasks and episode counts are equal.

## 0.10.0b4 - 2026-11-30

- Load the RoboInF GR00T checkpoint in the Kit-managed Policy replica by default, with one
  observation per forward and per-episode random streams. External clients remain explicit.
- Cap RoboInF Worker-side CPU thread pools at one and label predictions from the Policy's optional
  `policy_name` capability instead of requiring a benchmark environment variable.
- Configure RoboInF autotune defaults (`autotune_candidate_timeout_s`, `autotune_total_budget_s`,
  and `autotune_replica_memory_backoff`) and size autotune probes using `probe_items_per_worker`.

## 0.10.0b3 - 2026-11-30

- Consolidate all local RoboScope Kit files under `~/.roboscope` (or `$ROBOSCOPE_HOME` when set), with
  separate top-level subdirectories so benchmark names cannot collide with Kit metadata:
  - Built benchmark runtimes move to `~/.roboscope/benchmarks/<benchmark>`.
  - The runtime registry moves from `$XDG_CONFIG_HOME/roboscope-kit/runtimes.json` to
    `~/.roboscope/runtimes.json`.
  - `policy-configs/` and `run-cache/` move from `$XDG_CACHE_HOME/roboscope-kit/` to `~/.roboscope/cache/`
    (`ROBOSCOPE_RUN_CACHE_DIR` still overrides the run cache).

## 0.10.0b2 - 2026-11-30

- `roboscope build <benchmark>` builds into `~/.roboscope/<benchmark>` when no install directory is given and
  `ROBOSCOPE_HOME` is unset, for every benchmark and not only `toy`, and `roboscope eval` and `roboscope check`
  look there. Before this change the other benchmarks required one of the two.
- When the disk has too little free space, the refusal names both ways to build on another disk. When the build
  script fails, the message says that the same command continues from the finished steps, and how to move a
  partly built directory to a larger disk without downloading again (move it and link it back).
- `roboscope build roboinf <install-dir>` builds the RoboInF runtime from the script shipped in the package and
  registers it, so `roboscope check roboinf` and `roboscope eval roboinf` find it without `--runtime`.
- The RoboInF build script downloads the RoboTwin assets itself, at the revision and digests the RoboTwin runtime
  pins, and expands their planner configurations. `ROBOINF_ASSETS` is now optional and links an existing assets
  directory instead of downloading. Re-running the build on an existing directory keeps every finished step
  and resumes an interrupted archive download.
- When a RoboTwin runtime is registered, the RoboInF build takes the assets from it instead of downloading
  them: `roboscope build` passes each registered runtime to the build script as
  `ROBOSCOPE_RUNTIME_<BENCHMARK>`, and the script copies the three asset directories with hard links.
- The RoboInF build checks its tools before it starts (Python 3.10, `git`, `curl`, `unzip`, a CUDA compiler),
  checks that linked assets have expanded planner configurations, shows download progress on a terminal, and
  ends with the self-test.
- Pin `setuptools==80.9.0` in the RoboInF simulator environment. SAPIEN 3.0.0b1 imports `pkg_resources`, which
  the previously pinned 84.0.0 no longer ships, so the built runtime failed its self-test at `import sapien`.

## 0.10.0b1 - 2026-11-30

- `roboscope eval --policy` takes the command that starts the Policy, as typed in a terminal, and is the only
  Policy option: `--policy-config`, `--policy-python` and `--policy-cwd` are removed. A script alone runs with
  the Python that runs `roboscope`; a quoted command may name another Python, arguments and environment
  variables. The Policy starts in the current directory, which for a script was the script's directory before.
  When the Policy's Python cannot import `roboscope_kit`, this installation's copy is put on its `PYTHONPATH`,
  also in front of a `PYTHONPATH` the command sets.

  | `roboscope-policy.json` | `--policy` |
  | --- | --- |
  | `"command": ["/usr/bin/env", "A=1", "/env/bin/python", "/p/policy.py", "--x"]` | `"A=1 /env/bin/python /p/policy.py --x"` |
  | `"cwd": "/p"` | run `roboscope eval` in `/p` |
  | `"benchmark_config": {"metaworld": {...}}` | `{"metaworld": {...}}` in `benchmark-config.json` beside the Policy script |

- `roboscope eval --checkpoint-source` is now `--checkpoint`, and `--benchmark-manifest` of `roboscope eval` and
  `roboscope merge` is now `--runtime`. Both take what they took. The deprecated module commands keep the old names.
  An option of an earlier version is refused with what replaces it.
- MetaWorld accepts `--policy`. Cameras other than its default are read from `benchmark-config.json` beside the
  Policy script, which holds what `benchmark_config` held.
- The examples' `roboscope-policy.json` files are removed. The deprecated
  `python -m roboscope_kit.runtime.benchmark` still reads such a file from `--policy-config`.

## 0.9.0b9 - 2026-11-30

- `roboscope build toy` needs no install directory: it installs into `$ROBOSCOPE_HOME/toy`, else
  `~/.roboscope/toy`.
- The package README has the first robomimic run of the quick start, and the robomimic example starts its
  Policy with `--policy` and `--policy-python` in place of an edited `roboscope-policy.json`.

## 0.9.0b8 - 2026-11-30

- The build scripts that run on uv 0.11.14 (robomimic, RLBench, SimplerEnv, MetaWorld, RoboCasa365 and
  ManiSkill) name the uv they found and the command that installs the required one, when the versions differ.
- The quick start walks through a first benchmark run from a clone: build the robomimic runtime, download its
  model zoo, and evaluate with the example Policy through `--policy` and `--policy-python`.

## 0.9.0b7 - 2026-11-30

- A failed `roboscope eval` or `roboscope check` prints one line that names the cause. The traceback, which
  used to fill the terminal, is in the `traceback` field of the last record of `<output-dir>/errors.jsonl`.

## 0.9.0b6 - 2026-11-30

- `roboscope check` names the runtime directory it checked, which it often finds through the registry:
  `roboscope check toy: runtime /work/runtimes/toy passed; report in ...`.

## 0.9.0b5 - 2026-11-30

- Add the built-in `toy` benchmark with the suite `reach`: a 2-D reaching task simulated in NumPy that ships
  in the package. `roboscope build toy <install-dir>` writes its manifest, a reference checkpoint and an
  example Policy into the directory and registers it; `roboscope check toy` replays every episode; and
  `roboscope eval toy reach --policy <install-dir>/reach_policy.py` runs right after the install, with no GPU,
  on Linux and macOS. `--checkpoint-source` defaults to the reference checkpoint, and `eval` and `check` also
  run without a build. The quick start uses these three commands.
- A benchmark manifest can set `requires_gpu` to false, which lets the benchmark run on a host without a
  visible GPU (the Policy process then starts with `CUDA_VISIBLE_DEVICES` empty), and `concurrency` with
  `replicas`, which replace the K/g search when the command gives neither. Benchmarks other than `toy` set
  neither and run as before.
- The failure line of `roboscope eval` names the error. After a Policy fails, the requests it refuses name
  that first failure.

## 0.9.0b3 - 2026-11-30

- Score RoboInF joint-action episodes in the rollout simulator and validate the prediction-bound
  receipt before queue completion. Evaluation no longer launches an independent replay.
- Schedule selected cases by descending action budget, reuse the SAPIEN engine and renderer within
  a worker, skip expert cuRobo warmup and unread front-camera rendering, and share one GR00T
  model across workers with independent episode random streams. Inference stays at batch size one.
- Retain standalone replay, with optional export of the reconstructed per-step checker evidence.

## 0.9.0b2 - 2026-11-30

- Narrow `examples/starvla/robodojo/demo.yaml` `suites` to `[arx_x5]` (matching the released checkpoint's
  evaluated suite), remove `RoboCasa365` from the top-level README StarVLA table while keeping the
  self-exported snapshot guide in `examples/starvla/README.md`, and add 50-layout RoboDojo evaluation
  results and timings for `StarVLA/Qwen3vl4b-OFT-RoboDojo` in `examples/starvla/README.md`.
- Add a StarVLA SimplerEnv Policy example (`examples/starvla/starvla_simpler_policy.py`), a WidowX Bridge demo
  (`examples/starvla/simpler_env/demo.yaml`: `StarVLA/Qwen3VL-GR00T-Bridge-RT-1` on `widowx_visual_matching`) with
  its process contract, and `simpler_env/run_native.sh`, which runs StarVLA's own evaluator on the same episodes
  and step limits. The Policy ports StarVLA's SimplerEnv client with its state kept per episode: the adaptive
  ensembler in the chunks' `float32`, static XYZ Euler-to-axis-angle conversion, and WidowX gripper
  binarization. It stops at load when the suite's `unnorm_key` is missing or the ensembler horizon exceeds the
  predicted chunk. Google Robot suites are not evaluated.
- `examples/starvla/starvla_policy.py`: the batch prediction and the unnormalization move into
  `_predict_normalized` and `_unnormalize`, which the SimplerEnv Policy reuses, so it also applies
  `inference.action_noise_seed`.

## 0.9.0b1 - 2026-11-30

- Add the `roboscope` command (also `python -m roboscope_kit`) with `eval`, `check`, `build` and `merge`. It
  only assembles arguments and calls the benchmark runtime and shard merge, which are unchanged. `python -m
  roboscope_kit.runtime.benchmark` and `python -m roboscope_kit.runtime.benchmark.shard_merge` are deprecated:
  they still work, print a deprecation notice on stderr, and will be removed in a later version. Every option
  keeps its name; `--benchmark` and `--suite` become the positional `BENCHMARK SUITE`, and `--self-test` becomes
  `roboscope check`:

  | Module command | `roboscope` |
  | --- | --- |
  | `python -m roboscope_kit.runtime.benchmark --benchmark B --suite S ...` | `roboscope eval B S ...` |
  | `python -m roboscope_kit.runtime.benchmark --benchmark B --self-test --benchmark-manifest M --output-dir D` | `roboscope check B M --output-dir D` |
  | `python -m roboscope_kit.runtime.benchmark.shard_merge --benchmark B --suite S ...` | `roboscope merge B S ...` |
  | `bash benchmarks/B/build-runtime.sh DIR` (from a clone) | `roboscope build B DIR` (CALVIN, LIBERO, LIBERO-Plus, LIBERO-Pro, RoboCasa GR-1 Tabletop, RoboTwin) |
  | `roboscope_kit.runtime.benchmark.cli.main(argv)` | `roboscope_kit.cli.main(["eval", ...])` |

  `roboscope` takes options by their full names only, and its `--policy` refuses a `.json` file, which the
  module command reads as `--policy-config`.

- `roboscope eval` defaults `--output-dir` to a new `./roboscope-runs/<benchmark>-<suite>-<time>` and
  `--benchmark-manifest` to the runtime `roboscope build` registered, then `$ROBOSCOPE_HOME/<benchmark>`;
  `--benchmark-manifest` also accepts the runtime directory. `--checkpoint-source` may be relative. The run
  ends with one summary line, or one JSON line with `--json`, and exits 0 on success, 1 when the run fails or
  the runtime refuses it, 2 when the command refuses its arguments, and 128 plus the signal number after
  SIGTERM or SIGHUP.
- `roboscope merge BENCHMARK SUITE --shard-dir DIR ...` takes the same positionals, suite check and runtime
  lookup as `eval`, defaults `--output-dir` to `./roboscope-runs/<benchmark>-<suite>-merged-<time>`, and
  exits 0 or 1.
- `roboscope eval --policy FILE [--policy-python PY] [--policy-cwd DIR]` starts a Policy script without a
  `roboscope-policy.json`. It writes the contract to `$XDG_CACHE_HOME/roboscope-kit/policy-configs/<sha256>.json`
  in canonical form, so equal inputs reuse one file and one run-cache key, and passes it as `--policy-config`.
  When the Policy's Python cannot import `roboscope_kit`, this installation's copy is put on its `PYTHONPATH`.
  MetaWorld reads its cameras from `benchmark_config`, so it requires `--policy-config`.
- The wheel and sdist ship `benchmarks/` (build scripts, manifests and pin files) under
  `roboscope_kit/_benchmarks`. `roboscope build` runs the shipped script with `KIT_PYTHON` set to its own
  Python, requires the install directory or `ROBOSCOPE_HOME`, refuses a first build on a disk with too little
  free space, and records the install directory in `$XDG_CONFIG_HOME/roboscope-kit/runtimes.json`. For
  every other benchmark it prints the command that builds it from a clone.
- The 13 build scripts that end with a self-test run `"${KIT_PYTHON}" -m roboscope_kit check <benchmark> <install-dir>`.
- `roboscope eval` reports a missing `nvidia-smi` before starting the runtime when `CUDA_VISIBLE_DEVICES` is
  unset.

## 0.8.0b100 - 2026-11-29

- Add RoboInF `test` and `test_random` (all eight tasks, 861 cases each) with absolute joint14 actions, scored
  by the public RoboInF physics replay judge, a pinned simulator builder (`benchmarks/roboinf`) and a policy
  example for pi_05, OpenWAM (`qpos`) and GR00T (`examples/roboinf`).

## 0.8.0b97 - 2026-11-29

- Add a StarVLA RoboDojo demo (`examples/starvla/robodojo/demo.yaml`) pinned to `StarVLA/Qwen3vl4b-OFT-RoboDojo`,
  and extend `examples/starvla/starvla_policy.py` for RoboDojo and RoboCasa365: optional
  `inference.execute_horizon` (executing the leading steps of a longer predicted chunk), list-valued
  `inference.inputs.state` concatenation, latest-frame extraction for temporal observation stacks,
  selective `ComposedModalityTransform` state application, and OpenCV `INTER_AREA` preprocessing for both
  benchmarks.

## 0.8.0b93 - 2026-11-27

- Describe the options of the RoboCasa365 Diffusion Policy example scripts in `--help`. `compare_native.py` and
  `download_model.py` now import their inference dependencies after parsing the arguments, so `--help` works
  without the inference environment. `compare_rollouts.py` passes `zip(..., strict=False)` (same behavior) and
  wraps its long lines for Ruff.
- Describe the options of the PerAct example's `run_native.py`, `compare_native.py` and `download_assets.py` in
  `--help`. Option names, defaults and validation are unchanged.
- Describe the options of the robomimic example's `compare_native.py` and `download_model_zoo.py` in `--help`.
  Option names, defaults and validation are unchanged.
- Describe the options of the RT-1-X example's `run_native.py` and `compare_native.py` in `--help`.

## 0.8.0b91 - 2026-11-27

- Accept `float64` as well as `float32` actions for LIBERO, LIBERO-Plus and LIBERO-Pro,
  preserving their dtype and values through `env.step`. Other action contracts are unchanged.
- The OpenVLA example returns `float64` actions, matching upstream execution precision
  instead of rounding to `float32`.

## 0.8.0b90 - 2026-11-26

- Remove the `inference_metrics` summary from `result.json` and the `queue_wait_p95_ms` signal from autotune
  records and the autotune testbed. No component wrote the `inference-metrics-*.jsonl` files the summary was
  read from, so it was never present and the signal was always 0. No K or g decision used the signal.

## 0.8.0b89 - 2026-11-26

- Make autotune account for host memory. Probes record their peak host memory, and `result.json` reports it
  with the limit autotune used under `resources.host`. A probe above 85% of the host limit is rejected by the
  `diagonal` search, and the marginal memory per Worker caps its next K step as CPU use does. Before this, only
  GPU memory was checked, so a search could pick a K that fills host memory during the full run. The run
  cache key includes the host memory limit.
- The limit is the smallest `memory.max` or `memory.high` of the CLI's own cgroup v2 and its ancestors, so
  Slurm jobs and systemd scopes are bounded by their own limits, else RAM. Manifests can set
  `host_memory_bytes` instead. Memory in use is the cgroup's `memory.current` without reclaimable page cache;
  tmpfs and shared memory count as used. Hosts without a cgroup v2 memory controller use `/proc/meminfo`.

## 0.8.0b88 - 2026-11-26

- Add one-line `--help` descriptions for every option of the OpenVLA example's `run_native.py`
  and `compare_native.py`. Option names, defaults and validation are unchanged.

## 0.8.0b87 - 2026-11-26

- Stop Workers, Policy Servers and the CUDA MPS daemon when the benchmark CLI receives SIGTERM or SIGHUP.
  They run in their own sessions, so before this a terminated CLI left them running, and the leftover
  MPS daemon made the next run fail. A handler that is already installed, such as `nohup` ignoring
  SIGHUP, is kept.

## 0.8.0b84 - 2026-11-26

- Pin MessagePack in the robomimic runtime. The shared Policy client imports it since 0.8.0b27;
  a clean robomimic build previously stopped before initial-state verification with a missing dependency.
- Evaluate the robomimic model-zoo Policy without retaining backward graphs, preserving its
  upstream FP32 forward calls, per-episode recurrent state, and random-number streams.
- Schedule longer robomimic tasks first so short tasks can fill the tail of a parallel run;
  all task/seed identities, horizons, reset behavior, and scoring stay unchanged.
- Reuse two compiled XML models in the pinned robomimic runtime, copying each model before use
  and restoring MuJoCo's XML serialization context when needed. The builder verifies patch and
  source hashes; workers can disable the cache with `ROBOSCOPE_ROBOMIMIC_MODEL_CACHE=0`.
- Record robomimic initialization, reset, Policy reset/end, observation preparation, simulator,
  and inference round-trip time in work-item metadata.

## 0.8.0b83 - 2026-11-26

- Remove `--evaluation-config` from `roboscope_kit.runtime.benchmark` and
  `roboscope_kit.runtime.benchmark.shard_merge`. MetaWorld cameras come from the Policy contract's
  `benchmark_config.metaworld` declaration, or the default camera when it is absent. To keep a camera
  setup that was passed with `--evaluation-config`, put the same `{"cameras": [...]}` object under
  `benchmark_config.metaworld` in `roboscope-policy.json`.
- A MetaWorld shard merge reads the camera configuration each shard recorded in its
  `evaluation-config.json` and requires every shard to match.
- Add one-line `--help` descriptions for `--benchmark`, `--suite`, `--episodes`, `--quick-test`,
  `--self-test`, and `--benchmark-manifest` in `roboscope_kit.runtime.benchmark`,
  and for `--benchmark`, `--suite`, `--episodes`, `--benchmark-manifest`, and `--output-dir` in
  `roboscope_kit.runtime.benchmark.shard_merge`.
- The shard-merge `--help` usage example includes the required `--benchmark-manifest` and keeps its
  line breaks.
- RoboTwin cameras render Policy-negotiated image sizes natively. The head and both wrist cameras accept
  64–1024 pixels per side through `PolicyCapabilities.image_sizes`; a camera with a negotiated size is
  created at that width and height with the field of view, pose and random draws of its task config, so
  the `task_config` files and the frozen seed protocol are unchanged. The vertical field of view stays,
  so the horizontal view follows the aspect ratio: at 224 × 224 the horizontal field of view narrows from
  about 48° to 37°. Evaluation videos of an odd head-camera size are padded by one pixel, since libx264's
  yuv420p needs even dimensions. Each evaluator receives only the negotiated sizes, so a
  `ROBOTWIN_CAMERA_SIZES` exported in the Kit's environment has no effect. Without `image_sizes` the
  simulator is set up exactly as before.
- RoboTwin offers these sizes only with native rendering on a runtime whose manifest sets
  `negotiated_camera_sizes` (built by this release's `build-runtime.sh`). `render_mode: central`, and a
  runtime built before this release until it is rebuilt, keep 240 × 320.
- A flat `image_sizes` list applies to every camera, so a Policy that already declares, for example,
  `[(224, 224), ANY_SIZE]` now receives native 224 × 224 RoboTwin images with
  `canonical_observations: false`.
- RoboTwin's camera specs leave the image shape open, so other RoboTwin sizes need roboscope-kit 0.8.0b83
  or later in the Policy environment, the first version whose server reports `open_shape_ranges`; a
  Policy server on an earlier version keeps 240 × 320.

- RoboDojo cameras render Policy-negotiated image sizes natively. The head and both wrist cameras each
  accept 64–2048 pixels per side through `PolicyCapabilities.image_sizes`; a camera with a negotiated size
  renders at that size with its own lens and pose, without cropping or resampling. The horizontal field of
  view stays the camera's own and the vertical one follows the aspect ratio. Without `image_sizes`
  every camera renders 480 × 640 exactly as before. RoboDojo sizes need roboscope-kit 0.8.0b83 or later in
  the Policy environment; older Policy servers are offered RoboDojo's own size only.
- RoboDojo runtimes declare `negotiated_camera_sizes` in their manifest. A runtime built before this
  release lacks it, and the Kit offers it only the cameras' own size (480 × 640), as before; rebuild it
  to use other sizes.
- A flat `image_sizes` list applies to every camera, so a Policy that already declares, for example,
  `[(224, 224), ANY_SIZE]` now receives native 224 × 224 RoboDojo images with
  `canonical_observations: false`.

- RoboCasa365 cameras render Policy-negotiated image sizes natively: 64–640 pixels per side through
  `PolicyCapabilities.image_sizes`, one size shared by all three cameras because the official Gym wrapper
  takes a single width and height. The simulator renders directly at that size and Kit never resamples.
  At 640 × 640 an `act_batch` request (five slots, three cameras, two frames) is 47 MiB as JSON, within
  the 64 MiB message limit. Without `image_sizes` the environments are created exactly as before, at
  256 × 256.
- `CameraSupport.size_group` makes cameras render one size, negotiated jointly: the first size, in
  feature order and each camera's preference order, that every camera of the group accepts (a listed
  size, or its canonical size when its list ends with `ANY_SIZE`). When none suits every camera, the run
  stops before any Worker starts and names the group, each camera's list and the cameras the Policy did
  not list. Negotiation checks that the cameras of a group declare one canonical size, range and
  squareness. Policy servers report the `shared_sizes` image-size feature for it; a Policy whose own
  environment runs an older roboscope-kit gets RoboCasa365's 256 × 256, as before.
- A flat `image_sizes` list applies to every camera, so a Policy that already declares, for example,
  `[(224, 224), ANY_SIZE]` now receives native 224 × 224 RoboCasa365 images with
  `canonical_observations: false` instead of 256 × 256.

- Render ManiSkill's field-of-view cameras at Policy-negotiated sizes, 16–512 pixels per side; the
  Worker sets each negotiated camera's `sensor_configs` width and height, so the simulator renders that
  size directly. The Bridge camera keeps 480 × 640, because it is defined by a pixel intrinsic for that
  size over a real photo: an image feature that a suite's Bridge profile maps keeps its own size in that
  suite (`images.primary` of `bridge_rgb_v1` and `upstream_tasks_v1`), whatever the suite is named.
  `policy_io.image_sizes` records only the cameras the suite renders, those its task profiles map to an
  image feature. Without `image_sizes` every camera keeps its task's own size and the Worker builds the
  environment exactly as before.
- A flat `image_sizes` list applies to the cameras each suite renders, so a Policy that already
  declares, for example, `[(224, 224)]` or `[(224, 224), ANY_SIZE]` now receives native 224 × 224 images
  from the cameras of ManiSkill suites without Bridge tasks, with `canonical_observations: false`.
  ManiSkill's own size varies by task, so any negotiated size counts as non-canonical, even one equal to
  a task's own size.

- LIBERO-Plus renders its cameras at Policy-negotiated sizes: the wrist camera at 64–1024 pixels per side
  (480 × 640 at most with OSMesa) and the agent view at square sizes from 64 × 64 to 256 × 256, the sizes
  its image corruptions support. `CameraSupport.square` limits a camera to square sizes. Without
  `image_sizes` nothing changes. A Policy server on an older roboscope-kit keeps the agent view at
  256 × 256, since it does not report the `square_sizes` image-size feature, while the wrist camera
  still follows its `image_sizes`.
- A flat `image_sizes` list applies to every camera, so a Policy that already declares, for example,
  `[(224, 224), ANY_SIZE]` now receives native 224 × 224 LIBERO-Plus images with
  `canonical_observations: false` instead of 256 × 256.

- Render RLBench cameras at Policy-negotiated sizes. Each of the four cameras renders natively at 32–768
  pixels per side, so an observation of all four stays inside the 64 MiB Policy message limit. Its depth
  and point cloud follow the camera's size, and the camera intrinsics are the ones RLBench computes for
  that resolution. PerAct's 128 × 128 stays the protocol size, and without
  `image_sizes` the worker builds its observation configuration exactly as before.
- `CameraSupport.spatial_features` names the observation features rendered by a camera whose first two
  dimensions follow its negotiated size; the Policy server checks them at that size. Such entries need
  the `spatial_features` image-size feature, so a Policy server from an older roboscope-kit is offered
  RLBench's 128 × 128 only.
- A flat `image_sizes` list applies to every camera, so a Policy that already declares, for example,
  `[(224, 224), ANY_SIZE]` now receives native 224 × 224 RLBench images, depth and point clouds with
  `canonical_observations: false` instead of 128 × 128.

- Let Policies negotiate CALVIN camera sizes. The static (200 × 200) and gripper (84 × 84) cameras render
  natively at 64–1024 pixels per side; the worker sets the negotiated width, height and aspect ratio in
  the merged environment config. Without `image_sizes` CALVIN runs exactly as before.
- Policy servers report the `open_shape_ranges` image-size feature: an image feature whose spec leaves its
  shape open takes the negotiated `(height, width)`. A Policy whose own environment runs an older
  roboscope-kit is offered only CALVIN's own 200 × 200 static and 84 × 84 gripper sizes.
- A flat `image_sizes` list applies to every camera, so a Policy that already declares, for example,
  `[(224, 224), ANY_SIZE]` now receives native 224 × 224 CALVIN frames with
  `canonical_observations: false` instead of the canonical sizes.

- Add the `libero.absolute-eef-v1` action representation to LIBERO, LIBERO+, and LIBERO-Pro: the seven values
  are the absolute end-effector target position, axis-angle orientation, and gripper command. The adapters pass
  the negotiated representation to the shared LIBERO worker, which keeps the 10 settle steps under delta control
  and then sets `use_delta = False` on each robot's OSC controller for the rest of the episode, as the X-VLA
  LIBERO client does. The default `libero.delta-eef-v1` path is unchanged.
- Fix `examples/xvla` on LIBERO: the Policy returns absolute targets but declared the default delta
  representation, and no worker patch switched the controller, so the targets were executed as deltas. It now
  declares `libero.absolute-eef-v1` for LIBERO and LIBERO+; only LIBERO has been run with it. Episodes keep the
  benchmark's suite horizons, so X-VLA's published LIBERO scores (800- and 900-step episodes) are not directly
  comparable.

## 0.8.0b82 - 2026-11-26

- The Policy server reports which image-size features it understands (`image_size_features` in its
  `health` reply), and the Kit offers a Policy only the camera sizes its roboscope-kit version can
  apply, so the Kit and a Policy environment on an older roboscope-kit always agree on observation
  shapes. A camera whose sizes that version cannot apply is offered only the benchmark's own size; a camera
  whose sizes it can apply follows the Policy's `image_sizes`. The Kit logs which cameras were limited and
  which features the Policy's roboscope-kit lacks, and says to upgrade roboscope-kit in the Policy
  environment; a Policy `load` that then fails on those cameras' sizes carries the same hint.

## 0.8.0b81 - 2026-11-26

- MetaWorld cameras render Policy-negotiated image sizes natively. Every configured camera accepts 64–1024
  pixels per side through `PolicyCapabilities.image_sizes`; a camera with a negotiated size renders at
  that size (transposed for a 90 or 270 degree rotation) without cropping or resampling, and keeps its
  camera name, position and rotation. Without `image_sizes` every camera renders exactly as configured.
- Pin `msgpack` in the MetaWorld runtime lock, so the MetaWorld worker can import the kit's protocol client.

## 0.8.0b77 - 2026-11-25

- Negotiate camera image sizes between the benchmark and the Policy. `PolicyCapabilities.image_sizes`
  lists accepted `(height, width)` sizes in order of preference, optionally ending with `ANY_SIZE`; the
  runtime picks the first size the benchmark renders natively and never resamples. LIBERO and
  LIBERO-Pro render 64–1024 pixels per side (480 × 640 at most with OSMesa); other benchmarks keep their
  own size. Without `image_sizes` nothing changes.
- Record the negotiated sizes and `canonical_observations` in `policy_io`; shard merging requires the
  same `policy_io` on every shard and keeps it in the merged result.
- Keep run-cache entries per negotiated image size (cache schema 2). Existing cache entries keep serving
  runs at the benchmark's own size; the first run at a new size starts from them, and later runs at that
  size use the selection and task times recorded for it.

## 0.8.0b76 - 2026-11-25

- Build the CALVIN worker runtime with CPython 3.11.15 and hash-pinned dependencies.
- Allow Policies to opt into coalescing queued actions from distinct episodes in `--eval-mode fast`.
  The CALVIN StarVLA example seeds action noise by episode and observation step.
- Document the CALVIN throughput, repeatability, and score equivalence results on a single RTX 4090.

## 0.8.0b75 - 2026-11-25

- Add `--eval-mode {strict,fast}` (default `strict`) as the unified opt-in framework for throughput optimizations that may introduce small numeric or per-episode differences.
- Pass `eval_mode` through `SessionContext` and `PolicyExecutionContract`, record `eval_mode` and `active_fast_optimizations` in `result.json`, and isolate `strict` and `fast` runs in the run cache and shard merging.

## 0.8.0b72 - 2026-11-22

- Step RoboCasa365's five native simulator slots on five threads of the Worker. MuJoCo releases the
  GIL while stepping; each slot keeps its EGL context on its own thread, and creation and reset stay
  in slot order. Threaded Workers set `MALLOC_ARENA_MAX=1`, so they use the memory of serial ones.
  `defaults.slot_threads: false`, video and `--profile` step the slots serially.
- Sample the RoboCasa365 Diffusion Policy example's DDPM loop through CUDA graphs, with bit-identical
  actions and generator state; `ROBOCASA365_CUDA_GRAPHS=0` samples eagerly.
- On target50 × 5 at the official horizons (K4/G2, CUDA MPS, one RTX 4090, three runs per arm), the
  median formal evaluation takes 4,850 s instead of 9,810 s (2.02x; best against best 2.09x), and all
  runs pass the native comparison.

## 0.8.0b71 - 2026-11-20

- Spread Workers that recycle on every group change across groups: an idle recycling Worker claims from the group with the most pending items per Worker already on it instead of following the others into the same next group. A Worker that loses a claim to another Worker chooses its group again, so Workers that start together do not all start the same group. On eleven ManiSkill tasks this cuts evaluation time by 20% with four Workers and 19% with eight (three runs each), reaching 2.33x the single-Worker time with eight; benchmarks without recycling keep the ordinal claim order.
- Classify PhysX GPU allocator failures, cuBLAS allocation failures and cuSOLVER handle-creation failures as out-of-memory, so a Worker that runs out of GPU memory in PhysX (which then stops with CUDA error 700) scales its GPU's Workers down instead of retrying at the same count; this applies to every benchmark. A Worker that exits for a planned recycle while its GPU scales down is no longer reported as failed.

## 0.8.0b70 - 2026-11-20

- Add the partial, pinned ManiSkill integration with explicit task/robot/observation/controller profiles, GPU-vectorized Workers, reproducible simulator/assets builds and real-model correctness references; incomplete task/model acceptance remains documented.
- Preserve actual terminal masks and recycle simulator Workers when profile or vector width changes while retaining Policy replicas.
- Freeze ManiSkill vector width in the evaluation protocol, preserve complete seeded groups in Quick Test and probes, and derive official PPO native configurations independently from pinned upstream sources.
- Publish trajectory traces only after successful rollout cleanup, retain retry attempts and self-test timeout logs, and share one manifest PhysX binary pin across build and evaluation paths.
- Keep return-scored episodes out of binary success/failure statistics, including progress, autotune health and both shard merge paths.
- Merge ManiSkill profile return sums/counts and success counts separately, check complete record-tree coverage, and bind shards to checkpoint and Policy content identities. The Policy identity skips virtual environments and build trees under the Policy directory, and shard success rates use the same float tolerance as the ManiSkill metrics.
- Add simulator-free tests for ManiSkill profile validation, return-only scoring in results, metrics and autotune, ManiSkill shard merging and validation, Worker recycling on a task or vector-width change, and probe health during a planned recycle.
- Remove cross-task/robot transfer Policy examples and their evaluation claims while preserving the original 55-task and tabletop observation/controller contracts; list intended-task checkpoint candidates as unvalidated until native acceptance.
- Raise the ManiSkill autotune Worker cap from 2 to 16 so autotune can choose more simulator Workers per GPU, and stop counting a Worker that is exiting for a planned recycle as a lost Worker in autotune probes; this shared probe fix applies to every benchmark whose Workers recycle.
## 0.8.0b69 - 2026-11-20

- Add opt-in RoboTwin central rendering (`render_mode: central` in the manifest's `defaults`): evaluators
  simulate on the CPU without a GPU, recording each episode's visual scene construction, and
  `render_services_per_gpu` (default 2) render services per GPU replay it into a new render-only scene per
  episode and return the head and wrist RGB through shared memory. The RoboTwin adapter starts a GPU's services
  with its first Worker and stops them after each pass; benchmark adapters may now define `close()`, which
  the runtime calls after a pass's Workers stop. An evaluator that loses its service ends its Worker, so the
  task is requeued and the restarted Worker starts a new service, instead of recording failed episodes.
  Central rendering supports `demo_clean` with qpos actions, a seed cache and videos off. On one RTX 4090 it
  evaluated 50 tasks × 2 episodes at 149.1 steps/s against 102.1 for native K6/G2 (K12/G3, CUDA MPS on both,
  mean of two arms each), with every episode's Policy images and actions identical; see
  `benchmarks/robotwin/CENTRAL_RENDER.md`. Native rendering stays the default.

## 0.8.0b68 - 2026-11-19

- RoboCasa365 review follow-ups: a failing task's own error is no longer replaced by an environment
  close error, the Worker `PYTHONPATH` has no empty entry when none was set, and the README tables
  drop the "partial integration" label now that the target50 native comparison is accepted.

## 0.8.0b67 - 2026-11-19

- Add the RoboCasa365 multi-task adapter, native five-slot evaluation groups, pinned simulator/assets,
  and official Diffusion Policy example. Freeze all 50 tasks, horizons, pretrain scenes and scoring.
- Correct EGL context ownership and cleanup, including partially constructed renderers, and stabilize
  seeded scene sampling. The runtime builder pins the source, patch and resulting-file hashes.
- Make self-test reset and render twice and Quick Test execute one native five-slot group.
- Add public grouped Policy lifecycle profiling and simulator-operation markers, plus simulator-free
  checks for task accounting, configuration, factory sizing, sharding and profiling.

## 0.8.0b66 - 2026-11-14

- Add the `simpler_env` benchmark (protocol `simpler-env-v1`, action `simpler_env.ee-delta-axangle-v1`) with
  three separate suites transcribed from SimplerEnv's official RT-1 scripts: `google_robot_visual_matching`
  (864 episodes), `google_robot_variant_aggregation` (1,722 episodes, without the two alternative-camera
  variants that SimplerEnv's own average leaves out), and `widowx_visual_matching` (96 episodes). Each episode
  is built, reset, stepped, and scored as SimplerEnv's `maniskill2_evaluator.py` does it, with the policy camera
  and the current instruction as the observation and the 7-value `env.step` action plus a terminate signal.
  `benchmarks/simpler_env/build-runtime.sh` builds SimplerEnv and ManiSkill2_real2sim at pinned commits on
  CPython 3.11 with SAPIEN 2.2.2 and the TensorFlow stack of SimplerEnv's RT-1 inference.
- Add `examples/rt1/`: an RT-1-X Policy built on SimplerEnv's `RT1Inference`, a runner for SimplerEnv's
  official scripts, and an episode-by-episode comparison. The runner binds its output directory to one run
  identity and reuses a finished invocation only when its command line and episode records still match. The
  comparison matches every native invocation to one frozen variant, including its observation camera and
  policy configuration, and `--strict` fails on missing, duplicate, unknown, or unpaired episodes.
- A SimplerEnv result is `formal` only when it holds every episode of the full matrix. One shard's
  `official_result` is `partial`, and `benchmark.formal_selection` records whether the requested workload is
  the full matrix. Shards from different hosts or install directories merge, and `shard_merge` runs without
  the Vulkan ICD check. `build-runtime.sh` fails when the venv holds anything other than the lock and the two
  checkouts.

## 0.8.0b65 - 2026-11-14

- Add an OpenVLA Policy for the four fine-tuned LIBERO suites, with pinned checkpoints and model code,
  CPU image preprocessing, and BF16/FlashAttention2 inference through the standard Policy lifecycle.
- Build the OpenVLA Policy and CLI in a separate pinned Python 3.11 environment while using the
  standard LIBERO simulator Worker and its existing package versions.
- Add a pinned official Native evaluation entry point and per-episode Kit/Native comparison.

## 0.8.0b64 - 2026-11-14

- RoboTwin evaluators no longer render `front_camera`. RoboTwin renders four cameras for every observation, and
  the Policy reads three of them (head and the two wrist cameras); the front camera's image was rendered and
  dropped. The camera is still created, so each scene is built as before, and every camera has its own renderer:
  the three images the Policy reads and the joint state are bit-identical (4 seeds, about 31 observations each).
  At K48/g8 the twelve evaluators and two Policy replicas on a GPU share it, and an observation of three cameras
  takes 121 ms in a 500-episode run against about 30 ms for one process alone, so one camera less shortens every
  observation.
  On four RTX PRO 5000 GPUs at K48/g8 with the longest tasks first, a 5,000-episode run takes 3,851 s instead of
  4,262 s (3,881 s instead of 4,295 s from launch to exit), steady throughput rises from 511 to 569 steps/s, GPU
  memory is unchanged (62.4-65.2 GB peak per GPU), and every episode equals the official evaluation. In the
  default task order, which a first run without a run-cache entry uses, the same run takes 4,023 s (4,119 s from
  launch to exit, of which replica loading took 94 s instead of 29 s), again with every episode equal to the
  official evaluation, which takes 63,068 s on the same GPUs. Settings that read every camera (video, the viewer,
  point clouds, depth, segmentation, observer or third-view data) render all four as before, and
  `ROBOTWIN_SKIP_UNREAD_CAMERAS=0` turns the change off.

## 0.8.0b63 - 2026-11-14

- RoboTwin eval sessions free each finished task's SAPIEN scene before the next task starts. `Base_Task.close_env`
  leaves the last scene attached to the task object, and `click_bell` and `click_alarmclock` store a bound method
  on their task object (`self.check_arm_function = self.is_left_gripper_close`), a reference cycle that kept the
  scene of every finished task of those two kinds on the GPU until the cyclic garbage collector ran. Over a
  5,000-episode run each evaluator grew from about 3 GB to 4.4-5.7 GB, and at K48/g8 on four RTX PRO 5000 GPUs the
  last minutes, which run those two short tasks, reached 72.8 of 73.4 GB per GPU and hit out-of-memory errors. The
  launcher now stores `check_arm_function` as the gripper method's name and returns the same bound method on every
  read, and it clears the evaluator's globals and collects after every task. The same 5,000-episode K48/g8 run now
  peaks at 63.3-64.1 GB per GPU (57.2-58.9 GB in its last five minutes), takes 4,262 s instead of 4,285 s, and every
  episode equals the previous run and a full 5,000-episode run of the official evaluator.

## 0.8.0b62 - 2026-11-14

- RoboTwin evaluators no longer create the observer camera and the two world cameras when video logging and
  point-cloud, observer, third-view and segmentation data are off; they never take a picture in such an
  evaluation. Segmentation data keeps them because scene entities are numbered in creation order. The three cameras the Policy reads keep the same images (12 first observations compared pixel by
  pixel). Each camera costs GPU-driver calls when a scene is built, which queue across evaluator processes: at 48
  processes on four RTX PRO 5000 GPUs the first observation of a new scene drops from 6.3 to 5.3 s, and a
  500-episode K48/g8 run from 643 to 629 s with every episode equal to the official evaluation.
  `ROBOTWIN_SKIP_UNUSED_CAMERAS=0` keeps them.

## 0.8.0b61 - 2026-11-14

- Run cache: an evaluation stores the searched `K`/`g` and each task's mean episode time, keyed by the kit
  version, manifest, workload, checkpoint, Policy config, GPU models, CPU quota and CUDA MPS. The next
  evaluation with the same key skips the search (`"mode": "cached"`). `--run-cache refresh|off` searches again
  or leaves the cache alone. On four RTX PRO 5000 GPUs the RoboTwin search took 1,130 s of a 1,827 s run.
  An evaluation that ran out of GPU memory or lost a Worker stores nothing and drops the cached `K`/`g`.
- The formal pass hands out the longest tasks first when the run cache or this evaluation's probes have measured
  them; unmeasured tasks go first. On four RTX PRO 5000 GPUs at `K48/g8`, longest-first cut the 500-episode
  RoboTwin run from 655 s to 579 s (one run each), mostly from the tail.
- `--profile` records RoboTwin episodes: its launcher, which has its own Policy client, writes the `episode` and
  `policy.<operation>` NVTX ranges through Kit's helper. It used to record nothing.
- `diagonal` autotune, with the manifest's `autotune_replica_memory_backoff` (on for RoboTwin): when a replica
  step's `K = r * g` is predicted not to fit in GPU memory, it tries smaller `K` that fit before stopping, and a
  step that runs out of memory moves to the next smaller `K`. On four RTX PRO 5000 GPUs the RoboTwin search
  stopped at `K32/g4` because `K64/g8` did not fit, while the measured `K48/g8` was 32% faster.

## 0.8.0b60 - 2026-11-14

- Policy replicas on different GPUs now start in parallel; replicas on the same GPU still start one at a time.
  With two replicas on each of four RTX PRO 5000 GPUs, Workers used to wait about 100 s for eight serial loads.
  Commands to the CUDA MPS control daemon are serialized, since it refuses concurrent connections.
- RoboTwin draws each episode's language instruction with the suite's `instruction_seed_limit` instead of the
  number of episodes per task in this run. A run or autotune probe with fewer episodes per task than the
  protocol used to draw different instructions for the same seeds, so its episodes differed from the formal run
  (99 of 250 at five episodes per task).
- RoboTwin work items hold one episode instead of ten (`episode_shard_size: 1`). On four RTX PRO 5000 GPUs at
  `K16/g4`, steady-state throughput is the same for 5-, 2- and 1-episode items, while the end-of-run tail
  shrinks: the whole-run rate rises from 81% (5-episode) to 91% (1-episode) of steady state. Ten-episode items
  also left too few items for autotune to measure `K32`.

## 0.8.0b56 - 2026-11-14

- The StarVLA RoboTwin demo (`examples/starvla/robotwin/demo.yaml`) no longer sends joint state to the
  Policy. The official StarVLA RoboTwin evaluator drops the state before calling the model, and the technical
  report's RoboTwin results were produced without it. With the state, the demo scored 190/500 on the report's
  500 episodes instead of 230/500, and disagreed with the official evaluator on 14 of 40 compared episodes (#108).

## 0.8.0b35 - 2026-11-10

- Add the `rlbench` benchmark with the `peract_18` suite (protocol `rlbench-peract-v2`): the PerAct 18-task
  reproduction profile, not all of RLBench. Each task replays PerAct's 25 released test episodes from their
  stored variation and random state, with PerAct's four 128x128 cameras (RGB, depth, point cloud, and
  calibration), low-dimensional state, the instruction, and key-frame end-effector actions executed by
  RLBench's motion planner (`rlbench.ee-pose-planning-v1`, 9 `float64` values), for at most 25 actions.
  `benchmarks/rlbench/build-runtime.sh` builds CoppeliaSim Edu 4.1, PyRep, the PerAct RLBench and YARR
  forks, PerAct, and the test split on CPython 3.11 after the user accepts the CoppeliaSim Edu and RLBench
  licences by passing `--accept-licenses`, and checks every task's test episodes against frozen digests.
  Each episode is reset once from its stored state, as PerAct's `eval.py` does. Records carry
  `initial_scene_position_error_m`, which compares the scene with the recorded first frame object by object
  (by handle, over the object list captured when the task is loaded). The build resets each of the 450 test
  episodes on a freshly loaded task and compares the result with the frozen list of episodes that start more
  than 1 cm off, `benchmarks/rlbench/peract-initial-scenes.json`.
- Add `examples/peract/`: a Policy for the released PerAct 600k checkpoint, a runner for PerAct's own
  `eval.py`, and an episode-by-episode comparison.
- RLBench sharding is disabled until cross-shard Policy and checkpoint identity can be verified; the native
  runner checks episode coverage and PerAct's single-task or multi-task CSV metrics before reporting completion,
  and native comparison rejects missing or mismatched test-episode inputs.
- Preserve RLBench camera calibration precision and the collision-ignore observation so the PerAct Policy
  reproduces YARR's initial and subsequent input preparation.
- Run a formal RLBench evaluation as PerAct's `eval.py` does: one simulator process, all 18 tasks in PerAct's
  README order (`EVALUATION_ORDER`). RLBench keeps simulator state across task loads, so the outcome of an
  episode depends on the tasks that ran before it in the same process. Runs with fewer episodes per task
  still spread single episodes over the workers.
- Allow the native PerAct runner to report and verify YARR's statistics for a single completed episode.
- Fix and record `PYTHONHASHSEED=0` in RLBench simulator and native evaluator processes. The pinned
  `push_buttons` task constructs distractor colors from a set, whose order otherwise differs across Python
  processes despite matching NumPy states. The comparison rejects records without this execution contract.

## 0.8.0b33 - 2026-11-08

- A Policy replica that dies during an autotune probe, for example killed at a container memory limit, now
  rejects that candidate as `policy_replica_failure`, and the search keeps the last accepted configuration.
  It used to abort the whole evaluation. Outside a probe, a dead replica still stops the evaluation.

## 0.8.0b32 - 2026-11-08

- The `diagonal` autotune no longer ends the whole search when a `K` probe has no steady-state window, which
  means only that the probe was too small for `K` Workers. Only the doubling of `K` ends; the replica steps
  still run, and a replica step without a window is compared with the previous step on elapsed rates. On
  RoboCasa, whose 24 tasks give `K=16` no window, the search used to stop at `g=1`.

## 0.8.0b31 - 2026-11-08

- Add an offline testbed for autotune strategies. `python -m roboscope_kit.runtime.benchmark.autotune_testbed`
  builds a versioned workload record from an evaluation's `autotune/` outputs and replays it through the
  unchanged controller, so any registered strategy runs and is scored without a GPU. A K/g the record does not
  hold stops the search and is reported, never interpolated. The real workloads are the RoboCasa runs from #80,
  as the table and as a record of two searches and a fixed-K/g sweep, and such records for LIBERO
  and a 500-episode RoboTwin subset. Scores include an end-to-end estimate and a
  no-tuning baseline, and tests apply a per-workload regression rule. It is a development tool: evaluations do
  not import it, and search behavior does not change. See `docs/autotune-testbed.md`.

## 0.8.0b30 - 2026-11-06

- Add `examples/xpolicylab/compare_native.py`, which runs a Kit RoboDojo run's tasks and layouts through the
  upstream native entry point and compares them episode by episode.

## 0.8.0b29 - 2026-11-06

- Add LIBERO-Pro (`--benchmark libero_pro`, protocol `libero-pro-v1`): the 16 released single-perturbation
  suites `libero_{goal,spatial,10,object}_{object,swap,lan,task}` (Object, Position, Semantic, Task), each 10
  tasks × 50 initial states at its base suite's horizon. `benchmarks/libero_pro/build-runtime.sh` builds
  LIBERO-PRO `eafdb80` on CPython 3.11.18 and places the 320 task files of the `zhouxueyang/LIBERO-Pro`
  dataset at `c86fc3b`, each checked against `task-files.sha256`. The Policy receives the instruction of the
  perturbed BDDL file, not the file-name-derived `Task.language`, which would undo the Semantic and Task
  perturbations. Environment and combined perturbations have no frozen files and are not supported.
- The shared LIBERO worker gains `--max-steps` and `--instruction-source`; LIBERO and LIBERO+ keep their
  suite horizons and `Task.language`.
- The StarVLA example adds a `libero_pro` demo, and `starvla_policy.py` serves LIBERO-Pro with the LIBERO
  image preprocessing.

## 0.8.0b27 - 2026-11-06

- The Policy socket protocol gains a MessagePack encoding: arrays travel as `bin` values with their dtype
  and shape instead of base64 inside JSON. A RoboDojo observation with three 640×480 RGB frames takes about
  2 ms per round trip instead of 56 ms. A client offers it in `health` and uses it only when the server
  lists it, and the server answers each frame in the encoding it arrived in, so Policies on an older
  roboscope-kit keep working over JSON. RoboDojo Workers prefer MessagePack; the other benchmarks still
  use JSON. `PolicyClient` takes `encoding=` (default `ROBOSCOPE_POLICY_ENCODING`, else `json`), and
  `msgpack>=1.0.8,<2` is now a dependency.

## 0.8.0b26 - 2026-11-05

- Add the `robomimic` benchmark with the `ph_low_dim` suite (protocol `robomimic-v1`): the robomimic v0.1
  Lift, Can, Square, Transport, and Tool Hang tasks with low-dimensional observations, 50 seeded episodes
  per task, the checkpoints' rollout horizons, and upstream `run_trained_agent.py` rollout semantics.
  `benchmarks/robomimic/build-runtime.sh` builds the pinned CPython 3.11 environment (robomimic v0.4.0,
  robosuite v1.4.1, MuJoCo 2.3.7, torch 2.4.1) and verifies the frozen initial-state digests of every task.
- Add `examples/robomimic/`, a Policy for the five robomimic v0.1 model-zoo PH low-dim BC-RNN checkpoints,
  with a checksum-verifying downloader and a per-seed comparison against upstream `run_trained_agent.py`.

## 0.8.0b25 - 2026-11-05

- Add `--profile`, which runs each Worker under Nsight Systems and captures its first episode, starting from
  `PolicyClient`'s `episode` range, into `<output-dir>/profile/`. It needs `nsys` on `PATH` and
  `--quick-test` or a fixed `--concurrency K --replicas G`, and `manifest.json` records `"profile": true`.

## 0.8.0b24 - 2026-11-05

- `PolicyClient` marks each episode and each Policy request with NVTX ranges when the process runs under
  Nsight Systems with `ROBOSCOPE_PROFILE` set. The ranges go through Nsight Systems' own injection library,
  so no package is added to any environment; without profiling, requests run unwrapped.

## 0.8.0b23 - 2026-11-05

- The StarVLA example's `prepare_snapshot.py` now also downloads the Qwen base model's configuration and
  tokenizer from Hugging Face at a pinned revision, so a prepared snapshot is complete. The Policy no longer
  downloads it from OSS at load time: the `BENCHMARK_BASE_*` variables, `ROBOSCOPE_STARVLA_BASE_CACHE`, and
  `ossutil` are gone from the example, and a snapshot without the metadata stops with the command to fetch it.

## 0.8.0b22 - 2026-11-05

- Rebuild RoboTwin's seed-generation identities without the former platform's protocol name or scanner
  commit. The pinned seed archive and evaluation inputs are unchanged, but generation digests and result
  identities change. Build a new RoboTwin runtime before running the updated manifest.
- Correct the pinned RoboTwin runtime commit to the deterministic result of the documented build patch.

## 0.8.0b21 - 2026-11-05

- Protect evaluation and shard-merge output directories with an exclusive, temporary run lock.
  Preserve existing results, allow retries after preflight failures, and create error logs only on failure.
- Preserve runtime exception tracebacks after logging failures and releasing the output reservation;
  only preflight and reservation failures use concise CLI errors.
- Keep simulator build self-tests repeatable and document separate output directories for completed runs.

## 0.8.0b20 - 2026-11-05

- Remove unreachable RoboTwin seed-cache fallbacks for manifests without a benchmark protocol.
  The factory already requires that protocol to select the task list.

## 0.8.0b19 - 2026-11-05

- Remove unused CLI progress-callback plumbing left after the old progress contract was removed.
  Autotune probes continue to report progress to the tuner.

## 0.8.0b18 - 2026-11-05

- Remove `roboscope_kit.runtime.hil`, the model components for the former platform's separate robot-side
  HIL service. The simulation benchmark runtime does not use these components.

## 0.8.0b17 - 2026-11-05

- Remove the hosted-platform OSS checkpoint downloader. `--checkpoint-source` now accepts only an
  existing absolute local path; `--checkpoint-dir` and the `BENCHMARK_CKPT_*` settings are removed.

## 0.8.0b16 - 2026-11-05

- Fix optional security-token handling in the StarVLA example.

## 0.8.0b15 - 2026-11-04

- RoboDojo builds no longer refuse accounts with `$HOME/miniconda3`. `build-runtime.sh` removes the upstream
  installer's activation of that path, and ignores `PYTHONPATH`, `PYTHONHOME`, and `VIRTUAL_ENV`.

## 0.8.0b14 - 2026-11-04

- Wait up to 15 minutes for the new version on the PyPI index in the post-release install check. The previous
  3-minute wait was shorter than the index's 10-minute CDN cache, so 0.8.0b13 failed the check after publishing
  correctly. The package is unchanged.

## 0.8.0b13 - 2026-11-04

- Add `examples/xpolicylab/`, a Policy that serves an XPolicyLab policy from the pinned RoboDojo checkout on
  the `robodojo` benchmark, following XPolicyLab's reference episode loop through per-step observation
  updates. `Simate_beta` is the validated configuration. The package runtime is unchanged.

## 0.8.0b12 - 2026-11-04

- Remove the unused `calculate_k_limits`, `KLimits`, `calculate_g_limit`, and `build_adaptive_k_candidates`
  from `roboscope_kit.runtime.autotune`. They were internal and no runtime path called them.

## 0.8.0b11 - 2026-11-03

- Add RoboDojo simulation support through the standard Policy and benchmark runtime. The pinned manifest
  covers 42 base tasks and 12 randomized variants with their upstream episode limits. Policies may declare
  per-step observation updates; asynchronous observation delivery and several upstream runtime candidates
  remain opt-in. The runtime patches are adapted from the RoboDojo work by @QLL-CCDD.

## 0.8.0b10 - 2026-11-01

- Use the diagonal search on every benchmark. CALVIN, LIBERO-Plus, MetaWorld, and RoboCasa probes now grow
  with K, as LIBERO and RoboTwin probes do, so every probed worker gets `probe_items_per_worker` work items
  and the steady-state estimator has a window. CALVIN takes a longer prefix of the evaluation sequences
  (at most 1,000); LIBERO-Plus, MetaWorld, and RoboCasa take a longer prefix of one nested task order
  (`nested_task_prefix`), so each probe repeats the episodes of every smaller probe. With three items per
  worker, RoboCasa's 24 tasks cover up to K=8 and MetaWorld's 50 tasks up to K=16. The four manifests no
  longer pin `autotune_strategy: two-phase`. With `two-phase`, the probes keep their fixed size.

## 0.8.0b9 - 2026-11-01

- Make `diagonal` the default autotune strategy. On LIBERO-Long with one RTX 4090 it selected K12/g3 in
  three of three launches, against K4/g1 or K9/g1 for `two-phase`, and evaluated 1.81x faster. The CALVIN,
  LIBERO-Plus, MetaWorld, and RoboCasa manifests pin `autotune_strategy: two-phase`, because their probes
  are not sized by K and so give the steady-state estimator no window at higher K. A manifest without
  `autotune_strategy` now gets `diagonal`, the `steady` throughput estimator, and
  `probe_items_per_worker: 3`.

## 0.8.0b8 - 2026-10-31

- Run the kit standalone:
  - The CLI takes every path as an argument: `--benchmark-manifest` (required, also for `shard_merge`),
    and `--policy-config` for the Policy process contract.
    `load_policy_runtime_config(path)` takes the path; `POLICY_CONFIG_PATH` is removed.
  - The benchmark manifest is `benchmark-manifest.json`, schema 3 (`BenchmarkManifest`,
    `load_benchmark_manifest`, module `runtime.benchmark.manifest`). Relative `runtime` paths resolve against
    the manifest's directory. RoboTwin runs its launcher with the kit's own interpreter.
  - Each benchmark lives in `benchmarks/<benchmark>/` with its manifest and a `build-runtime.sh <install-dir>`
    that builds the pinned simulator environment and copies the manifest there. LIBERO gets its first build
    script; RoboTwin's launcher and seed tools move from `benchmarks/robotwin_official/`.
  - A shard records its build as the kit version and the manifest's SHA-256, and the merge requires both
    to match.
  - Simulator workers import the kit from a directory that holds only `roboscope_kit`, so a pip-installed
    kit no longer exposes its `site-packages` to the simulator's interpreter.

## 0.8.0b7 - 2026-10-31

- Evaluate at a fixed K/g with `--concurrency K --replicas G`, which skips autotune probing and records
  `mode: fixed` in `result.json`, so one configuration can be measured or reproduced through the public
  CLI. Both flags are required together and cannot be combined with `--quick-test` or
  `--autotune-strategy`.

## 0.8.0b6 - 2026-10-31

- Add the opt-in `diagonal` autotune strategy (`autotune_strategy: diagonal`). It ramps workers on one
  replica per GPU until doubling K gains less than `autotune_worker_knee_gain` (25%); a step the worker
  cap shortens must gain the same share of linear scaling. It then adds one replica per GPU at a time with
  K scaled by the measured workers per replica, keeping a step while it gains at least
  `autotune_replica_minimum_gain` (3%). The worker cap comes from the marginal CPU cost of one worker,
  fit from two probes, so policy-server and controller CPU is not charged to workers; before two probes
  exist it uses the manifest's per-worker CPU estimate. A step whose busiest GPU would run out of memory,
  extrapolated from the replica footprint and the marginal memory per worker, is skipped. Probes the
  strategy measures but does not keep are marked `rejected` in `selection.json`, the selection reports
  the selected probe's bound hint, and replica-phase probes are listed in `g_trials`. `two-phase` stays
  the default for every benchmark.
- Choose the autotune strategy per evaluation with `--autotune-strategy`, which overrides the manifest's
  `autotune_strategy` without changing the manifest file. An unknown name fails before the evaluation
  starts.
- Put autotune strategies behind one interface. `register_strategy(name)` adds a K/g search that a
  manifest selects with `autotune_strategy: <name>`; every strategy measures through the shared
  controller, which owns probe execution, resource and correctness checks, the time budget and
  `selection.json`. `selection.json` records the strategy and the throughput estimator in `limits`, and both
  strategies write the same `bounds`, which now include `max_workers_hard`. `select_k` and the diagonal
  strategy share one set of CPU, GPU-utilization and throttle limits.
- Measure probes at steady state. `steady_steps_per_s` (with its `steady_window`) is the throughput of
  K concurrently busy workers: each worker's first item, which carries environment creation and Policy
  warm-up, is dropped, and so are the items that finish after the first worker runs out of work. Select
  it with `autotune_throughput_estimator: steady`; it is the default for the diagonal strategy, and a
  probe without a steady-state window is rejected as `no_steady_window`. The default `elapsed`
  estimator of `two-phase` is unchanged.
- Size LIBERO and RoboTwin probes by K with `probe_items_per_worker`, so every probed worker gets that
  many work items. It defaults to 3 (one warm-up and two measured items) with the steady estimator and
  to 0, the fixed probe size, otherwise. LIBERO keeps its task set and adds episodes per task, counting
  `chunk_size` episodes per item, capped at the 50 initial states of a task. RoboTwin first adds tasks
  from one nested order, then whole work items per task, capped at the episodes of the formal
  generation. Either way every probe repeats the episodes of each smaller probe.
- Compare a probe's success rate with the baseline on the episodes both ran (`record_success` in
  `result.json`, `matched_episodes` in the probe health). Probes with identical workloads, the default,
  compare exactly as before.
- Record per-item completion times in `result.json` (`item_timeline`): the time the controller first sees
  each work item completed. Partial results, which RoboTwin and RoboCasa publish per episode, do not count.
  The controller reads completed items from the same queue scan it uses for progress.

## 0.8.0b5 - 2026-10-31

- Add one StarVLA demo per benchmark under `examples/starvla/<benchmark>/`: LIBERO, LIBERO-Plus, RoboTwin,
  RoboCasa, CALVIN, and MetaWorld. Each `demo.yaml` pins a published checkpoint, the StarVLA revision, and
  the inference configuration; `prepare_snapshot.py` builds the run snapshot from it.
- Add `starvla_libero_policy.py`, the LIBERO Policy behind the technical report's LIBERO-Long results. It
  follows the StarVLA `eaa51c4` LIBERO client.

## 0.8.0b4 - 2026-10-31

- Move the X-VLA example to `examples/xvla/`.

## 0.8.0b3 - 2026-10-31

- Add the StarVLA Policy as an example under `examples/starvla/`. It is the Policy behind the StarVLA
  measurements in the RoboScope Kit technical report.

## 0.8.0b1 (Beta, published 2026-10-30)

- Rename the SDK to RoboScope Kit. Install it with `pip install roboscope-kit` (previously
  `roboscope-inference-sdk`) and import it as `roboscope_kit` (previously `roboscope_inference_sdk`).
  `importlib.metadata.version()` now takes `"roboscope-kit"`. No compatibility alias is provided.
- Move the package source from `packages/roboscope-inference-sdk/` to `packages/roboscope-kit/`.

## 0.7.0b77

- Add an opt-in CUDA MPS mode for Policy replicas: `--cuda-mps` on the
  benchmark CLI, off by default. The runtime owns a
  private MPS control daemon for the run, attaches every replica to it,
  fails if a replica does not attach, terminates a replica's MPS clients
  before signalling it, and records the session in `result.json`. Autotune
  probes run under the same mode as the formal pass.

## 0.7.0b76

- Revert the MetaWorld runtime, autotune, native-reference and MPS changes
  because they regressed the autotune algorithm. Restore the b59 runtime
  and autotune behavior.

## 0.7.0b59

- RoboTwin renders one observation per refresh. The evaluator loop now asks the
  Policy client whether an observation is due, so steps at chunk or stride
  boundaries no longer render twice and stride 1 matches the official cadence.
- Keep the per-step observation cadence under randomized lighting, the viewer,
  video logging and point-cloud observations, whose output or RNG stream depends
  on every render.
- The StarVLA official Policy declares its action horizon as its observation
  stride, replacing the external stride-16 launcher wrapper.

## 0.7.0b58

- Move PyPI upload, artifact-hash verification and clean-install verification to
  GitHub Actions after the full compatibility gate.
- Require Python 3.11 or newer for installation and runtime use; remove the
  Python 3.8–3.10 compatibility tier and its CI/dependency branches.
- Define maintained CPython support by the upstream lifecycle, currently
  Python 3.11–3.15, and align package metadata and Ruff with that baseline.
- Use Hatchling for wheel and source-distribution builds with SPDX metadata.
- Gate changes on installed-artifact imports, the existing regression suites,
  Python 3.11 API checks and the declared interpreter matrix in CI.
- Retain strict zip length validation; remove the Python 3.8-only API workarounds
  from this candidate. Older pinned simulator environments require separate
  upgrades before adopting this SDK.

## 0.7.0b50 (Beta)

- Add reproducible builders for CALVIN, RoboCasa, RoboTwin and LIBERO+ runtimes.
- Lock source revisions, asset checksums and the restored CALVIN dependency set.
- Include RoboCasa kitchen/GR1 assets and RoboTwin embodiment path preparation
  in their builders; use CALVIN's validation long-finger Panda configuration.
- Align RoboTwin Quick Test preparation with its single-task workload.

## 0.7.0b49 (Beta)

- Restore the validation long-finger Panda geometry in CALVIN runtime preparation.

## 0.7.0b48 (Beta)

- Cross-instance sharding is an opt-in Beta.

- Bound automatic shard counts by work-item capacity and reject invalid partitions before autotuning.
- Validate shard protocol identity, per-item ownership and per-shard accounting before merging.
- Accept MetaWorld evaluation configuration in the record-tree merge CLI.

## 0.7.0b47

- New `roboscope_inference_sdk.runtime.benchmark.suite_sizes.suite_total_records(benchmark, suite)`:
  how many records one formal run of a suite produces, for callers that must split a run before any
  instance exists.
  Covers LIBERO, RoboTwin, CALVIN, RoboCasa and MetaWorld MT50 (50 tasks x 50 episodes).
  `test_benchmark_suite_sizes` checks the table against the runtimes' task lists. LIBERO+ has no fixed size
  and returns `None`.

## 0.7.0b46

- New `roboscope_inference_sdk.runtime.benchmark.shard_reduce.merge_shard_results`: merges the
  `result.json` of every shard into one result using only those documents, with no simulator,
  benchmark factory or record tree on the merging machine. Coverage is established by accounting
  (shard indexes exactly `0..N-1`, one benchmark/suite/protocol, record counts summing to the
  `full_total_records` each shard recorded). `shard_merge` remains the record-level validator.
- CALVIN and MetaWorld now support sharding. Their `aggregate()` demands the whole workload and
  raised on a shard's subset, so a sharded run failed after the evaluation had finished. Sharded
  runs now call an optional adapter `aggregate_partial()`, which reports raw per-sequence lengths
  (CALVIN) or per-task counts (MetaWorld) and withholds metrics that are undefined on a subset
  (`avg_seq_len`, `success_at_5`, the MetaWorld difficulty macro `score`). The official result is
  derived after merging, where full coverage of every sequence or task is asserted. Single-instance
  `aggregate()` still requires complete coverage.

## 0.7.0b45

- Cross-instance episode sharding for the benchmark runtime: `--shard-index` with
  `--shard-count` (or workload-derived, one shard per `--shard-episodes` episodes)
  deterministically partitions the formal evaluation pass across independent GPU
  instances; autotune probes stay unsharded on every instance.
- New `roboscope_inference_sdk.runtime.benchmark.shard_merge` module: validates the
  shard partition (disjoint items, full coverage, terminal accounting) and merges
  shard results with count metrics only, keeping per-shard rate metrics as provenance.

## 0.7.0b43

- Add the MetaWorld MT50 benchmark (`metaworld`, protocol
  `metaworld-v1`, suite `mt50`). The SDK-native adapter reuses the pinned
  upstream `metaworld.evaluation.evaluation` loop over one frozen
  `MT50(seed=42)` training-goal artifact and scores the four-difficulty macro
  average (`difficulty_macro_success_rate`).
- MetaWorld observations come from the resolved evaluation config: one to four
  configurable `uint8` camera features plus fixed `float32[4]` proprioception and
  the verbatim official task instruction.
- Add `--evaluation-config` to the unified benchmark runtime entrypoint. The
  resolved configuration feeds both the evaluator workers and the Policy `load`
  session, so both sides see the same observation features.
- Bump the Policy process contract to `schema_version` 2 with an optional
  `benchmark_config` declaration; readiness/preflight returns the declaration
  without importing the Policy or loading a model.

## Changes between 0.7.0b5 and 0.7.0b36

- Benchmark docs: remove the retired `docs/robotwin-vectorized-runtime.md`
  archive and the redundant `docs/benchmark-results.html` mirror, and fold
  the archived report's benchmark machine specification, bit-exact fidelity
  verification, champion resource profile, and cache-grow/recycling analysis
  into `docs/benchmark-results.md`.
- RoboTwin runtime preparation: reconstruct the protocol-pinned pristine
  checkout from committed Git objects for every run, apply the deterministic
  Python 3.8 annotation patch as a fixed derived commit, attach large simulator
  assets as read-only inputs, and generate each formal seed generation against
  that clean checkout. The launcher now derives its complete evaluator
  instrumentation from the pinned source instead of relying on manual
  shared-disk patches.
- Benchmark autotune: run every concurrency candidate against the same fixed,
  representative workload and reject candidates whose success rate falls more
  than 15% below the minimum safe-concurrency baseline. This keeps stateful
  third-party Policies at the last correctness-preserving K/g pair.
- Policy action contracts: every Policy declares one action representation per
  supported Benchmark. The runtime validates the identifier and requires all
  loaded replicas to resolve the same contract before evaluation starts.
- Benchmark action routing: RoboTwin and CALVIN adapters translate the
  negotiated action contract into their official worker execution modes.
- RoboTwin observation cadence: Policies may declare a positive observation
  stride. Every inference boundary refreshes the current observation, and the
  resolved value and source are recorded in execution metadata.
- Benchmark protocol manifests: schema version 2 carries benchmark-owned,
  versioned protocol definitions. RoboTwin pins its runtime, scanner source,
  suite seed selection, episode count, horizon, success rule, and aggregation.
- Immutable RoboTwin seed generations: the SDK can create and validate
  content-addressed cache directories whose manifest covers every task pickle,
  runtime source, scanner source, task configuration, and seed-selection rule.
- Formal RoboTwin runs now select one immutable seed generation by digest,
  validate its full 50-task identity before workers start, and record the
  protocol and generation identities in result metadata.
- RoboTwin cache provenance tooling provides a paired native/cache episode-state verifier.
- RoboTwin full runs: split each task into manifest-sized episode windows and
  interleave windows across tasks. Records retain their canonical per-task
  episode indices and seed-cache entries, while idle workers can take later
  windows from long-horizon tasks instead of waiting for one worker to finish
  all 100 episodes.
- RoboTwin cached evaluation: count a cached episode whose real scene setup is
  unstable as a zero-step failure and continue to the next canonical cache
  entry. The runtime no longer retries the same randomized seed forever or
  substitutes a different seed to complete the requested episode count.
- RoboTwin persistent sessions: apply worker-static seed-cache and video
  settings before launcher startup. Seed-cache-only planner setup is now
  enabled in session mode, and `--disable-video` no longer starts per-episode
  ffmpeg processes. Each completed window also closes its task-scoped Policy
  socket instead of accumulating idle client threads for the life of the
  launcher.
- Benchmark process lifecycle: make SDK-managed processes own their complete
  process group and keep RoboTwin evaluator sessions inside the worker group,
  so a rejected or timed-out autotune candidate fully releases simulator GPU
  contexts before the next candidate or formal evaluation starts. OOM
  classification now scans the complete diagnostic tail instead of losing an
  earlier CUDA allocation failure behind a final secondary traceback.
- Benchmark autotune: bound every real-episode candidate to 15 minutes and the
  complete tuning phase to 30 minutes, reject OOM/Worker-failure candidates as
  soon as the runtime observes them, and atomically persist accepted, rejected,
  timed-out, and running candidate state to record partial tuning progress. A rejected or timed-out
  candidate falls back to the last healthy K/g selection instead of failing the formal evaluation.
- RoboTwin worker/launcher: add an opt-in persistent evaluation session
  (`--eval-session`, enabled automatically for full runs with a seed cache)
  that keeps one launcher process alive across task work items. Combined with
  the new shared CuroboPlanner patch, the EE path pays cuRobo planner
  construction once per worker instead of once per task; a crashed task ends
  the session and the next task starts in a fresh process.
- RoboTwin launcher: skip the expert-only batch cuRobo `MotionGen` warmup
  during planner construction when the EE path runs with a seed cache. The
  batch instance is only reachable through the expert `play_once` grasp
  search, which the cache replaces, so its warmup is pure per-task planner
  construction overhead; `plan_single` EE planning semantics are unchanged.
- RoboTwin launcher: add the explicit `ROBOTWIN_ACTION_TYPE=ee`
  path for compact dual-arm end-effector actions while keeping qpos as the
  default. EE execution uses the official `take_action(...,
  action_type="ee")` and cuRobo planner even with a seed cache.
- CALVIN worker: add the `CALVIN_ACTION_TYPE=absolute` opt-in that
  reconstructs an absolute `(pos, quat_xyzw, grip)` tuple from a compact 7-dim
  action chunk, validating the quaternion xyz norm and rebuilding the
  non-negative `w`. The default stays the native relative 7-dim
  action contract.
- LIBERO runtimes: prepare LIBERO and LIBERO+ with run-local configuration and
  verify package, SDK worker, and benchmark asset paths in the actual simulator
  Python before evaluation. Shared simulator environments remain immutable and
  no longer depend on a baked LIBERO+ configuration path.
- Policy server: default `TORCHINDUCTOR_CUDAGRAPHS=0` on every policy replica
  process. Several simulator workers share one torch.compile policy
  replica; concurrent first-inferences of different input shapes each trigger a
  new CUDA Graph capture, and capture is device-level exclusive, so the workers
  collide with `beginAllocateToPool: already recording to mempool_id`. Disabling
  inductor cudagraph trees removes the capture session while keeping the
  compiled Triton kernels, so there is no measurable throughput loss on eval
  workloads. Callers can opt back in by setting `TORCHINDUCTOR_CUDAGRAPHS`
  explicitly in the adapter environment.
- RoboTwin worker: a non-OOM native evaluator failure with a positive exit
  code is recorded as a terminal failed item (episodes completed before the
  crash are kept and the remainder counted as failures) so the worker continues
  with the next task instead of aborting the whole evaluation pass. OOM and
  signal-terminated exits still restart the worker.

## 0.7.0b5 - 2026-08-14

- RoboTwin launcher: when episode cleanup (`end_episode`) fails while a Policy
  failure is already propagating, keep the original Policy exception as the
  top-level error and drop the cleanup failure instead of letting it replace
  the root cause in the native log tail.
- CALVIN worker: when episode cleanup fails after a failed sequence, keep the
  original `evaluate_sequence` Policy exception and traceback as the top-level
  failure and attach the cleanup error as its diagnostic cause instead of
  letting the cleanup error replace it.

## 0.7.0b3 - 2026-08-14

- Publish the SDK directly to PyPI. The unused TestPyPI gate is removed.
  Runtime is unchanged from 0.7.0b2.

## 0.7.0b2 - 2026-08-13

- RoboTwin runtime patch: select the episode instruction from the per-episode
  seeded `random` stream instead of the unseeded NumPy global RNG, so identical
  seeds yield identical instructions.

## 0.7.0b1 - 2026-08-13

- Remove the retired experimental RoboTwin vectorized runtime from official
  base-image bundles and preserve its design and benchmark report as archived
  documentation.

## 0.6.8b2 - 2026-08-13

- Scale down only the newest evaluator worker after an OOM and retry the
  interrupted work at the reduced concurrency.

## 0.6.8b1 - 2026-08-12

- Preparing the first production PyPI release.

Earlier `0.x` versions were internal image and TestPyPI builds.
