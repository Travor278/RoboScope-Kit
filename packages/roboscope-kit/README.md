# RoboScope Kit

[![MINT Lab@SJTU](https://img.shields.io/badge/MINT%20Lab%40SJTU-1565c0)](https://mint-sjtu.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.03850-b31b1b.svg)](https://arxiv.org/abs/2611.03850)
[![PyPI](https://img.shields.io/pypi/v/roboscope-kit)](https://pypi.org/project/roboscope-kit/)

`roboscope-kit` evaluates your model on standard robot simulation benchmarks. You implement one `Policy`
class; the benchmark runtime starts your Policy, drives the simulators, tunes the evaluation's concurrency,
and scores the results. The design and measurements are in the
[technical report](https://arxiv.org/abs/2611.03850).

RoboScope Kit needs Python 3.11 or newer. Create an environment with that Python and install the package
into it.

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install roboscope-kit
```

With conda:

```bash
conda create -n roboscope python=3.12 -y
conda activate roboscope
python -m pip install roboscope-kit
```

`roboscope --help` confirms the install. pip answers `No matching distribution found for roboscope-kit` when
it runs on Python 3.10 or older; `python --version` shows the Python in use.

The import name is `roboscope_kit`.

> Versions up to `0.7.0b77` were published as `roboscope-inference-sdk` and imported as
> `roboscope_inference_sdk`. From `0.8.0b1` on, use `roboscope-kit` and `roboscope_kit`; no alias is
> provided.

## Quick start

```python
import numpy as np

from roboscope_kit import ActionChunk, BenchmarkName, Policy, PolicyCapabilities, run


class UserPolicy(Policy):
    def load(self, context):
        self.model = load_model(context.checkpoint_path)
        return PolicyCapabilities(
            supported_benchmarks=(BenchmarkName.LIBERO,),
            required_features=("images.primary", "state.proprioception"),
            supported_suites={BenchmarkName.LIBERO: ("libero_10",)},
            supported_action_chunk_sizes=(1,),
        )

    def act(self, observation):
        return ActionChunk(np.asarray(self.model.predict(observation.features), dtype=np.float32))


if __name__ == "__main__":
    run(UserPolicy())
```

The runtime starts this script once per inference replica. It passes the staged checkpoint and the
benchmark contract to `Policy.load()`, then calls `act()` through a local socket. Your process never starts
a simulator or chooses how many evaluators run.

To run the whole path before you build a simulator, use the built-in `toy` benchmark: a 2-D reaching task
simulated in NumPy that ships in the package and needs no GPU:

```bash
roboscope build toy ./runtimes/toy
roboscope check toy
roboscope eval toy reach --policy ./runtimes/toy/reach_policy.py
```

Its build writes a manifest, a reference checkpoint and an example Policy,
[`reach_policy.py`](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/toy/reach_policy.py),
into `runtimes/toy`. It checks your installation and your Policy's interface in a few seconds on Linux or macOS; it is not a
benchmark and its numbers are not results. See the
[toy guide](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/toy/README.md).

A benchmark needs Linux x86_64 and a GPU. The shortest first run is robomimic with the Policy the repository
ships for its model zoo: a 6.4 GB simulator environment and five checkpoints of 39 MB in all.

```bash
git clone https://github.com/MINT-SJTU/RoboScope-Kit && cd RoboScope-Kit
roboscope build robomimic ./runtimes/robomimic
python examples/robomimic/download_model_zoo.py ./models/robomimic-zoo

roboscope eval robomimic ph_low_dim --quick-test \
    --policy "./runtimes/robomimic/env/bin/python examples/robomimic/robomimic_policy.py" \
    --checkpoint ./models/robomimic-zoo
```

The build needs `git` and `uv`; in a conda environment install uv with `python -m pip install uv`. The clone
provides the example Policy and its checkpoint downloader. `--policy` starts the Policy with the simulator environment's
Python, which holds the robomimic and torch the checkpoints need. The
[robomimic example](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/examples/robomimic/README.md) has the comparison with upstream.

LIBERO, LIBERO-Plus and LIBERO-Pro accept `float32` and `float64` actions and preserve their
precision through the simulator step. Existing `float32` Policies work unchanged. To return
`float64`, use roboscope-kit 0.8.0b91 or later in both the CLI and Policy environments; see the
[LIBERO action contract](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#4-libero-action-contract).

## How evaluation works

An evaluation takes:

- the **Policy** (`--policy`), the command that starts it, as you would type it in a terminal:

  | Policy | `--policy` |
  | --- | --- |
  | A script, with the Python that runs `roboscope` | `user_policy.py` |
  | Another Python | `"/opt/my-policy/bin/python user_policy.py"` |
  | Arguments | `"user_policy.py --precision bf16"` |
  | Environment variables | `"MY_SETTING=1 /opt/my-policy/bin/python user_policy.py"` |

  The Policy starts in the directory you run `roboscope` in. `roboscope` splits the command like a shell but
  starts it without one, so pipes, `;` and `source` do not work in it. When the Policy's Python cannot import
  `roboscope_kit`, this installation's copy is put on its `PYTHONPATH`. A `benchmark-config.json` beside the
  Policy script declares what a benchmark needs to know about the model; only MetaWorld reads one, for cameras
  other than its default.

- the benchmark's **runtime** (`--runtime`), the directory its simulator was built into. The
  `benchmark-manifest.json` there lists the benchmark's suites and protocol, points `runtime` at the benchmark's
  Python environment, simulator source, and assets, and sets the evaluation defaults. Relative runtime paths
  resolve against the manifest's directory. `--runtime` also takes a manifest file itself.

The simulators are not dependencies of this package. Each benchmark directory under
[`benchmarks/`](https://github.com/MINT-SJTU/RoboScope-Kit/tree/main/benchmarks) has a `build-runtime.sh` that builds the pinned simulator
environment into a directory you choose and copies the benchmark manifest there. The package ships these
scripts, and `roboscope build` runs them:

```bash
roboscope build libero
```

The runtime is built into `~/.roboscope/benchmarks/<benchmark>`. Runtimes take several GB to tens of GB, so the command
refuses a first build, before it downloads anything, when the disk has less free space than the benchmark
needs. To build elsewhere, give the directory (`roboscope build libero <dir>`) or set `ROBOSCOPE_HOME` to
build every runtime into `$ROBOSCOPE_HOME/benchmarks/<benchmark>`; `roboscope build` writes a `*` `.gitignore`
into the install directory when none exists, so builds inside a Git checkout stay untracked. A failed build continues from its finished steps when
the same command runs again. A runtime records its own path, so to move one to another disk, move the
directory and leave a symbolic link at the old path. After the build
it records the install directory in `~/.roboscope/runtimes.json` (or `$ROBOSCOPE_HOME/runtimes.json`), where `roboscope eval`
and `roboscope check` find it. `roboscope build` covers every benchmark in this package.

Before running the build script, `roboscope build` probes the benchmark's upstream endpoints (`pypi.org`,
`download.pytorch.org`, `github.com`, `huggingface.co`, `conda.anaconda.org`) with a short startup timeout.
When direct upstream access is fast, upstream defaults stay untouched. When an upstream endpoint is
unreachable or degraded and a verified mirror responds faster, `roboscope build` configures the mirror
transport (`PIP_INDEX_URL`, `UV_DEFAULT_INDEX`/`UV_INDEX_URL`, `ROBOSCOPE_PYTORCH_INDEX_BASE`,
`UV_PYTHON_INSTALL_MIRROR`, `ROBOSCOPE_GITHUB_MIRROR`/`GIT_CONFIG_PARAMETERS`, `HF_ENDPOINT`,
`ROBODOJO_ASSET_TRANSPORT`, and an isolated `CONDARC`/`MAMBARC`) while keeping every pinned commit, lock file,
and SHA-256 check unchanged, and adds selected mirror hosts to `no_proxy` when a proxy is active. Explicit
mirror or proxy environment variables are never overwritten; pass `--no-mirror` to disable probing and keep
upstream endpoints.

RoboDojo (under the
[NVIDIA Omniverse License Agreement](https://docs.isaacsim.omniverse.nvidia.com/latest/common/NVIDIA_Omniverse_License_Agreement.html))
and RLBench (under the
[CoppeliaSim Edu](https://www.coppeliarobotics.com/helpFiles/en/licensing.htm) and
[RLBench](https://github.com/stepjam/RLBench/blob/master/LICENSE) non-commercial licenses)
show their terms and ask before downloading anything; `roboscope build <benchmark> --accept-licenses`
(or `OMNI_KIT_ACCEPT_EULA=YES` for RoboDojo) accepts them without asking, as a script needs. The runtime
directory remembers the answer in `accepted-licenses.json`, so later builds and evaluations need neither.

Run the evaluation with `roboscope eval BENCHMARK [SUITE ...]`:

```bash
roboscope eval libero libero_10 \
    --checkpoint ./models/my-checkpoint \
    --policy user_policy.py
```

`--checkpoint` is a local path, made absolute and passed to `Policy.load()`. Prepare the checkpoint
before starting the evaluation. `toy` defaults to the reference controller it ships. The Policy command is checked
before every run. Without `--runtime`, the runtime `roboscope build` registered is used, then
`$ROBOSCOPE_HOME/benchmarks/<benchmark>`.
`--quick-test` runs a short real evaluation with one Worker and one Server; without it, the run is a full
scored evaluation. [Suites, tasks and episodes](#suites-tasks-and-episodes) selects what to run.
For LIBERO, LIBERO+, LIBERO-Pro, RoboTwin, RoboCasa GR-1 Tabletop and RoboCasa365,
`--videos all|failures|successes` saves the chosen episodes as MP4 files in `<output-dir>/videos/` and
`--max-videos N` caps how many; videos are off by default, also in a quick test, and other benchmarks refuse
`--videos`. See the
[LIBERO protocol](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#episode-videos).
For LIBERO, the experimental `--trace` and `--repeats N` flags record per-step privileged simulator state in
`<output-dir>/trace/` and rerun each episode `N` times for failure attribution; other benchmarks refuse them
before loading the Policy, and autotune probes always keep them off. See
[7.1 Failure attribution](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#71-failure-attribution).
For opt-in diagnostic replay on LIBERO from a checksum-verified initial state and/or Policy-free action tape
(with per-item `settle_steps`/`max_steps` overrides and optional `--no-render` headless execution, marked
diagnostic and excluded from official aggregation and `roboscope merge`), use
`roboscope replay libero <suite> --replay-manifest <file>`; see
[7.2 Diagnostic replay](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md#72-diagnostic-replay).
`roboscope check BENCHMARK [RUNTIME]` runs benchmark-specific runtime checks without
loading your Policy; some checks create GPU simulator environments. Results, progress, and logs are written
under `--output-dir`, by default a new `./roboscope-runs/<benchmark>-<suite>-<time>`; `./roboscope-runs` gets
a `*` `.gitignore` when it has none, so runs inside a Git checkout stay untracked. The command ends with one
summary line (successes, evaluation time, output directory), or one JSON line with `--json`; it exits
0 on success, 1 when the run fails or the runtime refuses it, 2 when the command refuses its arguments, and
128 plus the signal number after SIGTERM or SIGHUP. Use a new or empty directory for each evaluation or check.
A directory containing only `errors.jsonl` can be retried; new errors are appended to preserve earlier
failures. Pure preflight checks run before any evaluation artifacts are written. Once a run has produced
other artifacts, choose a new directory, or continue the run with [`--resume`](#resuming-an-interrupted-run).

### Suites, tasks and episodes

```bash
roboscope eval libero --policy ... --checkpoint ...                        # the four LIBERO suites
roboscope eval libero libero_goal libero_10 --policy ... --checkpoint ...  # these two
roboscope eval robotwin demo_clean --episodes 10 ...                       # 50 tasks x 10 episodes
roboscope eval robotwin demo_clean --tasks click_bell,open_laptop ...      # 2 tasks x 100 episodes
```

Suites run one after another, each as its own evaluation with its own Policy load and concurrency search.
Without a suite, every suite of the benchmark runs, except that LIBERO leaves out `libero_90`, RoboCasa365
runs `target50` (the tasks of its other three suites), and CALVIN, ManiSkill and SimplerEnv need a suite. With
several suites, each writes to `<output-dir>/<suite>`, the default `--output-dir` is
`./roboscope-runs/<benchmark>-<time>`, and it must be new or empty. Every suite, task and episode count is
checked before the first suite starts. A suite that fails does not stop the next one; the command then exits 1
and names it. A signal stops all of them. The last line, or the one JSON line, holds the totals.

`--tasks` takes task names in any order; LIBERO benchmarks take task ids, ManiSkill profile ids, and CALVIN
takes none. `--episodes N` runs the first `N` episodes of each task of the full evaluation, with the same
seeds, initial states and instructions, and refuses more than the full evaluation has:

| Benchmark | `--episodes N` |
| --- | --- |
| CALVIN | the first `N` sequences |
| SimplerEnv | at most `N` episodes of every variant |
| ManiSkill, RoboCasa365 | `N` is a multiple of 10 and of 5 |
| LIBERO-Plus | 1 only, the full evaluation |
| All others | `N` episodes of every selected task |

In LIBERO-Plus, LIBERO-Pro and RLBench an episode also depends on the episodes its simulator ran before, and
RoboCasa GR-1 Tabletop does not seed its resets, so there a reduced run may not reproduce the full
evaluation's episodes.

### Resuming an interrupted run

```bash
roboscope eval robotwin demo_clean --policy ... --checkpoint ... --output-dir runs/rt     # stopped halfway
roboscope eval robotwin demo_clean --policy ... --checkpoint ... --output-dir runs/rt --resume
```

`--resume` continues the run in `--output-dir` after a timeout, a lost SSH session, a crash or a kill: it keeps
every completed work item and evaluates the rest with the run's concurrency and replicas, unless
`--concurrency` and `--replicas` are given. Before the Policy loads it refuses, in one line, a directory without
a run, a run that is still running (its lock is held), a complete run, and a command that differs from the run's
(naming the fields: benchmark, suite, tasks, episodes, quick test, eval mode, shard, Policy command,
checkpoint, Kit version or benchmark manifest). With several suites it skips those already complete, continues
the interrupted one and starts those not reached.

Items that were running start over, except in MetaWorld and RoboCasa365, which keep an interrupted task's
finished episodes: the Worker replays their resets without the Policy and continues with the next episode,
from the same state as an uninterrupted run. Every other benchmark seeds each item, so a resumed run
evaluates the same episodes, except where noted above for reduced runs: in LIBERO-Plus, LIBERO-Pro, RLBench
and RoboCasa GR-1 Tabletop `--resume` prints the same warning, and RLBench's formal mode, which evaluates the
whole suite as one item, starts over. `resume` in `result.json` lists each resume with its time and the items
requeued and episodes kept.

`selection` in `result.json` records `partial`, `episodes` and `full_episodes`, and for a partial run its
tasks and episodes per task. It describes the requested workload, before sharding. The summary marks a run
reduced by `--tasks` or `--episodes` as partial, or, for a shard of it, names the shard and that workload. `--quick-test --tasks A,B` tests the first of them.

The CLI reserves the directory with an exclusive lock on `.run.lock` and removes the file on normal exit,
handled failure, or interruption. Ctrl-C, SIGTERM and SIGHUP (unless already ignored, as under `nohup`)
stop the Workers, Policy Servers and CUDA MPS daemon before the CLI exits; SIGTERM and SIGHUP exit with
status 128 plus the signal number. Further SIGTERM and SIGHUP are ignored while they stop, so only SIGKILL
ends a slow cleanup. A clean run does not create `errors.jsonl`. After a SIGKILL, a small watcher process
stops the run's Workers, Policy Servers and CUDA MPS daemon and holds the lock until they have exited; a lock
file left by a killed run or a crashed machine is free again and does not block `--resume`. Keep shell `tee`
output and scheduler logs outside `--output-dir`, since files created before launch also prevent reuse.

The runtime is built on three ideas:

- **Server**: a process that loads one replica of your `Policy` and answers action requests over a local
  socket. Several Workers can share one Server, which can batch their requests. Autotune calls the number of
  Servers `g`.
- **Worker**: a process that owns one simulator. It claims Work Items, runs their episodes, sends
  observations to a Server, and applies the returned actions. It never loads your model. Autotune calls the
  number of Workers `K`.
- **Work Item**: the unit of benchmark work, claimed atomically from a durable queue. Its size depends on
  the benchmark; a RoboTwin Work Item, for example, is a window of episodes from one task. If a Worker fails,
  its Work Item goes back to the queue; a finished Work Item is recorded once and can never be scored twice.

### Automatic tuning (K/g)

The runtime picks `K` and `g` for you by running real episodes with your Policy. Every candidate runs episodes
from the same representative task set. The smallest safe `K` sets a success-rate baseline; a faster
candidate is accepted only if it keeps at least 85% of that baseline and stays within resource limits.
Candidates that lose Workers or a Policy replica, run out of memory, or leave episodes unfinished are rejected.

Each candidate is limited to 15 minutes and the whole search to 30 minutes, after which the last healthy
pair is used. Progress is written to `<output-dir>/autotune/selection.json` as candidates start,
advance, and stop. Tuning episodes never count toward the score.

The default search is `diagonal`, described below, on every benchmark. `two-phase`, which ramps `K` on one
replica per GPU and then ramps replicas when GPU utilization shows inference is the bottleneck, remains
available. `--autotune-strategy <name>` selects a search for one evaluation, and `autotune_strategy: <name>`
in a benchmark manifest selects it for every evaluation; the flag wins. Passing `--autotune` explicitly
requests autotuning and clears any earlier `--concurrency` and `--replicas` flags (the last scheduling flag
wins, so wrapper scripts that default to fixed `K`/`g` can opt into autotuning via a trailing `--autotune`).

`diagonal` doubles `K` on one replica per GPU until a doubling raises throughput by less than 25% (a step
the CPU cap shortens needs the same share of linear scaling); the accepted `K` per replica is how many
Workers one replica keeps busy. It then adds one replica per GPU at a time with `K` scaled by that ratio,
keeping each step that raises throughput by at least 3% and skipping a step whose busiest GPU,
extrapolated from the measured replica footprint and the marginal memory per Worker, would not fit. It
compares steady-state throughput: each probe gives every Worker three work items, drops each Worker's first
item, and stops measuring when the first Worker runs out of work. A probe grows with `K` by adding episodes,
sequences, or tasks to a nested set, so it repeats every episode of a smaller probe. Where the catalog runs
out (RoboCasa GR-1 Tabletop's 24 tasks, MetaWorld's 50), a larger `K` has no steady-state window. That ends the doubling of
`K`, not the search: the replica steps still run, and a step without a window is compared with the previous
one on total probe steps over probe wall time, recorded as `"throughput_estimator": "elapsed"` in its
`selection.json` metrics. That rate understates a larger `K`, so a step it keeps is a real gain. Probes it
measures but does not keep are marked `rejected` in `selection.json`.

`diagonal` also watches host memory. Each probe records the peak memory of the CLI's cgroup v2 without
reclaimable page cache (tmpfs and shared memory count as used), or of the machine when there is no cgroup v2
memory controller. A probe above 85% of the host limit is rejected. The limit is the smallest `memory.max` or
`memory.high` of the CLI's cgroup and its ancestors, so a Slurm job or a systemd scope gets its own limit, and
RAM when none is set. A manifest can set `host_memory_bytes` instead. As for CPU, the marginal memory of a
Worker between two probes caps how many Workers the next step may add. The 15% left free is a heuristic margin
for memory that keeps growing after a short probe.

A manifest can set `autotune_replica_memory_backoff: true` (RoboTwin does): when a replica step's `K` would not
fit in GPU memory, the step tries the largest smaller `K` that fits, in steps of the GPU count and down to the
current `K`, instead of stopping. A probe at such a `K` that runs out of memory steps down to the next one.
Renderer memory per Worker can leave room for another replica on each GPU but not for that many more Workers.

### Reusing what an evaluation learned

After an evaluation, the runtime stores the searched `K`/`g` and the mean episode time of each task in a run
cache (`~/.roboscope/cache/run-cache/`, `$ROBOSCOPE_HOME/cache/run-cache/`, or `ROBOSCOPE_RUN_CACHE_DIR`). The entry is keyed by the
kit version and benchmark manifest, the benchmark, suite and episode count, the checkpoint files and Policy
config, the GPU models, the CPU quota, the host memory limit, CUDA MPS and the evaluation mode (`--eval-mode`). The next evaluation with the same key skips the search
and records `"autotune": {"mode": "cached", ...}`. A run reduced by `--tasks` or `--episodes` first uses the
`K`/`g` of this host's full evaluation, and records `cached-full-evaluation` and where they came from. Every
evaluation hands out work items of the longest tasks first when the cache, or this evaluation's probes, have measured them; tasks without a measurement go
first, so no long task starts last. `--run-cache refresh` searches again and replaces the entry, and
`--run-cache off` neither reads nor writes it. An evaluation that ran out of GPU memory or lost a Worker
stores nothing and drops the cached `K`/`g`, so the next evaluation searches again. `result.json` records the
entry under `run_cache`.

To compare searches without a GPU, the
[autotune testbed](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/docs/autotune-testbed.md)
replays recorded workloads through the same controller and scores any registered strategy.

To measure or reproduce one configuration, add `--concurrency K --replicas G`, for example
`--concurrency 12 --replicas 3`. The evaluation then runs at that `K` and `g` without probing, and
`result.json` records `"autotune": {"k": K, "g": G, "mode": "fixed"}`. Both flags are required together,
and neither can be combined with `--quick-test` or `--autotune-strategy`.

### Profiling

Add `--profile` to `--quick-test` or to a fixed `--concurrency K --replicas G` run to see where a Worker's
time goes. Each Worker then runs under Nsight Systems, and its first episode is written to
`<output-dir>/profile/worker-<id>-attempt-<n>.nsys-rep`. The report holds the CUDA kernels and API calls of the
Worker and its child processes, with NVTX ranges for the episode and each Policy request (`policy.act`,
`policy.observe`). Open it in Nsight Systems or summarize it with `nsys stats`.

Profiling needs Nsight Systems on the machine that runs the evaluation, which the Kit does not install.
Install its CLI from [NVIDIA](https://developer.nvidia.com/nsight-systems/get-started) so that `nsys` is on
`PATH`; it was checked with 2026.5.1. Without `nsys`, `--profile` stops before any Worker starts.

The ranges are written through Nsight Systems' own injection library, so no environment needs an extra
package, and without `--profile` nothing is loaded. Capture starts when the Worker's `PolicyClient` resets an
episode, so benchmarks with their own client, such as RoboTwin, record nothing yet. Tracing slows the run, so
`manifest.json` records `"profile": true`, and such a run is not a throughput measurement.

Native batched evaluators can wrap their ordinary `reset` and `end_episode` calls
in `with client.episode_group():` to capture the complete group as one episode.
`profiling.environment("step")` marks a simulator operation within that capture.

How to read the reports, which benchmarks are covered, and the findings so far are in the
[profiling notes](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/docs/profiling.md).

### Progress and errors

RoboTwin and RoboCasa GR-1 Tabletop report each finished episode as it completes, so progress moves while a long Work
Item is still running; the official score still uses only each item's final result. Progress is written to
`<output-dir>/progress.json` and `<output-dir>/events.jsonl`.

Output-directory rejections are printed to stderr without changing existing logs. For an available
output directory, runtime errors are appended to `<output-dir>/errors.jsonl`: recoverable Worker failures as well as
checkpoint, Policy Server, simulator, and configuration errors. The error that ends a run is recorded with
its traceback, and `roboscope eval` prints one line that names the cause. When a RoboTwin simulator crashes with a
normal error exit, the episodes it finished are kept and the rest of that window count as failures, so the
evaluation continues. Out-of-memory and signal exits restart the Worker and replay its Work Item, with one
retry per run. Each component also keeps its own detailed log.

## Writing a Policy

### Capabilities and action contracts

`load()` returns `PolicyCapabilities`, which declares the benchmarks and suites you support, the
observation features you need, the action-chunk sizes that are safe for your model, and the maximum
inference batch size. It can also choose an action representation and an observation stride per benchmark:

```python
PolicyCapabilities(
    supported_benchmarks=(BenchmarkName.ROBOTWIN,),
    required_features=("images.head", "state.joints"),
    supported_action_chunk_sizes=(37,),
    action_representations={BenchmarkName.ROBOTWIN: "robotwin.ee-compact-quat-v1"},
    observation_strides={BenchmarkName.ROBOTWIN: 1},
)
```

`max_batch_size` caps explicit `act_batch` calls. When a run opts into `--eval-mode fast`,
a Policy declaring `coalesce_action_requests=True` allows the server to group queued `act`
requests from distinct episodes up to that cap and return one action chunk per caller.
Its `act_batch` implementation must support any combination of episodes and tasks in the
session, including a batch with one observation. The default `--eval-mode strict` serves
individual `act` requests separately.

The runtime checks each declared representation against the benchmark specification and requires every
replica to agree on the same action contract before evaluation starts. If you omit
`action_representations`, the benchmark default is used. The chosen contract and where it came from are
recorded in the inference metadata.

RoboTwin accepts a positive observation stride. The default is 1, so every new action chunk gets a fresh
observation. Randomized lighting, the viewer, video logging, and point-cloud observations always render
every step, whatever stride you declare.

RoboDojo accepts a positive observation stride too. It applies to `step_observation_updates`: `observe()`
receives every Nth control-step observation, and `act()` still receives the first observation of each chunk.
In `--eval-mode strict`, RTX rendering still runs on every step (`render_for_capture()`) so temporal renderer
state matches upstream (`--eval-mode fast` renders the last `fast_render_warmup_frames` steps before each
observed step), while skipped intermediate steps omit GPU-to-CPU readbacks and RoboDojo's native video frame
writes (so native videos contain only sampled steps).

### Camera image sizes

A Policy may list the camera sizes it accepts as `(height, width)`, most preferred first. The runtime
renders the first size the benchmark can produce natively and never resamples images; `ANY_SIZE` as the
last entry accepts the benchmark's own size when none of the others can be rendered:

```python
PolicyCapabilities(..., image_sizes=[(128, 128)])            # every camera at 128 x 128
PolicyCapabilities(..., image_sizes=[(224, 224), ANY_SIZE])  # prefer 224 x 224
PolicyCapabilities(..., image_sizes={"images.wrist": [(128, 160), ANY_SIZE]})  # one camera
```

Cameras that share one size, such as RoboCasa365's three and RoboTwin's in central rendering, take the
first size all of them accept, so a mapping should name every camera of the group.

Without `image_sizes` every camera keeps the benchmark's size, as before. When no listed size can be
rendered, the run stops before any Worker starts and names what each side supports. LIBERO and LIBERO-Pro
render any size from 64 to 1024 pixels per side (up to 480 x 640 with `render_backend: osmesa`), and so
do every configured MetaWorld camera and CALVIN's static (200 x 200) and gripper (84 x 84) cameras
(other CALVIN sizes need roboscope-kit 0.8.0b83 or later in the Policy environment);
RLBench renders each camera at 32 to 768 pixels per side, with its depth and point cloud at the same
size (other RLBench sizes need roboscope-kit 0.8.0b83 or later in the Policy environment); LIBERO-Plus
renders the LIBERO wrist sizes and square agent views from 64 x 64 to 256 x 256, the sizes its image
corruptions support (square agent-view sizes need roboscope-kit 0.8.0b83 or later in the Policy
environment); the ManiSkill cameras a suite's tasks use render any size from 16 to 512 pixels per side,
while the Bridge camera keeps 480 x 640 (ManiSkill sizes need roboscope-kit 0.8.0b83 or later in the Policy
environment); RoboCasa365 renders 64 to 640 pixels per side, one size shared by its three cameras (these
sizes need roboscope-kit 0.8.0b83 or later in the Policy environment; older ones get 256 x 256 as before);
RoboDojo's head and wrist cameras render any size from 64 to 2048 pixels per side, keeping each camera's
horizontal field of view (RoboDojo keeps 480 x 640 on a runtime built before this release until it is rebuilt
with the new `build-runtime.sh`, and other RoboDojo sizes need roboscope-kit 0.8.0b83 or later in the Policy
environment); RoboTwin renders its head and wrist cameras at 64 to 1024 pixels per side with the vertical
field of view of its task config, so the horizontal view follows the aspect ratio (at 224 x 224 the
horizontal field of view narrows from about 48° to 37°). Native rendering negotiates each camera
independently; `render_mode: central` negotiates one shared size for all three. Rebuild existing runtimes
with `roboscope build robotwin <install-dir>` to enable central sizes (the manifest then declares
`negotiated_central_camera_sizes: true`); older runtimes keep 240 x 320. Central sizes also need a Policy
environment that supports shared-size negotiation; older servers keep 240 x 320. Other RoboTwin sizes
in native mode need roboscope-kit 0.8.0b83 or later in the Policy environment; the other benchmarks render
their own size only. Sizes that differ from the benchmark's own are recorded in
`policy_io.image_sizes`, and `policy_io.canonical_observations` is then `false`, so such results are not
mixed with results under the benchmark's protocol. Inside `load()`,
`context.benchmark` still carries the benchmark's own sizes.

Concurrency (`K`) and replica count (`g`) are not capabilities; the runtime chooses them, or you fix them
with `--concurrency` and `--replicas` (see [Automatic tuning](#automatic-tuning-kg)).

### Episode state

Before each episode the runtime calls `reset(EpisodeContext)`; every observation carries its `episode_id`;
when the episode ends it calls `end_episode(episode_id)`. The SDK forwards these calls but does not store
Policy state for you. If your Policy keeps state, key it by `episode_id` and release it in `end_episode()`.
The [X-VLA example](https://github.com/MINT-SJTU/RoboScope-Kit/tree/main/examples/xvla) is a stateful
Policy; the [StarVLA example](https://github.com/MINT-SJTU/RoboScope-Kit/tree/main/examples/starvla) is
stateless.

The [OpenVLA example](https://github.com/MINT-SJTU/RoboScope-Kit/tree/main/examples/openvla)
serves the four fine-tuned LIBERO suites with a separate pinned Python 3.11 Policy environment,
CPU image preprocessing, BF16/FlashAttention2 inference, and the standard LIBERO simulator Worker.
It returns one action per observation through the standard Policy lifecycle.

For RoboDojo, a Policy that needs observations between actions in a chunk can declare
`step_observation_updates=("robodojo",)` in `PolicyCapabilities` and implement `observe(Observation)`.
The observation passed to `act()` starts each chunk; `observe()` receives the intermediate steps in order.
Updates are synchronous by default. The RoboDojo manifest can opt into an experimental bounded queue;
updates are drained before the next `act()` and before ending the episode.

### Input preprocessing

Each benchmark sends its canonical observation unchanged: no model-specific resizing, normalization, or
channel/layout conversion. Your `Policy` does those transformations before calling the model, so model
input sizes are not part of the benchmark or Policy API.

## Supported benchmarks

Each benchmark has an execution chain in this package. The simulators, datasets, and assets are not
dependencies of the PyPI package; the benchmark manifest points the runtime at them.

| Benchmark | Execution chain | Environment the manifest points at |
| --- | --- | --- |
| LIBERO | SDK-native adapter and persistent LIBERO worker | Pinned LIBERO environment, simulator source, dataset, and initial states |
| LIBERO-Plus | SDK-native adapter reusing the LIBERO worker | Pinned LIBERO-Plus environment, simulator source, dataset, and initial states |
| LIBERO-Pro | SDK-native adapter reusing the LIBERO worker, with the perturbed BDDL instruction and the base suite's horizon | Pinned LIBERO-Pro environment (CPython 3.11), simulator source and assets, and the released perturbed BDDL and initial-state files |
| LIBERO-Pro2.0 | SDK-native adapter and worker that run one upstream evaluation session per episode, with the simulator's static and runtime perturbations | Pinned LIBERO-Pro2.0 simulator, perturbation assets, task manifest and held-out split (CPython 3.11) |
| LIBERO-Max | SDK-native adapter routing paired Base/Dynamic cases to source-isolated LIBERO-Plus and LIBERO-PRO substrate children with upstream intervention and pair-audit rules | Pinned LIBERO-MAX checkout (`01625e29`), LIBERO-Plus and LIBERO-PRO substrate runtimes, and the pinned LIBERO-Pro dataset files |
| VLA-Arena | SDK-native adapter and persistent VLA-Arena worker with `robosuite 1.5.1` chunk camera gating and safety-cost scoring | Pinned VLA-Arena environment (CPython 3.11.18, robosuite 1.5.1, MuJoCo 3.2.6), upstream source, BDDL files, and initial states |
| RoboTwin | SDK-native adapter and worker calling the pinned RoboTwin launcher | RoboTwin environment and source, deploy policy, checkpoint assets, and validated seed cache |
| RoboDojo | SDK-native adapter and worker calling the pinned RoboDojo simulator | Isaac Sim environment, RoboDojo source and evaluation assets |
| RoboInF | SDK-native adapter and worker running the released RoboInF case loop, with live physics scoring and a Kit-managed GR00T example | Pinned SAPIEN environment with CuRobo, the RoboInF judge and bundled RoboTwin source, the separately licensed RoboTwin assets, and the released case tables |
| RoboCasa GR-1 Tabletop | SDK-native adapter and persistent RoboCasa worker | Pinned RoboCasa GR-1 Tabletop environment, simulator and task source, and dataset assets |
| RoboCasa365 | SDK-native adapter preserving native five-slot task groups and consecutive-frame history | Pinned RoboCasa 1.0.1, robosuite, MuJoCo, all six asset archives, and a compatible 12-dimensional policy |
| CALVIN | SDK-native adapter and persistent CALVIN worker | Pinned CALVIN environment, benchmark and config source, dataset, and evaluation-sequence list |
| MetaWorld | SDK-native adapter and persistent MetaWorld MT50 worker | Pinned MetaWorld/MuJoCo environment, task assets, and the frozen MT50 (seed 42) train-goal artifact |
| RLBench | SDK-native adapter and persistent CoppeliaSim worker on a private Xvfb display, with a fixed Python hash seed for paired evaluation | CoppeliaSim 4.1, pinned PyRep and the PerAct RLBench fork, and PerAct's released test split |
| robomimic | SDK-native adapter and persistent robomimic rollout worker | Pinned robomimic/robosuite/MuJoCo environment and the frozen per-task initial-state digests |
| SimplerEnv | SDK-native adapter and persistent SAPIEN/ManiSkill2_real2sim worker, one fresh environment per episode as upstream | Pinned SimplerEnv and ManiSkill2_real2sim (with their scene and overlay assets), SAPIEN 2.2.2, and the frozen matrix of the official RT-1 scripts |

Each adapter converts the simulator's native observations to the canonical feature names and sends the
Policy's actions back to the simulator in the benchmark's native action format. The suites and runtime paths
of each benchmark are defined by its benchmark manifest.

The exact contracts are in the protocol documents:

- [LIBERO](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/LIBERO_EVALUATION_PROTOCOL.md):
  environment build, invocation, checkpoint staging, observation/action mapping, episode setup and horizons,
  success detection, output files, errors, and the validation sequence; also LIBERO-Plus, LIBERO-Pro, and
  LIBERO-Pro2.0 (supported perturbation suites, instruction source, and the correctness and performance
  baselines).
- [LIBERO-Max](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/LIBERO_MAX_EVALUATION_PROTOCOL.md):
  the frozen `max8000` (8,000 pairs) and `lite` (800 pairs) paired dynamic robustness tracks, SHA-256 drift
  gates, source-isolated `plus`/`pro` substrates, negotiated `query_interval`, and complete-denominator paired
  aggregation.
- [VLA-Arena](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/VLA_ARENA_EVALUATION_PROTOCOL.md):
  the 11 suites across L0/L1/L2 (170 tasks, 1,700 episodes), SHA-256 drift gates, `float64` action support,
  `robosuite 1.5.1` chunk camera gating, safety-cost scoring, equal-weight level aggregation, and the OpenVLA-OFT
  example.
- [CALVIN](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/CALVIN_EVALUATION_PROTOCOL.md):
  manifest, observation/action mapping, official long-horizon evaluator, aggregation, and validation.
- [MetaWorld](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/METAWORLD_EVALUATION_PROTOCOL.md):
  MT50 manifest, camera setup, official training-goal evaluation, four-difficulty macro aggregation, and
  validation.
- [RLBench](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/RLBENCH_EVALUATION_PROTOCOL.md):
  the PerAct 18-task reproduction profile `peract_18`: licence gates, pinned stack, test-episode replay,
  cameras and key-frame actions, termination, aggregation, and the native comparison.
- [RoboCasa365](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/docs/robocasa365-protocol.md):
  the official multi-task matrix uses 50 tasks in pretrain scenes and 50 rollouts per task.
  `robocasa365` is isolated from GR1 `robocasa/tabletop`; Quick Tests are smoke subsets.
- [robomimic](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/ROBOMIMIC_EVALUATION_PROTOCOL.md):
  the `ph_low_dim` suite, supported and unsupported task/dataset/observation combinations, version and
  license gates, seeded initial states, upstream rollout semantics, the native comparison, and the baseline.
  Its [throughput notes](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robomimic/THROUGHPUT.md) record the matched fixed-K/G comparison, the compiled-model cache and native throughput.
- [SimplerEnv](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/SIMPLER_ENV_EVALUATION_PROTOCOL.md):
  the Google Robot visual-matching and variant-aggregation suites and the WidowX visual-matching suite, kept
  separate; the frozen pose sweeps, episode loop, termination, aggregation, the native comparison, and the
  baseline.
- [RoboDojo](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robodojo/README.md):
  environment build, suites, observation and action layouts, step observation updates, and experimental
  runtime switches.
- [RoboInF](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/roboinf/README.md):
  all eight tasks in `test` and `test_random` with joint14 actions, live TR and JR scoring, the
  validated GR00T comparison, and the headless rendering setup.
- [RoboTwin fixed inputs](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robotwin/SEED_PROTOCOL.md):
  the manifest freezes RoboTwin's 50 × 100 inputs per suite under `robotwin2-native-step-lim-v3`.
  The `demo_clean` entries are unchanged from v2, and the `demo_randomized` pool starts from candidate seed `100000`
  (matching upstream `eval_policy.py` with `seed=0` and 0/5,000 overlap with official training seeds),
  retiring v2 `demo_randomized`. Report v3 `demo_randomized` scores separately from v2 and v1.

After upgrading to `robotwin2-native-step-lim-v3`, refresh an existing RoboTwin runtime in place with
`roboscope build robotwin <install-dir>` (verified assets, conda environment, and cuRobo are reused); build into a
new, empty directory if an older installation has a different runtime commit.

Integration, autotune, and throughput measurements are in the
[RoboScope Kit technical report](https://arxiv.org/abs/2611.03850).

## Evaluation modes (`--eval-mode`)

`--eval-mode` chooses between two consistency modes:

- `strict` (default): protocol-faithful evaluation. Optimizations that can introduce small numeric or
  per-episode differences remain off even if a Policy supports them.
- `fast` (opt-in): allows throughput optimizations declared by the Policy or benchmark (for example,
  cross-episode dynamic batching) that may introduce small numeric or per-episode differences from
  strict runs. If the Policy declares no fast-mode optimizations, the run logs a notice and executes
  with standard strict behavior.

The selected mode is passed to `Policy.load()` via `SessionContext.eval_mode`, negotiated into
`PolicyExecutionContract` so every replica agrees, recorded at the top level of `result.json`
(`eval_mode` and `active_fast_optimizations`), and isolated in both the run cache and cross-instance
shard merging.

## CUDA MPS (opt-in)

`--cuda-mps` runs the Policy replicas under NVIDIA CUDA MPS, so replicas sharing a GPU run their kernels
concurrently instead of taking turns. A benchmark whose manifest sets `simulator_cuda_mps` (RoboDojo) also runs
its simulators under it. It is off by default. With it, the runtime:

- starts a private `nvidia-cuda-mps-control` daemon for the visible GPUs with 100% active-thread access, and
  refuses to start if another MPS daemon or server is already running;
- attaches every Policy replica to the daemon and fails the run if a replica is not an MPS client;
- with `simulator_cuda_mps`, gives each Worker the daemon's client environment, which its simulators inherit,
  and stops their MPS clients through the daemon before stopping the Worker; a simulator connects only once it
  starts, so its attachment is not checked;
- runs autotune and the scored pass in the same mode, so `K`/`g` are tuned for MPS;
- stops a replica's MPS clients through the daemon before stopping or rebuilding it, and shuts the daemon
  down when the run ends;
- writes daemon logs to `<output-dir>/cuda-mps/` and records the session under `cuda_mps` in `result.json`
  (`{"enabled": false}` when off), with `simulator_workers` telling whether Workers were attached.

The GPU must be in Default or Exclusive-Process compute mode, and the host must provide
`nvidia-cuda-mps-control`. Replicas and attached simulators pick their GPU by ordinal within the daemon's
devices, so a Policy must not change `CUDA_VISIBLE_DEVICES`. Under MPS, a fatal GPU error in one client can
affect the other clients on the same GPU, simulators included.

## RoboTwin Policy transport

RoboTwin's Python 3.8 launcher loads Kit's `protocol.py` directly (via `ROBOSCOPE_PROTOCOL_MODULE`, matching
`ROBOSCOPE_PROFILING_MODULE`), offers MessagePack in an initial JSON health request, and uses it when the
Policy server advertises support and the simulator environment has `msgpack`. NumPy arrays then travel as
raw binary with their dtype and shape; older servers or environments without `msgpack` use JSON/base64.
Set `ROBOSCOPE_POLICY_ENCODING=json` to force JSON. Refresh an existing launcher with
`roboscope build robotwin <install-dir>`; the pinned runtime already includes `msgpack`.

## RoboTwin central rendering (opt-in)

With `"render_mode": "central"` in the RoboTwin manifest's `defaults`, RoboTwin evaluators simulate on the CPU
and two render services per GPU (`render_services_per_gpu`) ray-trace their observations, instead of every
evaluator holding its own renderer on the GPU. The saved GPU memory fits more Workers and replicas; on one
RTX 4090 with CUDA MPS, 500 `demo_clean` episodes ran 1.44× faster by evaluation time than native rendering
with every outcome and terminal step unchanged. It supports `demo_clean` with qpos actions and videos off. See
[RoboTwin central rendering](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/robotwin/CENTRAL_RENDER.md).

## LIBERO-Pro runtime options

The LIBERO-Pro benchmark manifest keeps Autotune as the default concurrency selector (`--concurrency K
--replicas G` overrides; `--cuda-mps` runs Policy replicas under a private CUDA MPS daemon) and enables
two lossless options in `defaults`: negotiated MessagePack framing (`policy_encoding: "msgpack"` with
automatic JSON fallback) and `chunk_camera_rendering` across unconsumed settle and intermediate
action-chunk steps (verified against `robosuite 1.4.0` without corruptors, filters, or delays, and kept
on when recording videos). Camera observations remain canonical `256 × 256`
(`canonical_observations: true`), and `result.json` records the configured options under `benchmark`.
See the [LIBERO-Pro runtime guide](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/libero_pro/README.md)
and [throughput notes](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/libero_pro/THROUGHPUT.md).

## Cross-instance sharding (Beta)

Sharding splits one evaluation across several independent GPU machines. It is in Beta; evaluations are not
sharded unless you pass `--shard-index`.

Every instance builds the same full list of Work Items and keeps the items whose position satisfies
`position % N == shard_index`. No coordination is needed, and RoboTwin seeds stay identical to a
single-instance run. Run one instance per shard:

```bash
roboscope eval robotwin demo_clean \
    --checkpoint ... \
    --runtime ... --policy ... \
    --shard-index I --shard-count N --output-dir ./runs/shard-I
```

Each shard needs its own output directory. Retrying a shard that already produced artifacts requires a
new directory; merge using the new shard path. An error-only preflight failure can be retried in place.

Without `--shard-count`, the count is derived from the workload (one shard per 500 episodes, adjustable with
`--shard-episodes`), capped at the number of Work Items; an explicit count above that cap is rejected.
Quick tests cannot be sharded. Autotune always runs the full, unsharded probe on every instance; sharding
applies only to the scored pass. Each shard records its shard details in `manifest.json` and `result.json`,
including its build: the kit version and the SHA-256 of its benchmark manifest. All shards of one run must
use the same kit version and manifest.

When all shards finish, merge them. The merge checks that items are disjoint and fully covered, that terminal
record IDs are unique, and that each item has the right number of records:

```bash
roboscope merge robotwin demo_clean \
    --shard-dir ./runs/shard-0 ... --shard-dir ./runs/shard-N-1 \
    --output-dir ./runs/merged
```

The runtime is found as for `roboscope eval`, and `--output-dir` defaults to a new
`./roboscope-runs/<benchmark>-<suite>-merged-<time>`. The merge also reserves its output directory and refuses existing artifacts, including `result.json`.
Use a new directory for each completed merge. Give the merge the `--tasks` and `--episodes` the shards had.

This merge rebuilds the workload from the benchmark manifest, so it needs the same manifest and benchmark
runtime assets (including RoboTwin's seed cache). For MetaWorld, the merge reads the camera configuration
each shard recorded in its `evaluation-config.json` and requires every shard to match.

The merged `result.json` contains only counts (successes, episodes, steps) plus each shard's provenance and
`result.json` SHA-256, and the shards' `excluded` episodes, which a benchmark's own evaluator did not count
(RoboDojo). Rates such as `steps_per_s` or `elapsed_s` are never combined across instances; report
cross-instance speedup against the whole job's wall-clock time.

Where neither the benchmark runtime nor the record trees are available, merge from the shard `result.json`
files alone:

```python
from roboscope_kit.runtime.benchmark.shard_reduce import merge_shard_results

merged = merge_shard_results([json.loads(text) for text in shard_result_texts])
```

It requires shard indexes exactly `0..N-1`, identical benchmark metadata (seeds, goals, evaluation
configuration) and package build across shards, and record counts that add up to the workload size, and it
raises `ValueError` otherwise. CALVIN and MetaWorld shards report raw partial counts, because their official
metrics are undefined on a subset; the merge derives the metrics only after confirming full coverage. This
reduction trusts the reported counts and cannot prove that each record is unique; use the record-tree merge
when you need that guarantee.

ManiSkill keeps return-scored profiles outside the success-rate denominator and merges each
profile's return sum and sample count into a weighted mean. Its shards also bind checkpoint
and Policy content identities; see the [ManiSkill scoring and shard protocol](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/MANISKILL_EVALUATION_PROTOCOL.md#scoring-and-coverage).

### Running the shards on SSH hosts

`roboscope eval ... --hosts a,b,c` runs shard *i* on host *i* over SSH and merges the shards once all have
succeeded. The machine running it needs only the kit and SSH access to the hosts. Register each host once:

```bash
roboscope hosts add gpu1 ssh://root@gpu1.example.com:2222
roboscope hosts add gpu2 gpu2 --roboscope /opt/kit/bin/roboscope --dir /data/roboscope-runs
roboscope hosts
```

`hosts add` installs this machine's SSH key on the host if it still asks for a password, so you type the
password once. Unless the host's `PATH` already has `roboscope` in this machine's version, it installs that
version there in `~/.local/share/roboscope-kit/<version>`, with the first of a Python 3.11+, uv, and conda or
micromamba it finds; the host's other Pythons stay as they are. `--index-url` sets the package index,
`--wheel` copies a wheel from this machine instead, and `--env NAME=VALUE` sets an environment variable for
the installation (for example `--env https_proxy=` to disable a host proxy). After upgrading the kit here, run
`hosts add` again.
`--roboscope` names the host's `roboscope` command yourself and `--no-install` skips the installation. It then
runs `roboscope hosts probe` there and records the host in `~/.roboscope/hosts.json` (or
`$ROBOSCOPE_HOME/hosts.json`). `--dir` is the host's directory for shard runs (default: `roboscope-runs` under its
home). `roboscope hosts` lists each host with its kit version, GPUs, CPU quota, built runtimes and free space,
and `roboscope hosts remove NAME` forgets one. `--hosts` also takes SSH destinations that are not registered.

Build the benchmark runtime on all of them with one command:

```bash
roboscope build robotwin /data/robotwin --hosts gpu1,gpu2
```

Each host runs its own `roboscope build robotwin /data/robotwin`, detached from the SSH session, so it checks its
disk, host OS (such as glibc >= 2.35 for `robodojo`), self-test and registers its runtime as a local build does.
For benchmarks with license terms (`rlbench`, `robodojo`), confirm the terms once when prompted or pass
`--accept-licenses` (or `--env OMNI_KIT_ACCEPT_EULA=YES` for `robodojo`). A host that is unreachable, runs
another kit version, lacks required OS support or has too little disk is skipped, and the others build. The
command follows the builds and prints each host's last output line every minute. Running it again follows the
builds still running, leaves the hosts that are built alone, and builds again where it failed. Ctrl-C stops
every build; closing the terminal leaves them running. `--env NAME=VALUE` sets a proxy or mirror variable for the
builds (`--env HOST:NAME=VALUE` scopes it to one host in `--hosts` and overrides global variables regardless of
argument order), `--dry-run` only checks the hosts, and
`--detach` starts the builds and returns. Each host keeps the
output in `<dir>/builds/<benchmark>-<kit version>-<digest>`.

```bash
roboscope eval robotwin demo_clean --policy /opt/policy/serve.py --checkpoint /models/ckpt \
    --hosts gpu1,gpu2
```

Every host needs the same kit version, the benchmark runtime and (except built-in `toy`) the checkpoint, and
paths in the command name files on the hosts. Before starting, the command runs `roboscope eval --dry-run`
for each suite and shard on its host in the host login directory. It starts nothing when a host is
unreachable, runs another kit version, has a different benchmark manifest, has checkpoint files of other
names or sizes, or lacks an NVIDIA GPU for a GPU benchmark. Each shard runs detached from the SSH session in
`<dir>/<run name>/shard-<i>` (or `<dir>/<run name>/<suite>/shard-<i>` for multi-suite runs), so a dropped
connection does not stop it, and the command prints each shard's progress every 300 s (and on changes).
If a host stays unreachable beyond `UNREACHABLE_GRACE_SECONDS` (600 s), that shard stops blocking as
`unreachable` while healthy shards finish; rerunning the same command checks whether the remote attempt
finished or is still alive before starting a retry attempt for any incomplete shard and merging.

When all shards of a suite have succeeded, it copies the records the merge reads (`manifest.json`,
`result.json`, `evaluation-config.json`, `queue/completed`) from the other hosts to the first through this
machine, runs `roboscope merge` there, and writes the merged `result.json` to the local `--output-dir`.
With `--output-dir` omitted, results go under `./roboscope-runs/<benchmark>-...` (and `./roboscope-runs`
gets a `*` `.gitignore` if none exists). Ctrl-C stops every running shard; closing the terminal leaves them
running. `--detach` starts the shards and returns.

See the [multi-host evaluation guide](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/docs/multi-host.md)
for the end-to-end workflow, exact test commands, and 2-host LIBERO-Long and RoboTwin results.

## Python support

Supported versions follow the [CPython release lifecycle](https://devguide.python.org/versions/): every
released version in its bugfix or security phase. Today that is Python 3.11–3.15. Python 3.8–3.10 are not
supported, and loading the package source through `PYTHONPATH` does not make them supported.

Install `roboscope-kit` and run the benchmark CLI and your Policy in a supported Python. Simulators keep
their own pinned interpreters and dependencies, which `benchmarks/<benchmark>/build-runtime.sh` builds;
installing `roboscope-kit` does not install or upgrade them. Benchmarks with a pinned simulator interpreter
older than Python 3.11—RoboTwin (Python 3.8) and LIBERO, LIBERO-Plus and RoboCasa GR-1 Tabletop
(Python 3.10)—are evaluated the same way: the runtime starts their simulator workers in that interpreter and
loads the Kit's worker modules from its own source tree.

The supported list is declared in `pyproject.toml` under `tool.roboscope.python-support`. On every change,
CI builds one wheel and sdist, installs both on each listed version, imports every module without loading
simulators or models, and runs the regression tests. It also checks the Python 3.11 standard-library
baseline and fails when the list drifts from the official lifecycle.

## Versioning and releases

The names in `roboscope_kit.__all__` are the public API, and so are the command-line arguments this
document describes. Everything else under `roboscope_kit.runtime` is internal; do not depend on its classes.
Installing from PyPI gives you the public `Policy` API, the protocol client, and the benchmark runtime, not
the simulators, datasets, or assets the benchmarks need.

The package follows Semantic Versioning. During the `0.x` Beta series, a minor release may change
`__all__`, the `Policy` lifecycle, or the wire protocol incompatibly; patch releases only fix bugs. Pin
the exact version you validated, and read the
[changelog](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/CHANGELOG.md)
before moving to a new minor version. `1.0.0` will freeze the `Policy` lifecycle and the compatibility
policy.

Read the installed version with `importlib.metadata.version("roboscope-kit")`; `roboscope_kit.__version__`
is not public API.

Releases are published from version tags (`v<version>`) by GitHub Actions. To cut a release, merge a
`chore(release): release <version>` pull request that sets the version in `pyproject.toml` and `uv.lock` and
adds a dated `## <version> - <YYYY-MM-DD>` section to `CHANGELOG.md` listing every user-visible API,
`Policy`-lifecycle, and wire-protocol change, then push the matching `v<version>` tag. GitHub Actions
validates the tag and metadata, builds the wheel and sdist, tests them on every supported Python version,
uploads them with the `PYPI_API_TOKEN` repository secret, verifies the published hashes and a clean install,
and creates the GitHub Release. A version already on PyPI is skipped on upload. To retry a failed release,
run the `SDK compatibility` workflow manually on the `v<version>` tag.

`CHANGELOG.md` ships in the sdist but not in the wheel.

Earlier source releases had a `libero` extra that only installed `imageio[ffmpeg]` and never a runnable
LIBERO simulator, so it was removed. If you use `imageio` directly, declare `imageio[ffmpeg]>=2.34,<3.0` in
your own dependencies.

## ManiSkill (preview)

The `maniskill` adapter runs ManiSkill task, robot, observation, and controller profiles in GPU-vectorized
Workers through the standard `Policy` lifecycle. Each profile reports its native metric, success or episode
return, and merged shard results keep that distinction.
CLI summaries exclude return-only episodes from the success-rate denominator. When a run includes those
episodes, `--json` reports `success_evaluated_episodes` and `return_evaluated_episodes` alongside the total
`episodes`.

The pinned inventory declares 55 tasks. ManiSkill is not yet listed under supported benchmarks because some
tasks still need a task-trained model and a comparison with upstream evaluation; the
[validation status](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/maniskill/VALIDATION.md)
shows which tasks are validated. The ready-made checkpoint catalog covers eleven tasks with official PPO
checkpoints, two G1 tasks with the task authors' PPO checkpoints, and eight tasks with NEWT (the actor prior,
without the original MPC planner). A visual Octo example covers the Bridge digital-twin tasks.

Build with `roboscope build maniskill` (optional asset suites can be pre-downloaded with
`MANISKILL_ASSET_SUITES`; missing assets for selected tasks are downloaded and verified automatically
before evaluation). See the
[build guide](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/maniskill/README.md),
[protocol](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/MANISKILL_EVALUATION_PROTOCOL.md),
[task inventory](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/benchmarks/maniskill/TASK_INVENTORY.md),
[PPO example](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/examples/maniskill/README.md), and
[Octo example](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/examples/maniskill/OCTO.md).

## License

Copyright 2026 RoboScope Team. Licensed under the Apache License, Version 2.0. See `LICENSE`.
