# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Run persistent LIBERO episodes against an SDK-native user policy."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roboscope_kit import ActionChunk, EpisodeContext, EpisodeControl, Observation, PolicyClient
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.video import VIDEO_MODES, AsyncVideoWriter, FrameRecorder

from ..mujoco_egl import select_mujoco_egl_device
from .camera import ChunkCameraGate
from .replay import (
    capture_final_state,
    diagnostic_reasons_for_payload,
    load_action_tape,
    load_init_state,
    parse_action_tape_payload,
    parse_init_state_payload,
)
from .reset_history import ResetHistory, property_samplers, reset_outcome, set_reset_count
from .trace import LiberoEpisodeTracer

LIBERO_DUMMY_ACTION = np.asarray([0.0] * 6 + [-1.0], dtype=np.float32)
LIBERO_DELTA_ACTION = "libero.delta-eef-v1"
LIBERO_ABSOLUTE_ACTION = "libero.absolute-eef-v1"
LIBERO_ENV_RESOLUTION = 256
# Observation feature -> robosuite camera; the order is the order robosuite renders them.
LIBERO_CAMERAS = (("images.primary", "agentview"), ("images.wrist", "robot0_eye_in_hand"))
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclass
class TaskRuntime:
    task_id: int
    task_description: str
    initial_states: np.ndarray
    env: object
    # Creates and seeds a fresh task environment, as create_task_runtime does.
    make_env: Callable[[], object] | None = None
    # The reset count of a seeded environment the next reset continues; native order runs episode e
    # after e resets.
    resets: int = 0
    # RNG states after each reset count of this task, shared by the run's Workers (None: replay only).
    history: ResetHistory | None = None
    # Open/close and on/off samplers the task appends to its environment on every model load.
    samplers_per_load: int = 0
    # Whether restoring a recorded state was checked to reproduce a reset on this environment.
    restore_checked: bool = False
    # What the next reset must produce while a restore is being checked.
    expected_outcome: str | None = None


INTERACTIVE_RPC_TIMEOUT_S = 900.0


class PolicyActionQueue:
    def __init__(self, socket_path: Path, *, interactive: bool = False) -> None:
        self.socket_path = socket_path
        self.interactive = bool(interactive)
        self.encoding: str | None = None
        self.episode_id = ""
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.inference_wait_s = 0.0
        self.last_inferred = False

    def _client(self, *, interactive_rpc: bool = False) -> PolicyClient:
        if self.interactive or interactive_rpc:
            return PolicyClient(self.socket_path, timeout_s=INTERACTIVE_RPC_TIMEOUT_S)
        return PolicyClient(self.socket_path)

    def reset(self, context: EpisodeContext) -> None:
        self.episode_id = context.episode_id
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.last_inferred = False
        with self._client() as client:
            client.reset(context)
            self.encoding = getattr(client, "encoding", None)

    def step(self, observation: dict, task_description: str, step: int) -> np.ndarray:
        self.last_inferred = not self.actions.size
        if not self.actions.size:
            request = build_observation(self.episode_id, step, observation, task_description)
            started = time.perf_counter()
            with self._client() as client:
                result = client.act(request)
                self.encoding = getattr(client, "encoding", None)
            self.inference_wait_s += time.perf_counter() - started
            if isinstance(result, EpisodeControl):
                raise RuntimeError(f"unexpected interactive policy response: {result!r}")
            chunk = result.actions
            self.actions = chunk.reshape(1, -1) if chunk.ndim == 1 else chunk
        action = self.actions[0].copy()
        self.actions = self.actions[1:]
        return action

    def act_interactive(
        self,
        observation: dict,
        task_description: str,
        step: int,
        *,
        images_omitted: bool,
        kinematics: dict[str, Any] | None = None,
    ) -> ActionChunk | EpisodeControl:
        self.last_inferred = True
        request = build_observation(
            self.episode_id,
            step,
            observation,
            task_description,
            images_omitted=images_omitted,
            kinematics=kinematics,
        )
        started = time.perf_counter()
        with self._client(interactive_rpc=True) as client:
            answer = client.act(request)
            self.encoding = getattr(client, "encoding", None)
            while isinstance(answer, EpisodeControl) and answer.kind == "wait":
                poll_started = time.monotonic()
                answer = client.poll(self.episode_id)
                self.encoding = getattr(client, "encoding", None)
                if (
                    isinstance(answer, EpisodeControl)
                    and answer.kind == "wait"
                    and time.monotonic() - poll_started < 0.02
                ):
                    time.sleep(0.05)
        self.inference_wait_s += time.perf_counter() - started
        return answer

    def episode_outcome(self, outcome: dict[str, Any]) -> None:
        if not self.episode_id:
            return
        with self._client(interactive_rpc=True) as client:
            client.episode_outcome(self.episode_id, outcome)
            self.encoding = getattr(client, "encoding", None)

    def end_episode(self) -> None:
        if not self.episode_id:
            return
        episode_id = self.episode_id
        self.episode_id = ""
        self.actions = np.empty((0, 7), dtype=np.float32)
        self.last_inferred = False
        with self._client() as client:
            client.end_episode(episode_id)
            self.encoding = getattr(client, "encoding", None)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument(
        "--policy-socket",
        type=Path,
        default=None,
        help="Unix socket of the Policy Server; omit for Policy-free action-tape replay",
    )
    parser.add_argument("--suite", required=True)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="policy action steps per episode; required for suites outside MAX_STEPS",
    )
    parser.add_argument(
        "--instruction-source",
        choices=("task", "bddl"),
        default="task",
        help="task: the benchmark's Task.language; bddl: the (:language ...) of the task's BDDL file",
    )
    parser.add_argument(
        "--action-representation",
        choices=(LIBERO_DELTA_ACTION, LIBERO_ABSOLUTE_ACTION),
        default=LIBERO_DELTA_ACTION,
        help="negotiated action representation; absolute targets switch the OSC controller after settling",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--settle-steps", type=int, default=10)
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--worker-state-dir", type=Path, required=True)
    parser.add_argument(
        "--video-mode",
        choices=VIDEO_MODES,
        help="episodes that keep a video in --video-dir (default: all with --video-dir, else none)",
    )
    parser.add_argument("--video-dir", type=Path, help="flat directory the episode videos go to")
    parser.add_argument("--max-videos", type=int, help="most videos the run keeps across its Workers")
    parser.add_argument(
        "--trace-dir",
        type=Path,
        help="write one privileged-state trace per episode attempt for failure attribution",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="run every episode this many times in a row; attempts after the first measure outcome stability",
    )
    parser.add_argument("--poll-interval", type=float, default=0.05)
    parser.add_argument(
        "--chunk-camera-rendering",
        action="store_true",
        help="skip unconsumed RGB renders inside settle and action chunks",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="run headless ControlEnv without offscreen camera rendering (diagnostic tape replay only)",
    )
    parser.add_argument(
        "--interactive-policy",
        action="store_true",
        help="enable interactive EpisodeControl (wait/observe/finish) and state-only steps",
    )
    parser.add_argument(
        "--primary-size",
        type=_image_size,
        default=(LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION),
        help="agent-view render size as HEIGHTxWIDTH",
    )
    parser.add_argument(
        "--wrist-size",
        type=_image_size,
        default=(LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION),
        help="wrist render size as HEIGHTxWIDTH",
    )
    args = parser.parse_args(argv)
    if args.max_steps is None:
        if args.suite not in MAX_STEPS:
            parser.error(f"--max-steps is required for suite {args.suite!r}")
        args.max_steps = MAX_STEPS[args.suite]
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.settle_steps < 0:
        parser.error("--settle-steps cannot be negative")
    if args.video_mode is None:
        args.video_mode = "all" if args.video_dir is not None else "none"
    if args.video_mode != "none" and args.video_dir is None:
        parser.error("--video-mode needs --video-dir")
    if args.max_videos is not None and args.max_videos < 1:
        parser.error("--max-videos must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.no_render:
        if args.video_mode != "none":
            parser.error("--no-render cannot be combined with episode video recording")
        if args.chunk_camera_rendering:
            parser.error("--no-render cannot be combined with --chunk-camera-rendering")
        if args.interactive_policy:
            parser.error("--no-render cannot be combined with --interactive-policy")
        if args.policy_socket is not None:
            parser.error("--no-render cannot be combined with --policy-socket")
    return args


def upright(frame: np.ndarray) -> np.ndarray:
    """robosuite renders the image upside down and mirrored; the policy and videos see it upright."""

    return frame[::-1, ::-1]


def create_video_writer(args: argparse.Namespace) -> AsyncVideoWriter | None:
    if args.video_mode == "none":
        return None
    return AsyncVideoWriter(
        args.video_dir,
        mode=args.video_mode,
        worker_id=args.worker_id,
        max_videos=args.max_videos,
        transform=upright,
    )


def _image_size(value: str) -> tuple[int, int]:
    try:
        height, width = (int(part) for part in value.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected HEIGHTxWIDTH, got {value!r}") from exc
    if height < 1 or width < 1:
        raise argparse.ArgumentTypeError(f"image size must be positive, got {value!r}")
    return height, width


def build_observation(
    episode_id: str,
    step: int,
    observation: dict,
    task_description: str,
    *,
    images_omitted: bool = False,
    kinematics: dict[str, Any] | None = None,
) -> Observation:
    state = np.concatenate(
        (
            _state_vector(observation, "robot0_eef_pos", 3),
            _state_vector(observation, "robot0_eef_quat", 4),
            _state_vector(observation, "robot0_gripper_qpos", 2),
            _state_vector(observation, "robot0_joint_pos", 7),
        )
    ).astype(np.float32, copy=False)
    features: dict[str, Any] = {
        "state.proprioception": state,
        "language.instruction": task_description,
    }
    metadata: dict[str, Any] = {}
    if images_omitted:
        metadata["images_omitted"] = True
    else:
        features["images.primary"] = np.ascontiguousarray(
            observation["agentview_image"][::-1, ::-1], dtype=np.uint8
        )
        features["images.wrist"] = np.ascontiguousarray(
            observation["robot0_eye_in_hand_image"][::-1, ::-1],
            dtype=np.uint8,
        )
    if kinematics is not None:
        metadata["libero_kinematics"] = kinematics
    return Observation(
        episode_id=episode_id,
        step=step,
        timestamp_s=time.time(),
        features=features,
        metadata=metadata,
    )


def _extract_libero_kinematics(env: object, step: int, max_steps: int) -> dict[str, Any]:
    """Read non-privileged robot kinematics/controller state for interactive LIBERO policies."""
    info: dict[str, Any] = {"step": step, "max_steps": max_steps}
    rs_env = getattr(env, "env", None)
    sim = getattr(rs_env, "sim", None)
    robots = getattr(rs_env, "robots", None)
    if sim is None or not robots:
        return info
    robot = robots[0]
    try:
        base_id = sim.model.body_name2id("robot0_base")
        info["base_pos"] = np.asarray(sim.data.body_xpos[base_id], dtype=np.float64).tolist()
        info["base_rot"] = np.asarray(sim.data.body_xmat[base_id], dtype=np.float64).reshape(3, 3).tolist()
    except Exception:  # noqa: BLE001
        pass
    ctrl = getattr(robot, "controller", None)
    eef_name = getattr(ctrl, "eef_name", None)
    if eef_name is not None:
        try:
            info["eef_vel"] = np.asarray(sim.data.get_site_xvelp(eef_name), dtype=np.float64).tolist()
            info["eef_ang_vel"] = np.asarray(sim.data.get_site_xvelr(eef_name), dtype=np.float64).tolist()
        except Exception:  # noqa: BLE001
            pass
    gripper = getattr(robot, "gripper", None)
    current_action = getattr(gripper, "current_action", None)
    if current_action is not None:
        with contextlib.suppress(Exception):
            info["gripper_opening"] = float(current_action[0])
    try:
        joint_positions = sim.data.qpos[robot._ref_joint_pos_indexes]
        lower_limits, upper_limits = sim.model.jnt_range[robot._ref_joint_indexes].T
        info["joint_margin"] = float(
            np.min(np.minimum(joint_positions - lower_limits, upper_limits - joint_positions))
        )
    except Exception:  # noqa: BLE001
        pass
    if ctrl is not None and getattr(ctrl, "uncoupling", False) and getattr(ctrl, "use_delta", True):
        try:
            from robosuite.utils.control_utils import opspace_matrices

            lambda_full, lambda_pos, lambda_ori, _ = opspace_matrices(
                ctrl.mass_matrix, ctrl.J_full, ctrl.J_pos, ctrl.J_ori
            )
            block_inertia = np.zeros((6, 6), dtype=np.float64)
            block_inertia[:3, :3] = lambda_pos
            block_inertia[3:, 3:] = lambda_ori
            raw_scale = getattr(ctrl, "output_max", None)
            scale = np.asarray(raw_scale, dtype=np.float64).reshape(-1) if raw_scale is not None else None
            if scale is None or scale.size != 6 or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
                scale = np.array([0.05] * 3 + [0.5] * 3, dtype=np.float64)
            coupling = np.linalg.solve(lambda_full, block_inertia) * (scale[None, :] / scale[:, None])
            if np.all(np.isfinite(coupling)):
                info["osc_coupling"] = coupling.tolist()
            kd_over_kp = float(ctrl.kd[0] / ctrl.kp[0])
            if np.isfinite(kd_over_kp):
                info["osc_kd_over_kp"] = kd_over_kp
        except Exception:  # noqa: BLE001
            pass
    return info


def _state_vector(observation: dict, name: str, expected: int) -> np.ndarray:
    if name not in observation:
        raise KeyError(f"LIBERO observation is missing {name!r}")
    value = np.asarray(observation[name], dtype=np.float32).reshape(-1)
    if value.size != expected:
        raise ValueError(f"LIBERO observation {name!r} has {value.size} values; expected {expected}")
    return value


def _disable_robosuite_gl() -> None:
    """Disable MuJoCo/robosuite OpenGL initialization before importing LIBERO in --no-render mode."""

    os.environ["MUJOCO_GL"] = "disabled"
    if "robosuite.macros" in sys.modules:
        sys.modules["robosuite.macros"].MUJOCO_GPU_RENDERING = False
        return
    if "robosuite" in sys.modules:
        return
    spec = importlib.util.find_spec("robosuite")
    if spec is None or not spec.submodule_search_locations:
        return
    macros_path = Path(spec.submodule_search_locations[0]) / "macros.py"
    if not macros_path.is_file():
        return
    macros_spec = importlib.util.spec_from_file_location("robosuite.macros", str(macros_path))
    if macros_spec is None or macros_spec.loader is None:
        return
    macros_module = importlib.util.module_from_spec(macros_spec)
    macros_spec.loader.exec_module(macros_module)
    macros_module.MUJOCO_GPU_RENDERING = False
    sys.modules["robosuite.macros"] = macros_module


def create_task_runtime(
    task_suite: object,
    task_id: int,
    seed: int,
    instruction_source: str = "task",
    image_sizes: tuple[tuple[int, int], tuple[int, int]] = (
        (LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION),
        (LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION),
    ),
    history_dir: Path | None = None,
    *,
    no_render: bool = False,
) -> TaskRuntime:
    from libero.libero import get_libero_path

    task = task_suite.get_task(task_id)
    task_bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    canonical = (LIBERO_ENV_RESOLUTION, LIBERO_ENV_RESOLUTION)

    if no_render:
        from libero.libero.envs.env_wrapper import ControlEnv

        def make_env() -> object:
            env = ControlEnv(
                bddl_file_name=str(task_bddl_file),
                use_camera_obs=False,
                has_renderer=False,
                has_offscreen_renderer=False,
            )
            env.seed(seed)
            return env
    else:
        from libero.libero.envs import OffScreenRenderEnv

        def make_env() -> object:
            if all(size == canonical for size in image_sizes):
                env = OffScreenRenderEnv(
                    bddl_file_name=str(task_bddl_file),
                    camera_heights=LIBERO_ENV_RESOLUTION,
                    camera_widths=LIBERO_ENV_RESOLUTION,
                )
            else:
                env = OffScreenRenderEnv(
                    bddl_file_name=str(task_bddl_file),
                    camera_names=[camera for _feature, camera in LIBERO_CAMERAS],
                    camera_heights=[height for height, _width in image_sizes],
                    camera_widths=[width for _height, width in image_sizes],
                )
            env.seed(seed)
            return env

    env = make_env()
    # LIBERO-Pro keeps the original BDDL file names while its perturbed (:language ...) differs, so
    # its instruction is the one the environment parsed from the BDDL file, not Task.language.
    instruction = env.language_instruction if instruction_source == "bddl" else task.language
    runtime = TaskRuntime(
        task_id=task_id,
        task_description=instruction,
        initial_states=task_suite.get_task_init_states(task_id),
        env=env,
        make_env=make_env,
        history=None if history_dir is None else ResetHistory(history_dir / f"seed-{seed}-task-{task_id}"),
        # A new environment has loaded its model once.
        samplers_per_load=len(property_samplers(env)),
    )
    _record_reset_count(runtime)
    return runtime


def _record_reset_count(runtime: TaskRuntime) -> None:
    if runtime.history is not None:
        runtime.history.record(runtime.resets, np.random.get_state())


# Seconds a Worker waits for another Worker's reset to record the state it needs before replaying it.
HISTORY_WAIT_S = 10.0
_process_checked_restore = False


def _reset(runtime: TaskRuntime) -> None:
    runtime.env.reset()
    if runtime.expected_outcome is not None:
        if reset_outcome(runtime.env) != runtime.expected_outcome:
            raise RuntimeError(
                f"restoring LIBERO's RNG state and reset count does not reproduce task {runtime.task_id}'s "
                "reset; this LIBERO version keeps other reset state"
            )
        runtime.expected_outcome = None
    runtime.resets += 1
    _record_reset_count(runtime)


def _restore(runtime: TaskRuntime, resets: int, state: tuple) -> None:
    set_reset_count(runtime.env, resets, runtime.samplers_per_load)
    np.random.set_state(state)
    runtime.resets = resets


def _restore_and_check(runtime: TaskRuntime, resets: int, state: tuple) -> None:
    """Restore a recorded state; the first time in a Worker, and for every task with property samplers,
    also check that it reproduces a reset: reset once, restore again, and let the next reset compare."""

    global _process_checked_restore
    _restore(runtime, resets, state)
    if runtime.restore_checked or (_process_checked_restore and not runtime.samplers_per_load):
        return
    runtime.env.reset()
    runtime.expected_outcome = reset_outcome(runtime.env)
    _restore(runtime, resets, state)
    runtime.restore_checked = True
    _process_checked_restore = True


def _recorded_state(runtime: TaskRuntime, episode_index: int) -> tuple[int, tuple] | None:
    """The recorded state closest to ``episode_index``; one reset short, wait for the Worker making it."""

    recorded = runtime.history.latest(episode_index)
    deadline = time.monotonic() + HISTORY_WAIT_S
    # Items of a task are claimed in episode order, so the state one reset short means another Worker
    # has claimed the previous episode and is resetting for it.
    while (
        recorded is not None
        and recorded[0] == episode_index - 1
        and runtime.resets < episode_index - 1
        and time.monotonic() < deadline
    ):
        time.sleep(0.05)
        recorded = runtime.history.latest(episode_index)
    return recorded


def align_reset_history(runtime: TaskRuntime, episode_index: int) -> tuple[int, float, bool]:
    """Give the task environment the reset history native order has before episode ``episode_index``.

    Native evaluation runs episode ``e`` after ``e`` resets of a seeded environment (see
    ``reset_history``). A Worker restores the state any Worker of the run recorded closest to that
    point, then replays the resets still missing, recording each state it reaches. Without recorded
    states, a Worker that has gone past the episode starts over from a new, seeded environment. Returns
    the replayed resets, the seconds spent, and whether a recorded state was restored.
    """

    if runtime.resets == episode_index:
        return 0, 0.0, False
    started = time.perf_counter()
    restored = False
    recorded = None if runtime.history is None else _recorded_state(runtime, episode_index)
    if recorded is not None and (runtime.resets > episode_index or recorded[0] > runtime.resets):
        _restore_and_check(runtime, *recorded)
        restored = True
    if runtime.resets > episode_index:
        if runtime.make_env is None:
            raise RuntimeError("LIBERO task runtime cannot rebuild its environment")
        runtime.env.close()
        runtime.env = runtime.make_env()
        runtime.resets = 0
        runtime.restore_checked = False
    replayed = episode_index - runtime.resets
    for _ in range(replayed):
        _reset(runtime)
    return replayed, time.perf_counter() - started, restored


def set_delta_control(env: object, use_delta: bool) -> None:
    """Make every robot's OSC controller read actions as deltas (LIBERO's default) or absolute targets."""
    for robot in env.env.robots:
        robot.controller.use_delta = use_delta


def run_episode(
    runtime: TaskRuntime,
    policy: PolicyActionQueue | None,
    episode_index: int,
    *,
    max_steps: int,
    settle_steps: int,
    save_frames: bool,
    absolute_actions: bool = False,
    chunk_camera_rendering: bool = False,
    interactive: bool = False,
    camera_counters: dict[str, int] | None = None,
    tracer: LiberoEpisodeTracer | None = None,
    replay_counters: dict[str, float] | None = None,
    init_state: np.ndarray | None = None,
    action_tape: np.ndarray | None = None,
    no_render: bool = False,
    final_state_out: dict[str, Any] | None = None,
) -> tuple[bool, int, float, list[np.ndarray]]:
    if action_tape is None and policy is None:
        raise ValueError("LIBERO worker requires a Policy or an action_tape")
    episode_id = f"task-{runtime.task_id:04d}-episode-{episode_index:04d}"
    if init_state is None:
        replayed_resets, reset_replay_s, restored = align_reset_history(runtime, episode_index)
        if replay_counters is not None:
            replay_counters["replayed_resets"] += replayed_resets
            replay_counters["reset_replay_s"] += reset_replay_s
            replay_counters["restored_reset_histories"] += int(restored)
    elif runtime.resets != 0 and (runtime.history is not None or runtime.make_env is not None):
        # Align custom-state replays to reset 0 so fixture placement matches a freshly seeded env.
        replayed_resets, reset_replay_s, restored = align_reset_history(runtime, 0)
        if replay_counters is not None:
            replay_counters["replayed_resets"] += replayed_resets
            replay_counters["reset_replay_s"] += reset_replay_s
            replay_counters["restored_reset_histories"] += int(restored)

    uses_policy = action_tape is None
    if uses_policy:
        assert policy is not None
        policy.reset(
            EpisodeContext(
                episode_id=episode_id,
                task_id=str(runtime.task_id),
                metadata={"episode_index": episode_index, "instruction": runtime.task_description},
            )
        )
    final_success = False
    final_steps = 0

    def _record_final_state(obs: dict) -> None:
        if final_state_out is not None:
            final_state_out.clear()
            final_state_out.update(capture_final_state(runtime.env, obs))

    def _close_episode() -> None:
        assert policy is not None
        try:
            if interactive:
                policy.episode_outcome(
                    {"success": bool(final_success), "steps": int(final_steps), "max_steps": int(max_steps)}
                )
        finally:
            policy.end_episode()

    primary: BaseException | None = None
    try:
        _reset(runtime)
        state_to_load = runtime.initial_states[episode_index] if init_state is None else init_state
        observation = runtime.env.set_init_state(state_to_load)
        if tracer is not None:
            tracer.start(observation)
        # Frames are kept by reference, as rendered; only a video that is kept is flipped and encoded.
        recorder = FrameRecorder()
        frames = recorder.frames
        started = time.perf_counter()

        # The settle steps are zero deltas. robosuite rebuilds the controller on every reset, so delta
        # control is already on here and setting it is a guard. Absolute-target policies then get absolute
        # control, as the X-VLA recipe does.
        if absolute_actions:
            set_delta_control(runtime.env, True)

        # Videos keep the camera gate: with it, a video holds the frames rendered for policy requests.
        # LIBERO-Plus sensor-noise tasks apply corruptions inside env.step() after _sensor() runs, so
        # interactive mode skips camera gating whenever env.noise is non-zero to preserve noise frames.
        interactive_gate = interactive and uses_policy and not bool(getattr(runtime.env, "noise", 0))
        gate_enabled = (not no_render) and (chunk_camera_rendering or interactive_gate) and tracer is None
        cameras = ChunkCameraGate()
        recorded_renders = -1
        try:
            with cameras.install(runtime.env, observation, enabled=gate_enabled):
                for settle_idx in range(settle_steps):
                    if gate_enabled:
                        cameras.required = settle_idx == settle_steps - 1
                    observation, _reward, task_done, _info = runtime.env.step(LIBERO_DUMMY_ACTION)
                    if task_done or runtime.env.env.done:
                        if tracer is not None:
                            tracer.start(observation)
                        _record_final_state(observation)
                        final_success = bool(task_done)
                        final_steps = 0
                        return final_success, 0, time.perf_counter() - started, frames
                if absolute_actions:
                    set_delta_control(runtime.env, False)

                if tracer is not None:
                    tracer.start(observation)

                if action_tape is not None:
                    tape_steps = min(max_steps, int(action_tape.shape[0]))
                    for action_step in range(tape_steps):
                        if (
                            save_frames
                            and not no_render
                            and (not gate_enabled or cameras.renders != recorded_renders)
                        ):
                            recorder.append(observation["agentview_image"])
                            recorded_renders = cameras.renders
                        action = action_tape[action_step].copy()
                        observation, _reward, task_done, _info = runtime.env.step(action)
                        if tracer is not None:
                            tracer.record(action_step, action, observation, False)
                        if task_done or runtime.env.env.done:
                            _record_final_state(observation)
                            final_success = bool(task_done)
                            final_steps = action_step + 1
                            return final_success, final_steps, time.perf_counter() - started, frames
                    _record_final_state(observation)
                    final_success = False
                    final_steps = tape_steps
                    return False, tape_steps, time.perf_counter() - started, frames

                assert policy is not None
                if interactive:
                    action_step = 0
                    need_images = True
                    rendered_step: int | None = 0
                    while action_step < max_steps:
                        if (
                            save_frames
                            and need_images
                            and (not gate_enabled or cameras.renders != recorded_renders)
                        ):
                            recorder.append(observation["agentview_image"])
                            recorded_renders = cameras.renders
                        kinematics = _extract_libero_kinematics(runtime.env, action_step, max_steps)
                        answer = policy.act_interactive(
                            observation,
                            runtime.task_description,
                            action_step,
                            images_omitted=not need_images,
                            kinematics=kinematics,
                        )
                        if isinstance(answer, EpisodeControl):
                            if answer.kind == "finish":
                                break
                            if answer.kind == "observe":
                                if rendered_step != action_step and gate_enabled:
                                    observation = cameras.render_current(runtime.env, observation)
                                    rendered_step = action_step
                                need_images = True
                                continue
                            raise RuntimeError(f"unexpected interactive policy response: {answer.kind!r}")
                        raw_actions = np.asarray(answer.actions)
                        chunk = raw_actions.reshape(1, -1) if raw_actions.ndim == 1 else raw_actions
                        chunk_len = int(chunk.shape[0])
                        observe_after = bool(answer.observe_images)
                        done = False
                        for idx in range(chunk_len):
                            if action_step >= max_steps:
                                break
                            is_last = idx + 1 == chunk_len or action_step + 1 >= max_steps
                            if gate_enabled:
                                cameras.required = observe_after if is_last else False
                            action = chunk[idx].copy()
                            observation, _reward, task_done, _info = runtime.env.step(action)
                            rendered_step = action_step + 1 if (gate_enabled and cameras.required) else None
                            if tracer is not None:
                                tracer.record(action_step, action, observation, idx == 0)
                            action_step += 1
                            final_steps = action_step
                            if task_done or runtime.env.env.done:
                                final_success = bool(task_done)
                                done = True
                                break
                        if done:
                            _record_final_state(observation)
                            return final_success, final_steps, time.perf_counter() - started, frames
                        need_images = observe_after
                    _record_final_state(observation)
                    final_success = False
                    final_steps = action_step
                    return final_success, final_steps, time.perf_counter() - started, frames

                for action_step in range(max_steps):
                    if save_frames and (not gate_enabled or cameras.renders != recorded_renders):
                        recorder.append(observation["agentview_image"])
                        recorded_renders = cameras.renders
                    action = policy.step(observation, runtime.task_description, action_step)
                    # step() popped one action. When that exhausts the returned chunk, the next
                    # policy request needs this step's native camera samples.
                    if gate_enabled:
                        cameras.required = policy.actions.size == 0
                    observation, _reward, task_done, _info = runtime.env.step(action)
                    if tracer is not None:
                        tracer.record(
                            action_step,
                            action,
                            observation,
                            getattr(policy, "last_inferred", False),
                        )
                    if task_done or runtime.env.env.done:
                        _record_final_state(observation)
                        final_success = bool(task_done)
                        final_steps = action_step + 1
                        return final_success, final_steps, time.perf_counter() - started, frames
        finally:
            if camera_counters is not None:
                camera_counters["camera_renders"] += cameras.renders
                camera_counters["camera_renders_skipped"] += cameras.skipped

        _record_final_state(observation)
        final_success = False
        final_steps = max_steps
        return False, max_steps, time.perf_counter() - started, frames
    except BaseException as exc:
        primary = exc
        raise
    finally:
        if uses_policy and policy is not None:
            if interactive:
                if primary is not None:
                    try:
                        _close_episode()
                    except BaseException as cleanup:
                        raise primary from cleanup
                else:
                    _close_episode()
            else:
                policy.end_episode()


def run_chunk(
    args: argparse.Namespace,
    item: WorkItem,
    runtime: TaskRuntime,
    policy: PolicyActionQueue | None,
    videos: AsyncVideoWriter | None = None,
) -> WorkResult:
    records: list[EvaluationRecord] = []
    started = time.perf_counter()
    inference_wait_before = policy.inference_wait_s if policy is not None else 0.0
    camera_counters = {"camera_renders": 0, "camera_renders_skipped": 0}
    replay_totals = {"replayed_resets": 0, "reset_replay_s": 0.0, "restored_reset_histories": 0}
    no_render = bool(getattr(args, "no_render", False))
    diagnostic_reasons = diagnostic_reasons_for_payload(item.payload, no_render=no_render)
    is_diagnostic = bool(diagnostic_reasons)

    init_state_spec = (
        parse_init_state_payload(item.payload["init_state"])
        if item.payload.get("init_state") is not None
        else None
    )
    init_state_array = load_init_state(init_state_spec) if init_state_spec is not None else None
    action_tape_spec = (
        parse_action_tape_payload(item.payload["action_tape"])
        if item.payload.get("action_tape") is not None
        else None
    )
    action_tape_array = load_action_tape(action_tape_spec) if action_tape_spec is not None else None

    if action_tape_array is None and policy is None:
        raise ValueError(
            f"work item {item.item_id} has no action_tape and worker has no --policy-socket"
        )
    if no_render and action_tape_array is None:
        raise ValueError(
            f"work item {item.item_id} has no action_tape; --no-render requires an action_tape"
        )

    custom_record_id = item.payload.get("record_id")
    if custom_record_id is not None and (
        not isinstance(custom_record_id, str) or not custom_record_id.strip()
    ):
        raise ValueError("work item record_id must be a non-empty string")

    if init_state_array is not None or action_tape_array is not None or custom_record_id is not None:
        start_episode = int(item.payload.get("start_episode", 0))
        num_trials = int(item.payload.get("num_trials", 1))
        if num_trials != 1:
            raise ValueError(
                "diagnostic replay items with init_state, action_tape, or record_id must have num_trials == 1"
            )
    else:
        start_episode = int(item.payload["start_episode"])
        num_trials = int(item.payload["num_trials"])

    if "settle_steps" in item.payload and item.payload["settle_steps"] is not None:
        raw_settle = item.payload["settle_steps"]
        if type(raw_settle) is not int or raw_settle < 0:
            raise ValueError(f"work item settle_steps must be a non-negative integer; got {raw_settle!r}")
        effective_settle_steps = raw_settle
    else:
        effective_settle_steps = args.settle_steps

    if "max_steps" in item.payload and item.payload["max_steps"] is not None:
        raw_max_steps = item.payload["max_steps"]
        if type(raw_max_steps) is not int or raw_max_steps < 1:
            raise ValueError(f"work item max_steps must be a positive integer; got {raw_max_steps!r}")
        effective_max_steps = raw_max_steps
    else:
        effective_max_steps = args.max_steps

    trace_dir = getattr(args, "trace_dir", None)
    repeats = int(getattr(args, "repeats", 1))
    tracer = LiberoEpisodeTracer(runtime.env) if trace_dir is not None else None
    for episode_index in range(start_episode, start_episode + num_trials):
        for attempt in range(repeats):
            replay = {"replayed_resets": 0, "reset_replay_s": 0.0, "restored_reset_histories": 0}
            final_state: dict[str, Any] | None = {} if is_diagnostic else None
            if tracer is not None and tracer.control_env is not runtime.env:
                tracer = LiberoEpisodeTracer(runtime.env)  # The environment was rebuilt.
            success, steps, elapsed_s, frames = run_episode(
                runtime,
                policy,
                episode_index,
                max_steps=effective_max_steps,
                settle_steps=effective_settle_steps,
                save_frames=videos is not None and videos.records and not no_render,
                absolute_actions=args.action_representation == LIBERO_ABSOLUTE_ACTION,
                chunk_camera_rendering=args.chunk_camera_rendering,
                interactive=bool(getattr(args, "interactive_policy", False)),
                camera_counters=camera_counters,
                tracer=tracer,
                replay_counters=replay,
                init_state=init_state_array,
                action_tape=action_tape_array,
                no_render=no_render,
                final_state_out=final_state,
            )
            for name, value in replay.items():
                replay_totals[name] += value
            record_id = (
                custom_record_id
                if custom_record_id is not None
                else f"task-{runtime.task_id:04d}-episode-{episode_index:04d}"
            )
            if repeats > 1:
                record_id += f"-attempt-{attempt:02d}"
            if tracer is not None:
                assert trace_dir is not None
                tracer.write(
                    trace_dir / f"{record_id}.json.gz",
                    {
                        "suite": args.suite,
                        "task_id": runtime.task_id,
                        "task_description": runtime.task_description,
                        "episode_index": episode_index,
                        "attempt": attempt,
                        "worker_id": args.worker_id,
                        "success": success,
                        "steps_taken": steps,
                        "max_steps": effective_max_steps,
                        **({"diagnostic": True} if is_diagnostic else {}),
                    },
                )
            record_metadata: dict[str, object] = {
                "task_id": runtime.task_id,
                "episode_index": episode_index,
            }
            if repeats > 1:
                record_metadata["attempt"] = attempt
            if replay["reset_replay_s"]:
                record_metadata["replayed_resets"] = replay["replayed_resets"]
                record_metadata["reset_replay_s"] = replay["reset_replay_s"]
                record_metadata["reset_history_restored"] = bool(replay["restored_reset_histories"])
            if is_diagnostic:
                record_metadata["diagnostic"] = True
                record_metadata["diagnostic_reasons"] = list(diagnostic_reasons)
                record_metadata["settle_steps"] = effective_settle_steps
                record_metadata["max_steps"] = effective_max_steps
                record_metadata["no_render"] = no_render
                if init_state_spec is not None:
                    record_metadata["init_state_sha256"] = init_state_spec.sha256
                    record_metadata["init_state_index"] = init_state_spec.index
                if action_tape_spec is not None and action_tape_array is not None:
                    record_metadata["action_tape_sha256"] = action_tape_spec.sha256
                    record_metadata["action_tape_steps"] = int(action_tape_array.shape[0])
                    record_metadata["action_tape_dtype"] = action_tape_array.dtype.name
                if final_state:
                    record_metadata["final_state"] = final_state
            if videos is not None:
                video = videos.submit(record_id, runtime.task_description, success, frames)
                if video is not None:
                    record_metadata["video"] = video
            del frames  # An episode whose video is not kept drops its frames here, unencoded.
            records.append(
                EvaluationRecord(
                    record_id=record_id,
                    success=success,
                    steps=steps,
                    elapsed_s=elapsed_s,
                    metadata=record_metadata,
                )
            )
    result_metadata: dict[str, Any] = {
        "suite": args.suite,
        "task_id": runtime.task_id,
        "task_description": runtime.task_description,
        "elapsed_s": time.perf_counter() - started,
        "inference_wait_s": (
            policy.inference_wait_s - inference_wait_before if policy is not None else 0.0
        ),
        "policy_encoding": policy.encoding if policy is not None else None,
        "chunk_camera_rendering": bool(
            (not no_render)
            and (
                args.chunk_camera_rendering
                or (
                    getattr(args, "interactive_policy", False)
                    and not getattr(runtime.env, "noise", 0)
                )
            )
            and trace_dir is None
        ),
        **camera_counters,
        **replay_totals,
    }
    if is_diagnostic:
        result_metadata["diagnostic"] = True
        result_metadata["diagnostic_reasons"] = list(diagnostic_reasons)
        result_metadata["no_render"] = no_render
    return WorkResult(
        item_id=item.item_id,
        group_id=item.group_id,
        worker_id=args.worker_id,
        records=tuple(records),
        metadata=result_metadata,
    )


def main() -> None:
    args = parse_args()
    if args.poll_interval <= 0:
        raise ValueError("poll-interval must be positive")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.no_render:
        _disable_robosuite_gl()
    else:
        select_mujoco_egl_device()
    from libero.libero import benchmark

    task_suite = benchmark.get_benchmark_dict()[args.suite]()
    policy = (
        PolicyActionQueue(args.policy_socket, interactive=args.interactive_policy)
        if args.policy_socket is not None
        else None
    )
    videos = create_video_writer(args)
    runtime: TaskRuntime | None = None

    def evaluate(item: WorkItem) -> WorkResult:
        nonlocal runtime
        task_id = int(item.payload["task_id"])
        if runtime is None or runtime.task_id != task_id:
            if runtime is not None:
                runtime.env.close()
            runtime = create_task_runtime(
                task_suite,
                task_id,
                args.seed,
                args.instruction_source,
                image_sizes=(args.primary_size, args.wrist_size),
                history_dir=args.worker_state_dir / "libero-reset-history",
                no_render=args.no_render,
            )
        return run_chunk(args, item, runtime, policy, videos)

    try:
        WorkerLoop(
            worker_id=args.worker_id,
            queue_dir=args.queue_dir,
            state_dir=args.worker_state_dir,
            poll_interval_s=args.poll_interval,
        ).run(evaluate)
    finally:
        try:
            if videos is not None:
                videos.close()  # Waits for queued videos and raises an encoding error.
        finally:
            if runtime is not None:
                runtime.env.close()


if __name__ == "__main__":
    main()
