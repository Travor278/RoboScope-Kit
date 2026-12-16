# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for opt-in LIBERO diagnostic replay and official-aggregation exclusion."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboscope_kit import cli
from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkItem, WorkResult
from roboscope_kit.runtime.benchmark.orchestrator import aggregate_standard_results
from roboscope_kit.runtime.benchmark.shard_merge import merge_shards
from roboscope_kit.runtime.benchmark.shard_reduce import merge_shard_results
from roboscope_kit.runtime.benchmarks.libero.adapter import (
    LiberoBenchmarkAdapter,
    LiberoRuntimeConfig,
)
from roboscope_kit.runtime.benchmarks.libero.replay import (
    REASON_ACTION_TAPE,
    REASON_CUSTOM_INIT_STATE,
    REASON_CUSTOM_RECORD_ID,
    REASON_MAX_STEPS_OVERRIDE,
    REASON_NO_RENDER,
    REASON_SETTLE_STEPS_OVERRIDE,
    ActionTapeSpec,
    InitStateSpec,
    LiberoReplayAdapter,
    LiberoReplayConfig,
    ReplayItemSpec,
    file_sha256,
    load_action_tape,
    load_init_state,
    load_replay_manifest,
    parse_action_tape_payload,
    parse_init_state_payload,
)
from roboscope_kit.runtime.benchmarks.libero_plus.adapter import (
    LiberoPlusBenchmarkAdapter,
    LiberoPlusRuntimeConfig,
)
from roboscope_kit.runtime.benchmarks.libero_pro.adapter import (
    LiberoProBenchmarkAdapter,
    LiberoProRuntimeConfig,
)


def _worker(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    if importlib.util.find_spec("imageio") is None:
        monkeypatch.setitem(sys.modules, "imageio", types.ModuleType("imageio"))
    return importlib.import_module("roboscope_kit.runtime.benchmarks.libero.worker")


def _write_npy(path: Path, array: np.ndarray) -> str:
    np.save(path, array)
    return file_sha256(path)


def _write_npz(path: Path, **arrays: np.ndarray) -> str:
    np.savez(path, **arrays)
    return file_sha256(path)


class _FakeReplayEnv:
    """Deterministic fake LIBERO env recording init states, actions, and final MuJoCo-like state."""

    def __init__(self, *, succeed_on_step: int | None = None, include_images: bool = True) -> None:
        self.controller = SimpleNamespace(use_delta=True)
        self.succeed_on_step = succeed_on_step
        self.include_images = include_images
        self.resets = 0
        self.loaded_states: list[np.ndarray] = []
        self.steps: list[tuple[np.ndarray, bool]] = []
        self.env = SimpleNamespace(
            robots=[SimpleNamespace(controller=self.controller)],
            done=False,
            object_property_initializers=[],
        )
        self._qpos = np.zeros(4, dtype=np.float64)
        self._qvel = np.zeros(4, dtype=np.float64)
        self.sim = SimpleNamespace(
            model=SimpleNamespace(body_pos=np.zeros(3), body_quat=np.zeros(4)),
            data=SimpleNamespace(qpos=self._qpos, qvel=self._qvel),
        )

    def _obs(self) -> dict[str, np.ndarray]:
        obs: dict[str, np.ndarray] = {
            "robot0_eef_pos": self._qpos[:3].copy(),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            "robot0_gripper_qpos": np.array([0.04, -0.04], dtype=np.float64),
            "robot0_joint_pos": np.zeros(7, dtype=np.float64),
        }
        if self.include_images:
            obs["agentview_image"] = np.zeros((4, 4, 3), dtype=np.uint8)
            obs["robot0_eye_in_hand_image"] = np.zeros((4, 4, 3), dtype=np.uint8)
        return obs

    def reset(self) -> None:
        self.resets += 1
        self.env.done = False
        self.controller.use_delta = True

    def set_init_state(self, state: np.ndarray) -> dict[str, np.ndarray]:
        arr = np.asarray(state, dtype=np.float64).copy()
        self.loaded_states.append(arr)
        self._qpos[:] = arr[:4] if arr.size >= 4 else np.pad(arr, (0, 4 - arr.size))
        self._qvel[:] = 0.0
        return self._obs()

    def get_sim_state(self) -> np.ndarray:
        return np.concatenate(([0.0], self._qpos, self._qvel))

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        self.steps.append((action.copy(), self.controller.use_delta))
        self._qpos[:3] += np.asarray(action[:3], dtype=np.float64)
        self._qvel[:3] = np.asarray(action[:3], dtype=np.float64)
        step_num = len(self.steps)
        done = self.succeed_on_step is not None and step_num >= self.succeed_on_step
        return self._obs(), float(done), done, {}

    def close(self) -> None:
        pass


class _StubPolicy:
    def __init__(self) -> None:
        self.inference_wait_s = 0.0
        self.encoding = "json"
        self.reset_calls = 0
        self.step_calls = 0
        self.end_calls = 0
        self.actions = np.empty((0, 7), dtype=np.float32)

    def reset(self, _context: object) -> None:
        self.reset_calls += 1

    def step(self, _obs: dict, _desc: str, _step: int) -> np.ndarray:
        self.step_calls += 1
        return np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

    def end_episode(self) -> None:
        self.end_calls += 1


def _worker_args(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "worker_id": 0,
        "suite": "libero_spatial",
        "max_steps": 10,
        "settle_steps": 10,
        "action_representation": "libero.delta-eef-v1",
        "chunk_camera_rendering": False,
        "repeats": 1,
        "no_render": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


# ---------------------------------------------------------------------------------------------------------
# 1. Default eval path preservation


def test_default_eval_work_items_and_records_stay_free_of_diagnostic_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    config = LiberoRuntimeConfig(
        python=tmp_path / "python",
        libero_home=tmp_path / "libero",
        libero_config_path=tmp_path / "config.yaml",
        suite="libero_spatial",
        num_tasks=2,
        num_trials=2,
    )
    adapter = LiberoBenchmarkAdapter(config)
    items = adapter.work_items()
    assert [item.payload for item in items] == [
        {"task_id": 0, "start_episode": 0, "num_trials": 1},
        {"task_id": 1, "start_episode": 0, "num_trials": 1},
        {"task_id": 0, "start_episode": 1, "num_trials": 1},
        {"task_id": 1, "start_episode": 1, "num_trials": 1},
    ]

    env = _FakeReplayEnv()
    suite_states = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], dtype=np.float64)
    runtime = worker.TaskRuntime(task_id=0, task_description="task 0", initial_states=suite_states, env=env)
    policy = _StubPolicy()
    result = worker.run_chunk(_worker_args(settle_steps=2, max_steps=3), items[0], runtime, policy)

    assert "diagnostic" not in result.metadata
    assert "diagnostic_reasons" not in result.metadata
    assert "no_render" not in result.metadata
    assert result.records[0].metadata == {"task_id": 0, "episode_index": 0}
    assert np.array_equal(env.loaded_states[0], suite_states[0])
    # Official aggregation accepts untouched default results.
    official = adapter.aggregate([result])
    assert official["tasks"][0]["episodes"] == 1
    assert aggregate_standard_results([result], 1)["episodes"] == 1


# ---------------------------------------------------------------------------------------------------------
# 2. SHA-256 verification and loud rejection


def test_sha256_verification_rejects_missing_malformed_and_mismatched_digests(tmp_path: Path) -> None:
    states_path = tmp_path / "states.npy"
    actions_path = tmp_path / "actions.npy"
    good_state_sha = _write_npy(states_path, np.zeros((3, 8), dtype=np.float64))
    good_action_sha = _write_npy(actions_path, np.zeros((5, 7), dtype=np.float64))

    # Missing sha256
    with pytest.raises(ValueError, match="missing required field 'sha256'"):
        parse_init_state_payload({"path": str(states_path), "index": 0})
    with pytest.raises(ValueError, match="missing required field 'sha256'"):
        parse_action_tape_payload({"path": str(actions_path)})

    # Malformed sha256
    with pytest.raises(ValueError, match="64-character hexadecimal"):
        parse_init_state_payload({"path": str(states_path), "index": 0, "sha256": "deadbeef"})
    with pytest.raises(ValueError, match="64-character hexadecimal"):
        parse_action_tape_payload({"path": str(actions_path), "sha256": "z" * 64})

    # Mismatched sha256 (wrong digest or tampered file)
    bad_sha = ("0" if good_state_sha[0] != "0" else "1") + good_state_sha[1:]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_init_state(InitStateSpec(path=states_path, index=0, sha256=bad_sha))
    bad_act_sha = ("0" if good_action_sha[0] != "0" else "1") + good_action_sha[1:]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_action_tape(ActionTapeSpec(path=actions_path, sha256=bad_act_sha))

    # Tampering a single byte after computing hash must fail loudly.
    np.save(states_path, np.ones((3, 8), dtype=np.float64))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_init_state(InitStateSpec(path=states_path, index=0, sha256=good_state_sha))

    # Missing file fails loudly.
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_action_tape(ActionTapeSpec(path=tmp_path / "missing.npy", sha256="a" * 64))


def test_state_and_action_loaders_validate_formats_indices_dtypes_and_finiteness(tmp_path: Path) -> None:
    npz_path = tmp_path / "bundle.npz"
    states = np.arange(16, dtype=np.float64).reshape(2, 8)
    actions = np.linspace(-0.5, 0.5, 21, dtype=np.float32).reshape(3, 7)
    npz_sha = _write_npz(npz_path, states=states, actions=actions)

    loaded_state = load_init_state(InitStateSpec(path=npz_path, index=1, sha256=npz_sha))
    assert np.array_equal(loaded_state, states[1])
    loaded_tape = load_action_tape(ActionTapeSpec(path=npz_path, sha256=npz_sha))
    assert loaded_tape.dtype == np.float32
    assert np.array_equal(loaded_tape, actions)

    # Out-of-bounds index
    with pytest.raises(ValueError, match="out of range"):
        load_init_state(InitStateSpec(path=npz_path, index=2, sha256=npz_sha))

    # Unsupported action dtype (int64)
    int_path = tmp_path / "bad_dtype.npy"
    int_sha = _write_npy(int_path, np.zeros((2, 7), dtype=np.int64))
    with pytest.raises(ValueError, match="unsupported"):
        load_action_tape(ActionTapeSpec(path=int_path, sha256=int_sha))

    # Wrong action dim
    dim_path = tmp_path / "bad_dim.npy"
    dim_sha = _write_npy(dim_path, np.zeros((2, 6), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        load_action_tape(ActionTapeSpec(path=dim_path, sha256=dim_sha))

    # Non-finite values rejected
    nan_path = tmp_path / "nan_tape.npy"
    arr = np.zeros((2, 7), dtype=np.float64)
    arr[1, 0] = np.nan
    nan_sha = _write_npy(nan_path, arr)
    with pytest.raises(ValueError, match="non-finite"):
        load_action_tape(ActionTapeSpec(path=nan_path, sha256=nan_sha))


# ---------------------------------------------------------------------------------------------------------
# 3. Worker custom init_state, settle_steps=0, max_steps, Policy-free tape replay, and no-render


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_worker_replays_custom_state_and_action_tape_without_policy_preserving_dtype(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dtype: type[np.floating],
) -> None:
    worker = _worker(monkeypatch)
    states = np.array([[9.5, 8.5, 7.5, 6.5], [1.5, 2.5, 3.5, 4.5]], dtype=np.float64)
    tape = np.array(
        [
            [0.1234567890123456, -0.25, 0.5, 0.0, 0.0, 0.0, -1.0],
            [0.25, 0.125, -0.5, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=dtype,
    )
    states_path = tmp_path / "states.npy"
    tape_path = tmp_path / "tape.npy"
    states_sha = _write_npy(states_path, states)
    tape_sha = _write_npy(tape_path, tape)

    env = _FakeReplayEnv(succeed_on_step=2, include_images=False)
    suite_states = np.zeros((50, 4), dtype=np.float64)
    runtime = worker.TaskRuntime(task_id=3, task_description="task 3", initial_states=suite_states, env=env)
    item = WorkItem(
        ordinal=0,
        item_id="demo-0001",
        group_id="task-0003",
        payload={
            "task_id": 3,
            "start_episode": 0,
            "num_trials": 1,
            "record_id": "demo-0001",
            "init_state": {"path": str(states_path), "index": 1, "sha256": states_sha},
            "action_tape": {"path": str(tape_path), "sha256": tape_sha},
            "settle_steps": 0,
            "max_steps": 5,
        },
        expected_results=1,
    )

    result = worker.run_chunk(_worker_args(no_render=True), item, runtime, policy=None)
    assert len(result.records) == 1
    record = result.records[0]
    assert record.record_id == "demo-0001"
    assert (record.success, record.steps) == (True, 2)
    # Exact custom state loaded (index 1), not suite's zero states.
    assert np.array_equal(env.loaded_states[0], states[1])
    # settle_steps=0 skipped the 10 dummy settle actions; exact tape dtype & bytes preserved.
    assert len(env.steps) == 2
    for idx, (actual_action, use_delta) in enumerate(env.steps):
        assert use_delta is True
        assert actual_action.dtype == dtype
        assert actual_action.tobytes() == tape[idx].tobytes()

    assert result.metadata["diagnostic"] is True
    assert result.metadata["no_render"] is True
    assert result.metadata["inference_wait_s"] == 0.0
    assert result.metadata["policy_encoding"] is None
    assert record.metadata["diagnostic"] is True
    assert set(record.metadata["diagnostic_reasons"]) == {
        REASON_ACTION_TAPE,
        REASON_CUSTOM_INIT_STATE,
        REASON_CUSTOM_RECORD_ID,
        REASON_MAX_STEPS_OVERRIDE,
        REASON_NO_RENDER,
        REASON_SETTLE_STEPS_OVERRIDE,
    }
    assert record.metadata["settle_steps"] == 0
    assert record.metadata["max_steps"] == 5
    assert record.metadata["init_state_sha256"] == states_sha
    assert record.metadata["init_state_index"] == 1
    assert record.metadata["action_tape_sha256"] == tape_sha
    assert record.metadata["action_tape_steps"] == 3
    assert record.metadata["action_tape_dtype"] == np.dtype(dtype).name
    final_state = record.metadata["final_state"]
    assert final_state["qpos"] == env.sim.data.qpos.tolist()
    assert final_state["qvel"] == env.sim.data.qvel.tolist()
    assert final_state["qpos_sha256"] == hashlib.sha256(env.sim.data.qpos.tobytes()).hexdigest()
    assert final_state["sim_state_sha256"] == hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()


def test_worker_respects_per_item_max_steps_and_absolute_actions_on_tape(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    tape = np.ones((6, 7), dtype=np.float64) * 0.25
    tape_path = tmp_path / "tape.npy"
    tape_sha = _write_npy(tape_path, tape)

    env = _FakeReplayEnv(succeed_on_step=None, include_images=False)
    runtime = worker.TaskRuntime(
        task_id=0, task_description="task", initial_states=np.zeros((2, 4)), env=env
    )
    item = WorkItem(
        ordinal=0,
        item_id="cap-item",
        group_id="task-0000",
        payload={
            "task_id": 0,
            "start_episode": 0,
            "num_trials": 1,
            "action_tape": {"path": str(tape_path), "sha256": tape_sha},
            "settle_steps": 1,
            "max_steps": 3,
        },
        expected_results=1,
    )
    result = worker.run_chunk(
        _worker_args(action_representation="libero.absolute-eef-v1", no_render=True),
        item,
        runtime,
        policy=None,
    )
    assert (result.records[0].success, result.records[0].steps) == (False, 3)
    # 1 settle step under delta control + 3 capped tape steps under absolute control.
    assert [use_delta for _, use_delta in env.steps] == [True, False, False, False]


def test_worker_custom_init_state_with_policy_and_reset_zero_alignment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    states = np.array([[2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0]], dtype=np.float64)
    states_path = tmp_path / "states.npy"
    states_sha = _write_npy(states_path, states)

    created: list[_FakeReplayEnv] = []

    def make_env() -> _FakeReplayEnv:
        env = _FakeReplayEnv()
        created.append(env)
        return env

    runtime = worker.TaskRuntime(
        task_id=0,
        task_description="task",
        initial_states=np.zeros((50, 4)),
        env=make_env(),
        make_env=make_env,
    )
    policy = _StubPolicy()
    for idx in range(2):
        item = WorkItem(
            ordinal=idx,
            item_id=f"custom-{idx}",
            group_id="task-0000",
            payload={
                "task_id": 0,
                "start_episode": 0,
                "num_trials": 1,
                "record_id": f"custom-{idx}",
                "init_state": {"path": str(states_path), "index": idx, "sha256": states_sha},
                "settle_steps": 0,
                "max_steps": 2,
            },
            expected_results=1,
        )
        res = worker.run_chunk(_worker_args(), item, runtime, policy)
        assert res.records[0].metadata["diagnostic"] is True
        assert res.records[0].steps == 2

    # Second custom-state item aligned reset history back to 0 (rebuilding env since history=None).
    assert len(created) == 2
    assert policy.reset_calls == 2
    assert policy.step_calls == 4
    assert policy.end_calls == 2


def test_worker_parse_args_and_no_render_guards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    base = [
        "--worker-id", "0",
        "--suite", "libero_spatial",
        "--queue-dir", str(tmp_path / "q"),
        "--worker-state-dir", str(tmp_path / "s"),
    ]
    parsed = worker.parse_args([*base, "--no-render", "--settle-steps", "0"])
    assert parsed.no_render is True
    assert parsed.policy_socket is None
    assert parsed.settle_steps == 0

    for bad_extra in (
        ["--no-render", "--policy-socket", str(tmp_path / "p.sock")],
        ["--no-render", "--video-mode", "all", "--video-dir", str(tmp_path / "v")],
        ["--no-render", "--chunk-camera-rendering"],
        ["--no-render", "--interactive-policy"],
    ):
        with pytest.raises(SystemExit):
            worker.parse_args([*base, *bad_extra])


def test_create_task_runtime_uses_headless_control_env_when_no_render(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    worker = _worker(monkeypatch)
    calls: list[dict[str, object]] = []

    class _FakeControlEnv:
        def __init__(self, **kwargs: object) -> None:
            calls.append(kwargs)
            self.language_instruction = "pick up the bowl"
            self.env = SimpleNamespace(object_property_initializers=[])

        def seed(self, _seed: int) -> None:
            pass

    fake_libero = types.ModuleType("libero")
    fake_libero_pkg = types.ModuleType("libero.libero")
    fake_libero_pkg.get_libero_path = lambda _name: str(tmp_path)  # type: ignore[attr-defined]
    fake_envs = types.ModuleType("libero.libero.envs")
    fake_wrapper = types.ModuleType("libero.libero.envs.env_wrapper")
    fake_wrapper.ControlEnv = _FakeControlEnv  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "libero", fake_libero)
    monkeypatch.setitem(sys.modules, "libero.libero", fake_libero_pkg)
    monkeypatch.setitem(sys.modules, "libero.libero.envs", fake_envs)
    monkeypatch.setitem(sys.modules, "libero.libero.envs.env_wrapper", fake_wrapper)

    suite = SimpleNamespace(
        get_task=lambda _tid: SimpleNamespace(
            problem_folder="spatial", bddl_file="task0.bddl", language="pick up the bowl"
        ),
        get_task_init_states=lambda _tid: np.zeros((1, 4)),
    )
    runtime = worker.create_task_runtime(suite, 0, seed=7, no_render=True)
    assert runtime.task_description == "pick up the bowl"
    assert calls == [
        {
            "bddl_file_name": str(tmp_path / "spatial" / "task0.bddl"),
            "use_camera_obs": False,
            "has_renderer": False,
            "has_offscreen_renderer": False,
        }
    ]


# ---------------------------------------------------------------------------------------------------------
# 4. Diagnostic exclusion from official aggregation and shard merging


def test_official_aggregation_and_shard_merges_reject_diagnostic_results(tmp_path: Path) -> None:
    diag_record = EvaluationRecord(
        record_id="demo-0000",
        success=True,
        steps=12,
        elapsed_s=0.1,
        metadata={"task_id": 0, "episode_index": 0, "diagnostic": True},
    )
    diag_result = WorkResult(
        item_id="demo-0000",
        group_id="task-0000",
        worker_id=0,
        records=(diag_record,),
        metadata={"task_id": 0, "task_description": "task 0", "diagnostic": True},
    )
    # Even if WorkResult.metadata omits diagnostic, a diagnostic record still fails loudly.
    sneaky_result = WorkResult(
        item_id="task-0000-episodes-0000-0001",
        group_id="task-0000",
        worker_id=0,
        records=(diag_record,),
        metadata={"task_id": 0, "task_description": "task 0"},
    )

    libero_adapter = LiberoBenchmarkAdapter(
        LiberoRuntimeConfig(
            python=tmp_path / "python",
            libero_home=tmp_path / "libero",
            libero_config_path=tmp_path / "config.yaml",
            suite="libero_spatial",
            num_tasks=1,
            num_trials=1,
        )
    )
    plus_adapter = LiberoPlusBenchmarkAdapter(
        LiberoPlusRuntimeConfig(
            python=tmp_path / "python",
            libero_home=tmp_path / "libero",
            libero_config_path=tmp_path / "config.yaml",
            suite="libero_spatial",
            num_tasks=1,
            num_trials=1,
        )
    )
    pro_adapter = LiberoProBenchmarkAdapter(
        LiberoProRuntimeConfig(
            python=tmp_path / "python",
            libero_home=tmp_path / "libero",
            libero_config_path=tmp_path / "config.yaml",
            suite="libero_spatial_object",
            num_tasks=1,
            num_trials=1,
        )
    )
    replay_adapter = LiberoReplayAdapter(
        LiberoReplayConfig(
            python=tmp_path / "python",
            libero_home=tmp_path / "libero",
            libero_config_path=tmp_path / "config.yaml",
            suite="libero_spatial",
            num_tasks=1,
            items=(ReplayItemSpec(item_id="demo-0000", record_id="demo-0000", task_id=0, episode_index=0),),
        )
    )

    for result in (diag_result, sneaky_result):
        with pytest.raises(ValueError, match="diagnostic"):
            libero_adapter.aggregate([result])
        with pytest.raises(ValueError, match="diagnostic"):
            plus_adapter.aggregate([result])
        with pytest.raises(ValueError, match="diagnostic"):
            pro_adapter.aggregate([result])
        with pytest.raises(ValueError, match="diagnostic"):
            aggregate_standard_results([result], 1)

    with pytest.raises(ValueError, match="excluded from official"):
        replay_adapter.aggregate([diag_result])

    diagnostic_summary = replay_adapter.aggregate_diagnostic([diag_result])
    assert diagnostic_summary["diagnostic"] is True
    assert diagnostic_summary["official"] is False
    assert diagnostic_summary["tasks"][0]["successes"] == 1

    # Result-only shard reduction refuses diagnostic result documents.
    with pytest.raises(ValueError, match="diagnostic"):
        merge_shard_results([{"diagnostic": True, "benchmark": {"benchmark": "libero"}}])

    # Record-tree shard merge refuses diagnostic shard directories.
    manifest_path = tmp_path / "benchmark-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "supported_benchmarks": ["libero"],
                "protocol_versions": {"libero": "libero-v1"},
                "supported_suites": {"libero": ["libero_spatial"]},
                "runtime": {
                    "python": sys.executable,
                    "benchmark_root": str(tmp_path),
                    "config_path": str(tmp_path / "config.yaml"),
                },
                "defaults": {"episodes": 1},
                "benchmark_protocols": {},
            }
        ),
        encoding="utf-8",
    )
    shard_dir = tmp_path / "diag-shard"
    shard_dir.mkdir()
    (shard_dir / "manifest.json").write_text(json.dumps({"diagnostic": True}), encoding="utf-8")
    (shard_dir / "result.json").write_text(json.dumps({"diagnostic": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="diagnostic"):
        merge_shards(
            benchmark=BenchmarkName.LIBERO,
            suite="libero_spatial",
            episodes=1,
            manifest_path=manifest_path,
            shard_dirs=[shard_dir],
        )


# ---------------------------------------------------------------------------------------------------------
# 5. Replay manifest and `roboscope replay` CLI


def _make_runtime(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "benchmark-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "supported_benchmarks": ["libero"],
                "protocol_versions": {"libero": "libero-v1"},
                "supported_suites": {"libero": ["libero_spatial", "libero_object"]},
                "runtime": {
                    "python": sys.executable,
                    "benchmark_root": str(root),
                    "config_path": str(root / "config.yaml"),
                },
                "defaults": {"episodes": 50, "seed": 7, "settle_steps": 10},
                "benchmark_protocols": {},
            }
        ),
        encoding="utf-8",
    )
    return root


def _make_replay_manifest(root: Path, *, include_tape: bool = True) -> Path:
    states_path = root / "s0.npy"
    states_sha = _write_npy(states_path, np.zeros((2, 8), dtype=np.float64))
    item: dict[str, object] = {
        "item_id": "demo-0",
        "record_id": "demo-0",
        "task_id": 0,
        "init_state": {"path": "s0.npy", "index": 0, "sha256": states_sha},
        "settle_steps": 0,
        "max_steps": 4,
    }
    if include_tape:
        tape_path = root / "a0.npy"
        tape_sha = _write_npy(tape_path, np.zeros((4, 7), dtype=np.float64))
        item["action_tape"] = {"path": "a0.npy", "sha256": tape_sha}
    manifest_path = root / "replay-manifest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "items": [item]}, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def test_replay_manifest_resolves_relative_paths_and_rejects_bad_digests(tmp_path: Path) -> None:
    manifest_path = _make_replay_manifest(tmp_path)
    loaded = load_replay_manifest(manifest_path, num_tasks=10, verify_digests=True)
    assert len(loaded.items) == 1
    assert loaded.requires_policy is False
    assert loaded.items[0].init_state is not None
    assert loaded.items[0].init_state.path == (tmp_path / "s0.npy").resolve()

    # Corrupt artifact after manifest creation -> manifest loader fails loudly.
    np.save(tmp_path / "a0.npy", np.ones((4, 7), dtype=np.float64))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_replay_manifest(manifest_path, num_tasks=10, verify_digests=True)


def test_cli_replay_dry_run_and_validation_without_gpu_or_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runtime = _make_runtime(tmp_path / "rt")
    replay_manifest = _make_replay_manifest(tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda _name: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    code = cli.main(
        [
            "replay",
            "libero",
            "libero_spatial",
            "--replay-manifest",
            str(replay_manifest),
            "--runtime",
            str(runtime),
            "--output-dir",
            str(tmp_path / "out"),
            "--no-render",
            "--dry-run",
            "--json",
        ]
    )
    assert code == cli.EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["command"] == "replay"
    assert report["diagnostic"] is True
    assert report["official"] is False
    assert report["no_render"] is True
    assert report["requires_policy"] is False
    assert report["requires_gpu"] is False
    assert report["items"] == 1

    # Policy-requiring manifest without --policy is refused with EXIT_USAGE.
    no_tape_dir = tmp_path / "no_tape"
    no_tape_dir.mkdir()
    no_tape_manifest = _make_replay_manifest(no_tape_dir, include_tape=False)
    code = cli.main(
        [
            "replay",
            "libero",
            "libero_spatial",
            "--replay-manifest",
            str(no_tape_manifest),
            "--runtime",
            str(runtime),
            "--output-dir",
            str(tmp_path / "out2"),
        ]
    )
    assert code == cli.EXIT_USAGE
    assert "action_tape" in capsys.readouterr().err

    # --no-render cannot combine with --videos.
    code = cli.main(
        [
            "replay",
            "libero",
            "libero_spatial",
            "--replay-manifest",
            str(replay_manifest),
            "--runtime",
            str(runtime),
            "--no-render",
            "--videos",
            "all",
        ]
    )
    assert code == cli.EXIT_USAGE
    assert "--no-render cannot be combined with --videos" in capsys.readouterr().err


def test_cli_replay_executes_and_reports_diagnostic_json_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from roboscope_kit.runtime.benchmarks.libero import replay as replay_mod

    runtime = _make_runtime(tmp_path / "rt")
    replay_manifest = _make_replay_manifest(tmp_path)
    captured: dict[str, object] = {}

    def fake_run(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {
            "diagnostic": True,
            "official": False,
            "phase_timings": {"replay_s": 0.25},
            "result": {"episodes": 1, "successes": 1, "success_rate": 1.0},
        }

    monkeypatch.setattr(replay_mod, "run_libero_replay", fake_run)
    code = cli.main(
        [
            "replay",
            "libero",
            "libero_spatial",
            "--replay-manifest",
            str(replay_manifest),
            "--runtime",
            str(runtime),
            "--output-dir",
            str(tmp_path / "run"),
            "--no-render",
            "--json",
        ]
    )
    assert code == cli.EXIT_OK
    assert captured["no_render"] is True
    assert captured["gpu_devices"] == ("cpu",)
    summary = json.loads(capsys.readouterr().out)
    assert summary["command"] == "replay"
    assert summary["diagnostic"] is True
    assert summary["official"] is False
    assert summary["successes"] == 1
    assert summary["episodes"] == 1
