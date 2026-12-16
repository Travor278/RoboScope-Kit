# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""Opt-in diagnostic replay for LIBERO from supplied initial states and action tapes.

Diagnostic replay lets callers start an episode from a checksum-verified simulator state,
override ``settle_steps`` (including ``0``) and per-item ``max_steps``, step a checksum-verified
action tape without connecting to a ``Policy``, and optionally run headless without camera
rendering. Every record produced this way is marked ``diagnostic: true`` and excluded from
official benchmark aggregation and shard merging.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from roboscope_kit.runtime.benchmark.schema import (
    EvaluationRecord,
    WorkItem,
    WorkResult,
    accounted_episodes,
    validate_terminal_accounting,
)
from roboscope_kit.runtime.benchmark.video import VIDEOS_DIR, validate_video_options

if TYPE_CHECKING:
    from roboscope_kit.policy import PolicyExecutionContract
    from roboscope_kit.policy_config import PolicyRuntimeConfig
    from roboscope_kit.runtime.benchmark.adapters import ProcessSpec
    from roboscope_kit.runtime.benchmark.manifest import BenchmarkManifest
    from roboscope_kit.runtime.benchmark.processes import InferencePool, ManagedProcess
    from roboscope_kit.runtime.benchmark.queue import WorkQueue

REPLAY_MANIFEST_SCHEMA_VERSION = 1
LIBERO_ACTION_DIM = 7
LIBERO_ACTION_DTYPES = ("float32", "float64")
LIBERO_ACTION_REPRESENTATIONS = ("libero.delta-eef-v1", "libero.absolute-eef-v1")
_SHA256_HEX_CHARS = frozenset("0123456789abcdef")
_HASH_CHUNK_BYTES = 1024 * 1024

REASON_CUSTOM_INIT_STATE = "custom_init_state"
REASON_ACTION_TAPE = "action_tape"
REASON_SETTLE_STEPS_OVERRIDE = "settle_steps_override"
REASON_MAX_STEPS_OVERRIDE = "max_steps_override"
REASON_NO_RENDER = "no_render"
REASON_CUSTOM_RECORD_ID = "custom_record_id"

DIAGNOSTIC_PAYLOAD_KEYS = frozenset(
    {"init_state", "action_tape", "settle_steps", "max_steps", "record_id"}
)


def _require_non_bool_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; got {value!r}")
    return value


def normalize_sha256(value: Any, label: str) -> str:
    """Validate and normalize a 64-character hexadecimal SHA-256 digest."""

    if not isinstance(value, str):
        raise ValueError(f"{label} requires a 64-character hexadecimal sha256 digest")
    normalized = value.lower()
    if len(normalized) != 64 or any(ch not in _SHA256_HEX_CHARS for ch in normalized):
        raise ValueError(
            f"{label} sha256 must be a 64-character hexadecimal digest; got {value!r}"
        )
    return normalized


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a local file."""

    if not path.is_file():
        raise FileNotFoundError(f"replay artifact file does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_sha256(path: Path, expected_sha256: Any, *, label: str) -> tuple[Path, str]:
    """Verify ``path`` against ``expected_sha256`` and fail loudly on missing or mismatched digests."""

    expected = normalize_sha256(expected_sha256, label)
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(
            f"{label} SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return path, actual


@dataclass(frozen=True)
class InitStateSpec:
    """Reference to one checksum-verified simulator initial state in a local array file."""

    path: Path
    index: int
    sha256: str
    key: str | None = None

    def __post_init__(self) -> None:
        _require_non_bool_int(self.index, "init_state.index", minimum=0)
        normalized = normalize_sha256(self.sha256, "init_state")
        object.__setattr__(self, "sha256", normalized)
        if self.key is not None and (not isinstance(self.key, str) or not self.key.strip()):
            raise ValueError("init_state.key must be a non-empty string when given")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "path": str(self.path),
            "index": self.index,
            "sha256": self.sha256,
        }
        if self.key is not None:
            payload["key"] = self.key
        return payload


@dataclass(frozen=True)
class ActionTapeSpec:
    """Reference to a checksum-verified sequence of native LIBERO actions in a local array file."""

    path: Path
    sha256: str
    key: str | None = None

    def __post_init__(self) -> None:
        normalized = normalize_sha256(self.sha256, "action_tape")
        object.__setattr__(self, "sha256", normalized)
        if self.key is not None and (not isinstance(self.key, str) or not self.key.strip()):
            raise ValueError("action_tape.key must be a non-empty string when given")

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "path": str(self.path),
            "sha256": self.sha256,
        }
        if self.key is not None:
            payload["key"] = self.key
        return payload


def _resolve_artifact_path(raw_path: Any, label: str, base_dir: Path | None) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"{label}.path must be a non-empty file path string")
    candidate = Path(os.path.expanduser(raw_path))
    if not candidate.is_absolute():
        if base_dir is None:
            candidate = Path(os.path.abspath(candidate))
        else:
            candidate = Path(os.path.abspath(base_dir / candidate))
    else:
        candidate = Path(os.path.abspath(candidate))
    return candidate


def parse_init_state_payload(raw: Any, *, base_dir: Path | None = None) -> InitStateSpec:
    """Parse and validate a work item's ``init_state`` mapping."""

    if not isinstance(raw, Mapping):
        raise ValueError("init_state must be a JSON object with path, index, and sha256")
    allowed = {"path", "index", "sha256", "key"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"init_state contains unknown fields: {', '.join(unknown)}")
    for required in ("path", "index", "sha256"):
        if required not in raw:
            raise ValueError(f"init_state is missing required field {required!r}")
    return InitStateSpec(
        path=_resolve_artifact_path(raw["path"], "init_state", base_dir),
        index=_require_non_bool_int(raw["index"], "init_state.index", minimum=0),
        sha256=normalize_sha256(raw["sha256"], "init_state"),
        key=raw.get("key"),
    )


def parse_action_tape_payload(raw: Any, *, base_dir: Path | None = None) -> ActionTapeSpec:
    """Parse and validate a work item's ``action_tape`` mapping."""

    if not isinstance(raw, Mapping):
        raise ValueError("action_tape must be a JSON object with path and sha256")
    allowed = {"path", "sha256", "key"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"action_tape contains unknown fields: {', '.join(unknown)}")
    for required in ("path", "sha256"):
        if required not in raw:
            raise ValueError(f"action_tape is missing required field {required!r}")
    return ActionTapeSpec(
        path=_resolve_artifact_path(raw["path"], "action_tape", base_dir),
        sha256=normalize_sha256(raw["sha256"], "action_tape"),
        key=raw.get("key"),
    )


def _select_npz_array(archive: Any, key: str | None, default_key: str, label: str) -> np.ndarray:
    names = list(archive.files)
    if not names:
        raise ValueError(f"{label}: npz archive contains no arrays")
    if key is not None:
        if key not in names:
            raise ValueError(f"{label}: key {key!r} not found in npz archive (available: {names})")
        return np.asarray(archive[key])
    if default_key in names:
        return np.asarray(archive[default_key])
    if len(names) == 1:
        return np.asarray(archive[names[0]])
    raise ValueError(
        f"{label}: npz archive has multiple keys {names}; specify 'key' explicitly"
    )


def load_init_state(spec: InitStateSpec) -> np.ndarray:
    """Verify SHA-256 and load the indexed simulator initial state vector."""

    verify_file_sha256(spec.path, spec.sha256, label="init_state")
    suffix = spec.path.suffix.lower()
    if suffix == ".npy":
        if spec.key is not None:
            raise ValueError("init_state.key is not supported for .npy files")
        raw = np.asarray(np.load(spec.path, allow_pickle=False))
        state = _extract_indexed_state(raw, spec.index)
    elif suffix == ".npz":
        with np.load(spec.path, allow_pickle=False) as archive:
            raw = _select_npz_array(archive, spec.key, "states", "init_state")
        state = _extract_indexed_state(raw, spec.index)
    elif suffix in {".hdf5", ".h5"}:
        if spec.key is None:
            raise ValueError("init_state: HDF5 files require 'key' (for example 'data/demo_0/states')")
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("loading HDF5 init_state files requires h5py in the runtime") from exc
        with h5py.File(spec.path, "r") as handle:
            if spec.key not in handle:
                raise ValueError(f"init_state: dataset key {spec.key!r} not found in {spec.path}")
            dataset = handle[spec.key]
            if dataset.ndim == 1:
                if spec.index != 0:
                    raise ValueError(
                        f"init_state.index {spec.index} is out of bounds for 1D state vector"
                    )
                state = np.asarray(dataset[:])
            elif dataset.ndim == 2:
                if spec.index >= dataset.shape[0]:
                    raise ValueError(
                        f"init_state.index {spec.index} is out of range for {dataset.shape[0]} states"
                    )
                state = np.asarray(dataset[spec.index])
            else:
                raise ValueError(
                    f"init_state dataset must be 1D or 2D; got shape {tuple(dataset.shape)}"
                )
    else:
        raise ValueError(
            f"init_state: unsupported file format {spec.path.suffix!r} "
            "(expected .npy, .npz, .hdf5, or .h5)"
        )

    if not np.issubdtype(state.dtype, np.floating):
        raise ValueError(f"init_state must have a floating-point dtype; got {state.dtype.name}")
    if state.ndim != 1 or state.size == 0:
        raise ValueError(f"init_state entry must be a non-empty 1D vector; got shape {state.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError("init_state contains non-finite values")
    return np.ascontiguousarray(state)


def _extract_indexed_state(raw: np.ndarray, index: int) -> np.ndarray:
    if raw.ndim == 1:
        if index != 0:
            raise ValueError(f"init_state.index {index} is out of bounds for 1D state vector")
        return raw
    if raw.ndim == 2:
        if index >= raw.shape[0]:
            raise ValueError(
                f"init_state.index {index} is out of range for {raw.shape[0]} states"
            )
        return raw[index]
    raise ValueError(f"init_state array must be 1D or 2D; got shape {raw.shape}")


def load_action_tape(spec: ActionTapeSpec) -> np.ndarray:
    """Verify SHA-256 and load a native LIBERO action tape, preserving float32/float64 dtype."""

    verify_file_sha256(spec.path, spec.sha256, label="action_tape")
    suffix = spec.path.suffix.lower()
    if suffix == ".npy":
        if spec.key is not None:
            raise ValueError("action_tape.key is not supported for .npy files")
        tape = np.asarray(np.load(spec.path, allow_pickle=False))
    elif suffix == ".npz":
        with np.load(spec.path, allow_pickle=False) as archive:
            tape = _select_npz_array(archive, spec.key, "actions", "action_tape")
    elif suffix in {".hdf5", ".h5"}:
        if spec.key is None:
            raise ValueError("action_tape: HDF5 files require 'key' (for example 'data/demo_0/actions')")
        try:
            import h5py
        except ImportError as exc:
            raise RuntimeError("loading HDF5 action_tape files requires h5py in the runtime") from exc
        with h5py.File(spec.path, "r") as handle:
            if spec.key not in handle:
                raise ValueError(f"action_tape: dataset key {spec.key!r} not found in {spec.path}")
            tape = np.asarray(handle[spec.key][:])
    else:
        raise ValueError(
            f"action_tape: unsupported file format {spec.path.suffix!r} "
            "(expected .npy, .npz, .hdf5, or .h5)"
        )

    if tape.dtype.name not in LIBERO_ACTION_DTYPES:
        raise ValueError(
            f"action_tape dtype {tape.dtype.name} is unsupported; "
            f"expected one of {', '.join(LIBERO_ACTION_DTYPES)}"
        )
    if tape.ndim == 1:
        if tape.shape[0] != LIBERO_ACTION_DIM:
            raise ValueError(
                f"1D action_tape must have shape ({LIBERO_ACTION_DIM},); got {tape.shape}"
            )
        tape = tape.reshape(1, LIBERO_ACTION_DIM)
    elif tape.ndim == 2:
        if tape.shape[0] < 1 or tape.shape[1] != LIBERO_ACTION_DIM:
            raise ValueError(
                f"2D action_tape must have shape (N, {LIBERO_ACTION_DIM}) with N >= 1; got {tape.shape}"
            )
    else:
        raise ValueError(f"action_tape must be 1D or 2D; got shape {tape.shape}")
    if not np.all(np.isfinite(tape)):
        raise ValueError("action_tape contains non-finite values")
    return np.ascontiguousarray(tape)


def diagnostic_reasons_for_payload(
    payload: Mapping[str, Any], *, no_render: bool = False
) -> tuple[str, ...]:
    """Return the sorted diagnostic reasons active for a work item, or empty for official eval."""

    reasons: list[str] = []
    if "init_state" in payload and payload["init_state"] is not None:
        reasons.append(REASON_CUSTOM_INIT_STATE)
    if "action_tape" in payload and payload["action_tape"] is not None:
        reasons.append(REASON_ACTION_TAPE)
    if "settle_steps" in payload and payload["settle_steps"] is not None:
        reasons.append(REASON_SETTLE_STEPS_OVERRIDE)
    if "max_steps" in payload and payload["max_steps"] is not None:
        reasons.append(REASON_MAX_STEPS_OVERRIDE)
    if no_render:
        reasons.append(REASON_NO_RENDER)
    if "record_id" in payload and payload["record_id"] is not None:
        reasons.append(REASON_CUSTOM_RECORD_ID)
    return tuple(sorted(reasons))


def has_diagnostic_results(results: Sequence[WorkResult]) -> bool:
    """Return whether any work result or terminal record is marked diagnostic."""

    for result in results:
        if result.metadata.get("diagnostic"):
            return True
        if any(record.metadata.get("diagnostic") for record in result.records):
            return True
    return False


def require_non_diagnostic_results(results: Sequence[WorkResult], context: str) -> None:
    """Refuse diagnostic records in official benchmark aggregation."""

    if has_diagnostic_results(results):
        raise ValueError(f"diagnostic records are excluded from {context}")


def capture_final_state(env: object, observation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Capture exact final simulator state vectors and SHA-256 digests for replay parity checks."""

    state: dict[str, Any] = {}
    sim = getattr(env, "sim", None)
    if sim is None:
        sim = getattr(getattr(env, "env", None), "sim", None)
    data = getattr(sim, "data", None)
    if data is not None:
        qpos_raw = getattr(data, "qpos", None)
        qvel_raw = getattr(data, "qvel", None)
        if qpos_raw is not None:
            qpos = np.ascontiguousarray(qpos_raw, dtype=np.float64).reshape(-1)
            state["qpos"] = qpos.tolist()
            state["qpos_sha256"] = hashlib.sha256(qpos.tobytes()).hexdigest()
        if qvel_raw is not None:
            qvel = np.ascontiguousarray(qvel_raw, dtype=np.float64).reshape(-1)
            state["qvel"] = qvel.tolist()
            state["qvel_sha256"] = hashlib.sha256(qvel.tobytes()).hexdigest()
    get_sim_state = getattr(env, "get_sim_state", None)
    if callable(get_sim_state):
        flat = np.ascontiguousarray(get_sim_state(), dtype=np.float64).reshape(-1)
        state["sim_state_sha256"] = hashlib.sha256(flat.tobytes()).hexdigest()
    if observation is not None:
        if "robot0_eef_pos" in observation:
            eef_pos = np.ascontiguousarray(observation["robot0_eef_pos"], dtype=np.float64).reshape(-1)
            state["eef_pos"] = eef_pos.tolist()
        if "robot0_eef_quat" in observation:
            eef_quat = np.ascontiguousarray(observation["robot0_eef_quat"], dtype=np.float64).reshape(-1)
            state["eef_quat"] = eef_quat.tolist()
    return state


@dataclass(frozen=True)
class ReplayItemSpec:
    """One diagnostic replay item loaded from a replay manifest."""

    item_id: str
    record_id: str
    task_id: int
    episode_index: int
    init_state: InitStateSpec | None = None
    action_tape: ActionTapeSpec | None = None
    settle_steps: int | None = None
    max_steps: int | None = None

    def to_work_item(self, ordinal: int) -> WorkItem:
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "start_episode": self.episode_index,
            "num_trials": 1,
            "record_id": self.record_id,
        }
        if self.init_state is not None:
            payload["init_state"] = self.init_state.to_payload()
        if self.action_tape is not None:
            payload["action_tape"] = self.action_tape.to_payload()
        if self.settle_steps is not None:
            payload["settle_steps"] = self.settle_steps
        if self.max_steps is not None:
            payload["max_steps"] = self.max_steps
        return WorkItem(
            ordinal=ordinal,
            item_id=self.item_id,
            group_id=f"task-{self.task_id:04d}",
            payload=payload,
            expected_results=1,
        )


@dataclass(frozen=True)
class ReplayManifest:
    """Validated diagnostic replay manifest."""

    path: Path
    sha256: str
    items: tuple[ReplayItemSpec, ...]

    @property
    def requires_policy(self) -> bool:
        return any(item.action_tape is None for item in self.items)


def load_replay_manifest(
    path: Path,
    *,
    num_tasks: int,
    num_eval_states: int = 50,
    verify_digests: bool = True,
) -> ReplayManifest:
    """Load, validate, and optionally SHA-256-verify a LIBERO diagnostic replay manifest."""

    resolved = Path(os.path.abspath(os.path.expanduser(path)))
    if not resolved.is_file():
        raise FileNotFoundError(f"replay manifest does not exist: {resolved}")
    raw_bytes = resolved.read_bytes()
    manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        document = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"replay manifest {resolved} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError("replay manifest root must be a JSON object")
    if document.get("schema_version") != REPLAY_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"replay manifest schema_version must be {REPLAY_MANIFEST_SCHEMA_VERSION}"
        )
    allowed_top = {"schema_version", "items"}
    unknown_top = sorted(set(document) - allowed_top)
    if unknown_top:
        raise ValueError(f"replay manifest contains unknown top-level fields: {', '.join(unknown_top)}")
    raw_items = document.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("replay manifest 'items' must be a non-empty list")

    base_dir = resolved.parent
    seen_item_ids: set[str] = set()
    seen_record_ids: set[str] = set()
    items: list[ReplayItemSpec] = []
    allowed_item_keys = {
        "item_id",
        "record_id",
        "task_id",
        "episode_index",
        "init_state",
        "action_tape",
        "settle_steps",
        "max_steps",
    }
    for index, raw_item in enumerate(raw_items):
        if not isinstance(raw_item, Mapping):
            raise ValueError(f"replay manifest item {index} must be a JSON object")
        unknown_item = sorted(set(raw_item) - allowed_item_keys)
        if unknown_item:
            raise ValueError(
                f"replay manifest item {index} contains unknown fields: {', '.join(unknown_item)}"
            )
        if "task_id" not in raw_item:
            raise ValueError(f"replay manifest item {index} is missing 'task_id'")
        task_id = _require_non_bool_int(raw_item["task_id"], f"items[{index}].task_id", minimum=0)
        if task_id >= num_tasks:
            raise ValueError(
                f"items[{index}].task_id {task_id} is out of range (expected 0..{num_tasks - 1})"
            )
        init_state = (
            parse_init_state_payload(raw_item["init_state"], base_dir=base_dir)
            if raw_item.get("init_state") is not None
            else None
        )
        action_tape = (
            parse_action_tape_payload(raw_item["action_tape"], base_dir=base_dir)
            if raw_item.get("action_tape") is not None
            else None
        )
        if "episode_index" in raw_item and raw_item["episode_index"] is not None:
            episode_index = _require_non_bool_int(
                raw_item["episode_index"], f"items[{index}].episode_index", minimum=0
            )
        elif init_state is not None:
            episode_index = 0
        else:
            raise ValueError(
                f"items[{index}] must specify 'init_state' or 'episode_index'"
            )
        if init_state is None and episode_index >= num_eval_states:
            raise ValueError(
                f"items[{index}].episode_index {episode_index} exceeds the {num_eval_states} "
                "official LIBERO initial states"
            )
        settle_steps = (
            _require_non_bool_int(
                raw_item["settle_steps"], f"items[{index}].settle_steps", minimum=0
            )
            if raw_item.get("settle_steps") is not None
            else None
        )
        max_steps = (
            _require_non_bool_int(
                raw_item["max_steps"], f"items[{index}].max_steps", minimum=1
            )
            if raw_item.get("max_steps") is not None
            else None
        )
        item_id = raw_item.get("item_id")
        if item_id is None:
            item_id = f"replay-{index:04d}-task-{task_id:04d}"
        elif not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"items[{index}].item_id must be a non-empty string")
        record_id = raw_item.get("record_id")
        if record_id is None:
            record_id = item_id
        elif not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"items[{index}].record_id must be a non-empty string")
        if item_id in seen_item_ids:
            raise ValueError(f"replay manifest contains duplicate item_id {item_id!r}")
        if record_id in seen_record_ids:
            raise ValueError(f"replay manifest contains duplicate record_id {record_id!r}")
        seen_item_ids.add(item_id)
        seen_record_ids.add(record_id)
        if verify_digests:
            if init_state is not None:
                verify_file_sha256(
                    init_state.path, init_state.sha256, label=f"items[{index}].init_state"
                )
            if action_tape is not None:
                verify_file_sha256(
                    action_tape.path, action_tape.sha256, label=f"items[{index}].action_tape"
                )
        items.append(
            ReplayItemSpec(
                item_id=item_id,
                record_id=record_id,
                task_id=task_id,
                episode_index=episode_index,
                init_state=init_state,
                action_tape=action_tape,
                settle_steps=settle_steps,
                max_steps=max_steps,
            )
        )
    return ReplayManifest(path=resolved, sha256=manifest_sha256, items=tuple(items))


@dataclass(frozen=True)
class LiberoReplayConfig:
    """Configuration for a diagnostic LIBERO replay run."""

    python: Path
    libero_home: Path
    libero_config_path: Path
    suite: str
    num_tasks: int
    items: tuple[ReplayItemSpec, ...]
    seed: int = 7
    settle_steps: int = 10
    max_steps: int | None = None
    action_representation: str = "libero.delta-eef-v1"
    render_backend: str = "egl"
    no_render: bool = False
    video_mode: str = "none"
    max_videos: int | None = None
    trace: bool = False
    cpu_threads: int = 1

    def __post_init__(self) -> None:
        if not self.items:
            raise ValueError("LIBERO replay requires at least one item")
        if self.num_tasks < 1:
            raise ValueError("LIBERO task count must be positive")
        _require_non_bool_int(self.settle_steps, "settle_steps", minimum=0)
        if self.max_steps is not None:
            _require_non_bool_int(self.max_steps, "max_steps", minimum=1)
        if self.cpu_threads < 1:
            raise ValueError("LIBERO cpu_threads must be positive")
        if self.action_representation not in LIBERO_ACTION_REPRESENTATIONS:
            raise ValueError(
                f"unsupported LIBERO action representation: {self.action_representation!r}"
            )
        if self.render_backend not in {"egl", "osmesa"}:
            raise ValueError(f"unsupported LIBERO render backend: {self.render_backend!r}")
        if type(self.no_render) is not bool:
            raise ValueError("no_render must be a boolean")
        if type(self.trace) is not bool:
            raise ValueError("trace must be a boolean")
        validate_video_options(self.video_mode, self.max_videos)
        if self.no_render and self.video_mode != "none":
            raise ValueError("--no-render cannot be combined with episode video recording")
        if self.no_render and any(item.action_tape is None for item in self.items):
            raise ValueError(
                "--no-render requires every replay item to supply an action_tape "
                "(LIBERO policies require rendered camera observations)"
            )


class LiberoReplayAdapter:
    """Diagnostic LIBERO replay adapter sharing the LIBERO worker and durable queue."""

    def __init__(self, config: LiberoReplayConfig) -> None:
        self.config = config

    def work_items(self) -> list[WorkItem]:
        return [item.to_work_item(ordinal) for ordinal, item in enumerate(self.config.items)]

    def worker_process(
        self,
        *,
        worker_id: int,
        gpu_device: str,
        queue_dir: Path,
        state_dir: Path,
        output_dir: Path,
        replica_socket: Path | None = None,
        execution_contract: PolicyExecutionContract | None = None,
    ) -> ProcessSpec:
        from roboscope_kit.runtime.benchmark.adapters import CPU_DEVICE, ProcessSpec
        from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

        from .adapter import write_libero_config

        runtime_config_path = (
            state_dir / "libero-config" / self.config.libero_config_path.name
        )
        write_libero_config(runtime_config_path, self.config.libero_home)
        action_representation = (
            execution_contract.action_representation
            if execution_contract is not None
            else self.config.action_representation
        )
        command: list[str] = [
            str(self.config.python),
            "-m",
            "roboscope_kit.runtime.benchmarks.libero.worker",
            "--worker-id",
            str(worker_id),
            "--suite",
            self.config.suite,
            "--seed",
            str(self.config.seed),
            "--settle-steps",
            str(self.config.settle_steps),
            "--action-representation",
            action_representation,
            "--queue-dir",
            str(queue_dir),
            "--worker-state-dir",
            str(state_dir),
        ]
        if replica_socket is not None:
            command += ["--policy-socket", str(replica_socket)]
        if self.config.max_steps is not None:
            command += ["--max-steps", str(self.config.max_steps)]
        if self.config.no_render:
            command.append("--no-render")
        if self.config.video_mode != "none":
            command += [
                "--video-mode",
                self.config.video_mode,
                "--video-dir",
                str(output_dir / VIDEOS_DIR),
            ]
            if self.config.max_videos is not None:
                command += ["--max-videos", str(self.config.max_videos)]
        if self.config.trace:
            command += ["--trace-dir", str(output_dir / "trace")]
        if execution_contract is not None:
            if getattr(execution_contract, "interactive", False):
                command.append("--interactive-policy")
            image_sizes = execution_contract.image_sizes
            for feature, flag in (("images.primary", "--primary-size"), ("images.wrist", "--wrist-size")):
                if feature in image_sizes:
                    height, width = image_sizes[feature]
                    command += [flag, f"{height}x{width}"]
        threads = str(self.config.cpu_threads)
        env: dict[str, str] = {
            "PYTHONPATH": (
                f"{self.config.libero_home}:{kit_import_root()}:{os.environ.get('PYTHONPATH', '')}"
            ),
            "LIBERO_HOME": str(self.config.libero_home),
            "LIBERO_CONFIG_PATH": str(runtime_config_path.parent),
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "NUMEXPR_NUM_THREADS": threads,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if self.config.no_render:
            env["MUJOCO_GL"] = "disabled"
        else:
            env["MUJOCO_GL"] = self.config.render_backend
            env["PYOPENGL_PLATFORM"] = self.config.render_backend
            if self.config.render_backend == "egl" and gpu_device != CPU_DEVICE:
                env["CUDA_VISIBLE_DEVICES"] = gpu_device
        return ProcessSpec(command=tuple(command), env=env)

    def aggregate(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        """Refuse official aggregation on diagnostic replay results."""

        raise ValueError(
            "diagnostic replay results are excluded from official LIBERO aggregation; "
            "use aggregate_diagnostic() instead"
        )

    def aggregate_diagnostic(self, results: Sequence[WorkResult]) -> dict[str, Any]:
        """Summarize diagnostic replay records without producing an official benchmark score."""

        tasks: dict[int, dict[str, Any]] = {}
        records_summary: list[dict[str, Any]] = []
        inference_wait_s = 0.0
        episode_elapsed_s = 0.0
        reset_history = {"replayed_resets": 0, "reset_replay_s": 0.0, "restored_reset_histories": 0}
        for result in results:
            inference_wait_s += float(result.metadata.get("inference_wait_s", 0.0))
            for name in reset_history:
                reset_history[name] += result.metadata.get(name, 0)
            episode_elapsed_s += sum(record.elapsed_s for record in result.records)
            task_id = int(result.metadata["task_id"])
            task = tasks.setdefault(
                task_id,
                {
                    "task_id": task_id,
                    "task_description": result.metadata["task_description"],
                    "episodes": 0,
                    "successes": 0,
                },
            )
            task["episodes"] += len(result.records)
            task["successes"] += sum(record.success for record in result.records)
            for record in result.records:
                records_summary.append(_record_summary(record))
        ordered_task_ids = sorted(tasks)
        rows = []
        for task_id in ordered_task_ids:
            row = tasks[task_id]
            row["success_rate"] = row["successes"] / row["episodes"] if row["episodes"] else 0.0
            rows.append(row)
        return {
            "diagnostic": True,
            "official": False,
            "tasks": rows,
            "records": records_summary,
            "runtime_metrics": {
                "inference_wait_s": inference_wait_s,
                "episode_elapsed_s": episode_elapsed_s,
                "inference_wait_ratio": inference_wait_s / max(episode_elapsed_s, 1e-9),
                **reset_history,
            },
        }

    def metadata(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "adapter": type(self).__name__,
            "benchmark": "libero",
            "suite": self.config.suite,
            "diagnostic": True,
            "mode": "diagnostic-replay",
            "seed": self.config.seed,
            "settle_steps": self.config.settle_steps,
            "action_representation": self.config.action_representation,
            "no_render": self.config.no_render,
            "render_backend": "disabled" if self.config.no_render else self.config.render_backend,
            "items": len(self.config.items),
        }
        if self.config.max_steps is not None:
            info["max_steps"] = self.config.max_steps
        if self.config.trace:
            info["trace"] = True
        return info


def _record_summary(record: EvaluationRecord) -> dict[str, Any]:
    return {
        "record_id": record.record_id,
        "success": record.success,
        "steps": record.steps,
        "elapsed_s": record.elapsed_s,
        "diagnostic": bool(record.metadata.get("diagnostic", True)),
        "diagnostic_reasons": list(record.metadata.get("diagnostic_reasons") or ()),
        "metadata": dict(record.metadata),
    }


def aggregate_diagnostic_standard(results: Sequence[WorkResult], total_records: int) -> dict[str, Any]:
    """Progress and count summary for diagnostic replay runs (explicitly non-official)."""

    records = [record for result in results for record in result.records]
    successes = sum(record.success for record in records)
    total_steps = sum(record.steps for record in records)
    return {
        "state": "complete" if len(records) == total_records else "running",
        "diagnostic": True,
        "official": False,
        "episodes": len(records),
        "successes": successes,
        "failures": len(records) - successes,
        "total_steps": total_steps,
        "total_episodes": total_records,
        "success_rate": successes / len(records) if records else 0.0,
        "completed_items": len(results),
    }


def run_libero_replay(
    *,
    manifest: BenchmarkManifest,
    replay_manifest: ReplayManifest,
    suite: str,
    output_dir: Path,
    no_render: bool = False,
    concurrency: int = 1,
    replicas: int = 1,
    policy: PolicyRuntimeConfig | None = None,
    checkpoint_path: Path | None = None,
    action_representation: str = "libero.delta-eef-v1",
    settle_steps: int | None = None,
    max_steps: int | None = None,
    video_mode: str = "none",
    max_videos: int | None = None,
    trace: bool = False,
    gpu_devices: tuple[str, ...] = ("cpu",),
    poll_interval_s: float = 0.05,
) -> dict[str, Any]:
    """Run a diagnostic LIBERO replay pass through the Kit's queue and LIBERO worker."""

    from roboscope_kit.benchmark_specs import (
        BenchmarkName,
        benchmark_camera_support,
        benchmark_rendered_image_features,
        get_benchmark_spec,
    )
    from roboscope_kit.policy import DEFAULT_EVAL_MODE
    from roboscope_kit.runtime.benchmark.orchestrator import append_event
    from roboscope_kit.runtime.benchmark.output import reserve_output_directory
    from roboscope_kit.runtime.benchmark.policy_process import PolicyProcessAdapter
    from roboscope_kit.runtime.benchmark.processes import (
        InferencePool,
        reap_children_on_exit,
        start_process,
    )
    from roboscope_kit.runtime.benchmark.queue import WorkQueue, atomic_json

    from .factory import LIBERO_TASK_COUNTS

    if suite not in LIBERO_TASK_COUNTS:
        supported = ", ".join(sorted(LIBERO_TASK_COUNTS))
        raise ValueError(f"libero does not support suite {suite!r}; supported suites: {supported}")
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if policy is not None and replicas < 1:
        raise ValueError("replicas must be positive when a Policy is supplied")
    if replay_manifest.requires_policy and (policy is None or checkpoint_path is None):
        raise ValueError(
            "replay manifest contains items without action_tape; supply --policy and --checkpoint"
        )
    if (policy is None) != (checkpoint_path is None):
        raise ValueError("--policy and --checkpoint must be given together")
    if no_render and policy is not None:
        raise ValueError("--no-render cannot be combined with --policy")

    runtime_python = manifest.runtime_path("python")
    runtime_root = manifest.runtime_path("benchmark_root")
    runtime_config = manifest.runtime_path("config_path")
    assert runtime_python is not None and runtime_root is not None and runtime_config is not None

    config = LiberoReplayConfig(
        python=runtime_python,
        libero_home=runtime_root,
        libero_config_path=runtime_config,
        suite=suite,
        num_tasks=LIBERO_TASK_COUNTS[suite],
        items=replay_manifest.items,
        seed=int(manifest.defaults.get("seed", 7)),
        settle_steps=(
            int(manifest.defaults.get("settle_steps", 10))
            if settle_steps is None
            else settle_steps
        ),
        max_steps=max_steps,
        action_representation=action_representation,
        render_backend=str(manifest.defaults.get("render_backend", "egl")),
        no_render=no_render,
        video_mode=video_mode,
        max_videos=max_videos if video_mode != "none" else None,
        trace=trace,
        cpu_threads=int(manifest.defaults.get("client_cpu_threads", 1)),
    )
    adapter = LiberoReplayAdapter(config)
    items = adapter.work_items()
    total_records = sum(item.expected_results for item in items)
    ready_timeout_s = float(manifest.defaults.get("ready_timeout_s", 300))
    worker_count = max(1, min(concurrency, len(items)))

    with ExitStack() as stack:
        lock = stack.enter_context(reserve_output_directory(output_dir))
        stack.enter_context(reap_children_on_exit(lock))
        queue = WorkQueue(output_dir / "queue")
        state_dir = output_dir / "worker-state"
        state_dir.mkdir(parents=True, exist_ok=True)
        events_path = output_dir / "events.jsonl"
        events_path.write_text("", encoding="utf-8")

        pool: InferencePool | None = None
        execution_contract: PolicyExecutionContract | None = None
        inference_metadata: dict[str, Any] | None = None
        if policy is not None:
            assert checkpoint_path is not None
            benchmark_spec = get_benchmark_spec(BenchmarkName.LIBERO, suite)
            inference_adapter = PolicyProcessAdapter(
                command=policy.command,
                checkpoint_path=checkpoint_path,
                benchmark=BenchmarkName.LIBERO,
                suite=suite,
                benchmark_spec=benchmark_spec,
                cwd=policy.cwd,
                load_timeout_s=ready_timeout_s,
                eval_mode=DEFAULT_EVAL_MODE,
                camera_support=benchmark_camera_support(
                    benchmark_spec,
                    dict(manifest.defaults),
                    manifest.benchmark_protocols.get(BenchmarkName.LIBERO),
                ),
                rendered_image_features=benchmark_rendered_image_features(
                    benchmark_spec, manifest.benchmark_protocols.get(BenchmarkName.LIBERO)
                ),
            )
            pool = InferencePool(
                adapter=inference_adapter,
                gpu_devices=gpu_devices,
                base_port=int(manifest.defaults.get("base_port", 16694)),
                output_dir=output_dir / "servers",
                ready_timeout_s=ready_timeout_s,
            )

        workers: dict[int, ManagedProcess] = {}
        try:
            if pool is not None:
                append_event(events_path, {"type": "phase", "phase": "server-starting"})
                pool.scale(replicas, ready_timeout_s=ready_timeout_s)
                pool.ensure_healthy(ready_timeout_s=ready_timeout_s)
                execution_contract = pool.adapter.execution_contract()

            queue.initialize(items)
            manifest_doc: dict[str, Any] = {
                "sdk_version": 1,
                "diagnostic": True,
                "official": False,
                "mode": "diagnostic-replay",
                "replay_manifest": {
                    "path": str(replay_manifest.path),
                    "sha256": replay_manifest.sha256,
                },
                "benchmark": adapter.metadata(),
                "items": [item.to_dict() for item in items],
                "total_records": total_records,
                "execution": {
                    "concurrency": worker_count,
                    "replicas": replicas if pool is not None else 0,
                },
            }
            if execution_contract is not None:
                manifest_doc["policy_io"] = execution_contract.to_dict()
            atomic_json(output_dir / "manifest.json", manifest_doc)

            append_event(events_path, {"type": "phase", "phase": "workers-starting"})
            started = time.monotonic()
            for worker_id in range(worker_count):
                gpu_device = gpu_devices[worker_id % len(gpu_devices)]
                replica_socket = (
                    pool.contexts[worker_id % replicas].socket_path if pool is not None else None
                )
                spec = adapter.worker_process(
                    worker_id=worker_id,
                    gpu_device=gpu_device,
                    queue_dir=queue.root,
                    state_dir=state_dir,
                    output_dir=output_dir,
                    replica_socket=replica_socket,
                    execution_contract=execution_contract,
                )
                log_path = output_dir / "workers" / f"worker-{worker_id:03d}-attempt-000.log"
                workers[worker_id] = start_process(spec, log_path, ready_timeout_s)

            _wait_replay_workers_ready(workers, state_dir, ready_timeout_s, poll_interval_s, pool)
            append_event(events_path, {"type": "phase", "phase": "replay"})
            queue.start()
            eval_started = time.monotonic()
            results = _monitor_replay(
                queue=queue,
                workers=workers,
                total_records=total_records,
                output_dir=output_dir,
                events_path=events_path,
                poll_interval_s=poll_interval_s,
                pool=pool,
            )
            replay_s = time.monotonic() - eval_started
            queue.request_stop()
            _wait_replay_workers_exit(workers)
        finally:
            queue.request_stop()
            for managed in workers.values():
                with suppress(Exception):
                    managed.stop()
            if pool is not None:
                with suppress(Exception):
                    inference_metadata = pool.adapter.metadata()
                pool.stop()

        elapsed_s = time.monotonic() - started
        validate_terminal_accounting(results, total_records)
        if not all(
            result.metadata.get("diagnostic")
            and all(record.metadata.get("diagnostic") for record in result.records)
            for result in results
        ):
            raise RuntimeError("replay worker produced a record without diagnostic marking")

        ordered_by_id = {item.item_id: item.ordinal for item in items}
        ordered_results = sorted(results, key=lambda result: ordered_by_id[result.item_id])
        diagnostic_result = adapter.aggregate_diagnostic(ordered_results)
        standard = aggregate_diagnostic_standard(ordered_results, total_records)
        standard["elapsed_s"] = elapsed_s
        standard["steps_per_s"] = standard["total_steps"] / max(elapsed_s, 1e-9)
        standard["episodes_per_s"] = standard["episodes"] / max(elapsed_s, 1e-9)
        output: dict[str, Any] = {
            "sdk_version": 1,
            "diagnostic": True,
            "official": False,
            "mode": "diagnostic-replay",
            "replay_manifest": {
                "path": str(replay_manifest.path),
                "sha256": replay_manifest.sha256,
            },
            "phase_timings": {
                "replay_s": replay_s,
                "elapsed_s": elapsed_s,
            },
            "benchmark": adapter.metadata(),
            "result": standard,
            "diagnostic_result": diagnostic_result,
            "record_success": {
                record.record_id: record.success
                for result in ordered_results
                for record in result.records
            },
        }
        if inference_metadata is not None:
            output["inference"] = inference_metadata
        if execution_contract is not None:
            output["policy_io"] = execution_contract.to_dict()
        atomic_json(output_dir / "result.json", output)
        append_event(events_path, {"type": "complete", **standard})
        return output


def _check_replay_processes(workers: dict[int, ManagedProcess], pool: InferencePool | None) -> None:
    if pool is not None:
        pool.check()
    for worker_id, managed in workers.items():
        code = managed.process.poll()
        if code is not None:
            detail = managed.failure_detail()
            raise RuntimeError(
                f"replay worker {worker_id} exited unexpectedly with code {code}: {detail}"
            )


def _wait_replay_workers_ready(
    workers: dict[int, ManagedProcess],
    state_dir: Path,
    timeout_s: float,
    poll_interval_s: float,
    pool: InferencePool | None,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all((state_dir / f"worker-{worker_id:03d}.json").exists() for worker_id in workers):
            return
        _check_replay_processes(workers, pool)
        time.sleep(poll_interval_s)
    raise TimeoutError("replay workers did not become ready")


def _monitor_replay(
    *,
    queue: WorkQueue,
    workers: dict[int, ManagedProcess],
    total_records: int,
    output_dir: Path,
    events_path: Path,
    poll_interval_s: float,
    pool: InferencePool | None,
) -> list[WorkResult]:
    from roboscope_kit.runtime.benchmark.orchestrator import append_event
    from roboscope_kit.runtime.benchmark.queue import atomic_json

    reported = -1
    while True:
        _check_replay_processes(workers, pool)
        observable_results, _ = queue.observe()
        count = accounted_episodes(observable_results)
        if count != reported:
            progress = aggregate_diagnostic_standard(observable_results, total_records)
            atomic_json(output_dir / "progress.json", progress)
            append_event(events_path, {"type": "progress", **progress})
            reported = count
        if count == total_records and queue.is_drained():
            return queue.completed_results()
        time.sleep(poll_interval_s)


def _wait_replay_workers_exit(workers: dict[int, ManagedProcess], timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    for managed in workers.values():
        remaining = max(0.1, deadline - time.monotonic())
        with suppress(Exception):
            managed.process.wait(timeout=remaining)


__all__ = [
    "DIAGNOSTIC_PAYLOAD_KEYS",
    "LIBERO_ACTION_DIM",
    "LIBERO_ACTION_DTYPES",
    "LIBERO_ACTION_REPRESENTATIONS",
    "REASON_ACTION_TAPE",
    "REASON_CUSTOM_INIT_STATE",
    "REASON_CUSTOM_RECORD_ID",
    "REASON_MAX_STEPS_OVERRIDE",
    "REASON_NO_RENDER",
    "REASON_SETTLE_STEPS_OVERRIDE",
    "REPLAY_MANIFEST_SCHEMA_VERSION",
    "ActionTapeSpec",
    "InitStateSpec",
    "LiberoReplayAdapter",
    "LiberoReplayConfig",
    "ReplayItemSpec",
    "ReplayManifest",
    "aggregate_diagnostic_standard",
    "capture_final_state",
    "diagnostic_reasons_for_payload",
    "file_sha256",
    "has_diagnostic_results",
    "load_action_tape",
    "load_init_state",
    "load_replay_manifest",
    "normalize_sha256",
    "parse_action_tape_payload",
    "parse_init_state_payload",
    "require_non_diagnostic_results",
    "run_libero_replay",
    "verify_file_sha256",
]
