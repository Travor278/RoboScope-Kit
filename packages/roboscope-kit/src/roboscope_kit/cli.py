# Copyright 2026 RoboScope Team
# SPDX-License-Identifier: Apache-2.0

"""The ``roboscope`` command: evaluate a Policy, replay diagnostics, check or build runtimes, merge, hosts.

``roboscope`` and ``python -m roboscope_kit`` are the same program. It only assembles arguments: ``eval``
and ``check`` call the unchanged benchmark runtime (:mod:`roboscope_kit.runtime.benchmark.cli`) with the
argument list ``python -m roboscope_kit.runtime.benchmark`` takes, and ``merge`` calls the unchanged shard
merge with its own arguments. ``eval --hosts`` and ``hosts`` (:mod:`roboscope_kit.hosts`) run those same
commands on registered SSH hosts. Those two module commands are deprecated.

Exit codes: 0 success; 1 the evaluation, check, build or merge failed, also when the runtime refused it before
the first episode (a missing checkpoint, an output directory in use); 2 this command refused its arguments or
a precondition; 128 + N after signal N.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from itertools import takewhile
from pathlib import Path
from typing import Any

from roboscope_kit.benchmark_specs import BenchmarkName
from roboscope_kit.build_fetch import CONNECTIONS_ENV, JOBS_ENV
from roboscope_kit.build_ui import is_rich_tty, run_build_command
from roboscope_kit.eval_ui import EvalProgressWatcher
from roboscope_kit.licenses import (
    ACCEPT_OPTION,
    ACCEPTED_NAME,
    BENCHMARK_LICENSES,
    accept_environment,
    describe,
    how_to_accept,
    pending_licenses,
)
from roboscope_kit.mirrors import configure_build_mirrors
from roboscope_kit.policy import EVAL_MODES
from roboscope_kit.policy_config import POLICY_CONFIG_SCHEMA_VERSION, load_policy_runtime_config
from roboscope_kit.runtime.benchmark.factories import check_trace_request
from roboscope_kit.runtime.benchmark.resume import has_run_state, is_complete
from roboscope_kit.runtime.benchmark.run_cache import CACHE_MODES
from roboscope_kit.runtime.benchmark.video import VIDEO_MODES, check_video_request

PROG = "roboscope"
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
MANIFEST_NAME = "benchmark-manifest.json"
RUNTIME_GITIGNORE_TEXT = "# Created by roboscope build.\n*\n"
# Where eval, check and merge write their results when --output-dir is not given.
RUNS_DIR_NAME = "roboscope-runs"
RUNS_GITIGNORE_TEXT = "# Created by roboscope.\n*\n"
REPOSITORY_URL = "https://github.com/MINT-SJTU/RoboScope-Kit"

# Benchmarks whose build script reads only the shipped ``benchmarks/`` tree, so the copy in the wheel can run
# it. The values are the free space, in GB, a first build needs: rough upper bounds from the asset sizes the
# scripts state plus their environments.
BUILDABLE_BENCHMARKS: dict[BenchmarkName, int] = {
    BenchmarkName.CALVIN: 10,
    BenchmarkName.LIBERO: 10,
    BenchmarkName.LIBERO_PLUS: 25,
    BenchmarkName.LIBERO_PRO: 10,
    BenchmarkName.LIBERO_PRO_2: 10,
    BenchmarkName.LIBERO_MAX: 35,
    BenchmarkName.MANISKILL: 15,
    BenchmarkName.METAWORLD: 2,
    BenchmarkName.RLBENCH: 40,
    BenchmarkName.ROBOCASA: 20,
    BenchmarkName.ROBOCASA365: 45,
    BenchmarkName.ROBODOJO: 100,
    BenchmarkName.ROBOINF: 45,
    BenchmarkName.ROBOMIMIC: 12,
    BenchmarkName.ROBOTWIN: 45,
    BenchmarkName.SIMPLER_ENV: 15,
    BenchmarkName.VLA_ARENA: 15,
}

# Benchmarks that ship complete in the package. ``build`` copies their runtime (the manifest and the files
# beside it) and registers it; without a build, ``eval`` and ``check`` use the package's own copy.
BUILTIN_BENCHMARKS: frozenset[BenchmarkName] = frozenset({BenchmarkName.TOY})

# Benchmarks that read settings from a ``benchmark-config.json`` beside the Policy script.
CONFIGURED_BENCHMARKS: frozenset[BenchmarkName] = frozenset({BenchmarkName.METAWORLD})

# Benchmarks that currently support `roboscope replay` diagnostic replay.
REPLAY_BENCHMARKS: tuple[BenchmarkName, ...] = (BenchmarkName.LIBERO,)

# Options of earlier versions and what replaces them, for the error that refuses them.
REMOVED_OPTIONS = {
    "--policy-config": "put its command in --policy",
    "--policy-python": 'name it in --policy "/path/to/python policy.py"',
    "--policy-cwd": "run roboscope in that directory",
    "--checkpoint-source": "it is now --checkpoint",
    "--benchmark-manifest": "it is now --runtime",
}


def _absolute(path: str | Path) -> Path:
    """An absolute, normalized path; symlinks are kept, so a virtual environment's Python stays itself."""

    return Path(os.path.abspath(os.path.expanduser(path)))


class UsageError(Exception):
    """The command cannot start; reported with exit code 2."""


class _ArgumentParser(argparse.ArgumentParser):
    """Take options by their full names, and raise argument errors so ``main`` can report them as JSON."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**{**kwargs, "allow_abbrev": False})

    def parse_args(self, args=None, namespace=None):
        """Also take the SUITEs of ``eval`` and the INSTALL_DIR of ``build`` after an option."""

        namespace, extra = self.parse_known_args(args, namespace)
        left_over = [item for item in extra if item != "--"]
        if namespace.command == "eval" and not any(item.startswith("-") for item in left_over):
            namespace.suites = [*namespace.suites, *left_over]
            left_over = []
        if (
            namespace.command == "build" and namespace.install_dir is None
            and len(left_over) == 1 and not left_over[0].startswith("-")
        ):
            namespace.install_dir = Path(left_over[0])
            left_over = []
        if left_over:
            self.error(f"unrecognized arguments: {' '.join(extra)}")
        return namespace

    def error(self, message: str):
        raise _ParseError(self, message)


class _ParseError(Exception):
    def __init__(self, parser: argparse.ArgumentParser, message: str) -> None:
        super().__init__(message)
        self.parser = parser


# ---------------------------------------------------------------------------------------------------------
# Locations


def roboscope_home() -> Path:
    """Kit home for runtimes, registry and cache: ``$ROBOSCOPE_HOME``, else ``~/.roboscope``."""

    value = os.environ.get("ROBOSCOPE_HOME", "").strip()
    return _absolute(value) if value else Path.home() / ".roboscope"


def benchmarks_dir() -> Path:
    return roboscope_home() / "benchmarks"


def registry_path() -> Path:
    return roboscope_home() / "runtimes.json"


def registered_runtimes() -> dict[str, str]:
    path = registry_path()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        raise UsageError(f"cannot read the runtime registry {path}: {exc}") from exc
    runtimes = value.get("runtimes") if isinstance(value, dict) else None
    if not isinstance(runtimes, dict):
        raise UsageError(f"the runtime registry {path} has no runtimes object")
    return {str(name): str(location) for name, location in runtimes.items()}


def register_runtime(benchmark: BenchmarkName, install_dir: Path) -> Path:
    path = registry_path()
    runtimes = registered_runtimes()
    runtimes[benchmark.value] = str(install_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{os.getpid()}")
    staging.write_text(
        json.dumps({"schema_version": 1, "runtimes": dict(sorted(runtimes.items()))}, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, path)
    return path


def manifest_in(location: Path) -> Path:
    """The manifest a ``--runtime`` value names: the file itself, or the one in that directory."""

    path = _absolute(location)
    if path.is_dir():
        path = path / MANIFEST_NAME
    if not path.is_file():
        raise UsageError(f"benchmark manifest not found: {path}")
    return path


def resolve_manifest(benchmark: BenchmarkName, given: Path | None) -> Path:
    """An explicit manifest or runtime directory, else the registered runtime, else the default home."""

    if given is not None:
        return manifest_in(given)
    registered = registered_runtimes().get(benchmark.value)
    if registered is not None and (benchmark not in BUILTIN_BENCHMARKS or Path(registered).is_dir()):
        return manifest_in(Path(registered))
    default = benchmarks_dir() / benchmark.value / MANIFEST_NAME
    if default.is_file():
        return default
    if benchmark in BUILTIN_BENCHMARKS:
        directory = shipped_benchmark_dir(benchmark, MANIFEST_NAME)
        if directory is not None:
            return directory / MANIFEST_NAME
    raise UsageError(
        f"no {benchmark.value} runtime is registered; build one with `{PROG} build {benchmark.value}` or "
        "give its runtime directory or benchmark-manifest.json"
    )


def manifest_defaults(manifest: Path) -> dict[str, Any]:
    """The ``defaults`` object of a manifest; empty when the runtime will refuse the file anyway."""

    try:
        defaults = json.loads(manifest.read_text(encoding="utf-8")).get("defaults")
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}
    return defaults if isinstance(defaults, dict) else {}


def default_output_dir(benchmark: BenchmarkName, label: str, now: datetime, root: Path) -> Path:
    """A new directory under ``root``: ``<benchmark>[-<label>]-<YYYYmmdd-HHMMSS>[-<n>]``."""

    stem = "-".join(item for item in (benchmark.value, label, now.strftime("%Y%m%d-%H%M%S")) if item)
    candidate = root / stem
    index = 1
    while candidate.exists():
        index += 1
        candidate = root / f"{stem}-{index}"
    return candidate


def shipped_benchmark_dir(benchmark: BenchmarkName, marker: str = "build-runtime.sh") -> Path | None:
    """The benchmark's directory shipped in the wheel, or a source checkout's own ``benchmarks/`` copy.

    ``marker`` is the file the directory must hold: the build script, or the manifest.
    """

    package = Path(__file__).resolve().parent
    for root in (package / "_benchmarks", package.parents[3] / "benchmarks"):
        if (root / benchmark.value / marker).is_file():
            return root / benchmark.value
    return None


def build_script(benchmark: BenchmarkName) -> Path:
    directory = shipped_benchmark_dir(benchmark)
    if directory is not None:
        return directory / "build-runtime.sh"
    raise UsageError(
        f"this roboscope-kit installation carries no build script for {benchmark.value}; reinstall it "
        f"from PyPI or build from a clone of {REPOSITORY_URL}"
    )


def shipped_suites(benchmark: BenchmarkName) -> tuple[str, ...]:
    directory = shipped_benchmark_dir(benchmark, MANIFEST_NAME)
    if directory is None:
        return ()
    try:
        manifest = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    return tuple(manifest.get("supported_suites", {}).get(benchmark.value, ()))


def validate_suite(benchmark: BenchmarkName, suite: str) -> None:
    """Refuse a suite the benchmark does not define, before any runtime is looked up."""

    if suite in shipped_suites(benchmark):
        return
    from roboscope_kit.runtime.benchmark.registry import benchmark_factory

    try:
        benchmark_factory(benchmark).validate_suite(suite)
    except ValueError as exc:
        suites = shipped_suites(benchmark)
        listed = f"; its suites are {', '.join(suites)}" if suites else ""
        raise UsageError(f"{benchmark.value} has no suite {suite!r}{listed}") from exc


# ---------------------------------------------------------------------------------------------------------
# Policy


_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def python_imports_kit(python: str, assignments: Sequence[str] = ()) -> bool:
    if _absolute(python) == _absolute(sys.executable) and not assignments:
        return True
    env = {**os.environ, **dict(item.split("=", 1) for item in assignments)}
    try:
        result = subprocess.run(
            [python, "-c", "import roboscope_kit"], capture_output=True, timeout=120, check=False, env=env,
        )
    except OSError as exc:
        raise UsageError(f"cannot run the Policy's Python {python}: {exc}") from exc
    return result.returncode == 0


def policy_configs_dir() -> Path:
    return roboscope_home() / "cache" / "policy-configs"


def mirrors_cache_dir() -> Path:
    return roboscope_home() / "cache" / "mirrors"


def policy_config_text(
    command: Sequence[str], cwd: Path, benchmark_config: dict[str, Any] | None = None,
) -> str:
    """The canonical JSON the runtime takes the Policy as: equal Policies give equal text."""

    value: dict[str, Any] = {
        "schema_version": POLICY_CONFIG_SCHEMA_VERSION, "command": list(command), "cwd": str(cwd),
    }
    if benchmark_config:
        value["benchmark_config"] = benchmark_config
    return json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"


def write_policy_config(text: str) -> Path:
    """Store the runtime's Policy file outside every output directory, named by its SHA-256."""

    directory = policy_configs_dir()
    path = directory / f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}.json"
    if not path.is_file() or path.read_text(encoding="utf-8") != text:
        directory.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(f".{path.name}.{os.getpid()}")
        staging.write_text(text, encoding="utf-8")
        os.replace(staging, path)
    return path


def split_policy(text: str) -> tuple[list[str], list[str]]:
    """``--policy`` as environment assignments and the command they precede.

    ``text`` is a Policy script or the command that starts the Policy, as typed in a terminal: optional
    ``NAME=VALUE`` assignments, then a program and its arguments. A ``.py`` script in the program's place runs
    with the Python that runs ``roboscope``.
    """

    if os.path.isfile(os.path.expanduser(text)):
        assignments, command = [], [text]
    else:
        try:
            words = shlex.split(text)
        except ValueError as exc:
            raise UsageError(f"--policy is not a command: {exc}") from exc
        if words and Path(words[0]).name == "env" and not "".join(words[1:2]).startswith("-"):
            words = words[1:]
        count = 0
        while count < len(words) and _ASSIGNMENT.match(words[count]):
            count += 1
        assignments, command = words[:count], words[count:]
    if not command:
        raise UsageError("--policy names no Policy; give a script or the command that starts it")
    program = os.path.expanduser(command[0])
    if Path(program).suffix.lower() == ".json":
        raise UsageError(f"--policy takes a Policy script or the command that starts it, not {program}")
    if Path(program).suffix == ".py":
        command = [sys.executable, program, *command[1:]]
    elif (found := shutil.which(program)) is None:
        raise UsageError(f"--policy: {program} was not found or is not executable")
    else:
        command = [found, *command[1:]]
    index = _script_index(command)
    if index is not None and command[index].endswith(".py"):
        script = _absolute(command[index])
        if not script.is_file():
            where = "" if command[index].startswith(("/", "~")) else f" in {Path.cwd()}"
            raise UsageError(f"--policy: {command[index]} was not found{where}")
        command[index] = str(script)
    return assignments, [str(_absolute(command[0])), *command[1:]]


def _is_python(program: str) -> bool:
    return Path(program).name.startswith("python")


def _script_index(command: Sequence[str]) -> int | None:
    """Where a Python command names its script; None for a module (``-m``), code (``-c``) or no Python."""

    index = 1
    while _is_python(command[0]) and index < len(command):
        word = command[index]
        if word == "--":
            return index + 1 if index + 1 < len(command) else None
        if not word.startswith("-"):
            return index
        if word == "-":
            return None
        index += 1
        if word.startswith("--"):
            index += word == "--check-hash-based-pycs"
            continue
        # A letter that takes a value ends the group: its value is the rest of the word, or the next word.
        letter = re.search("[cmWX]", word)
        if letter and letter.group() in "cm":
            return None
        if letter and letter.end() == len(word):
            index += 1
    return None


def policy_script(command: Sequence[str]) -> Path | None:
    """The Policy script a command names: a Python's script, else the program's first ``.py`` file."""

    if _is_python(command[0]):
        index = _script_index(command)
        words = [] if index is None else [command[index]]
    else:
        words = list(takewhile(lambda word: word not in ("-m", "-c"), command))
    return next((_absolute(word) for word in words if word.endswith(".py") and os.path.isfile(word)), None)


def benchmark_config_beside(command: Sequence[str], benchmark: BenchmarkName) -> dict[str, Any]:
    """What ``benchmark-config.json`` beside the Policy script declares for this benchmark."""

    script = policy_script(command)
    folders = [] if script is None else [script.parent, script.resolve().parent]
    path = next((found for folder in folders if (found := folder / "benchmark-config.json").is_file()), None)
    if path is None:
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UsageError(f"{path} is not readable JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise UsageError(f"{path} must hold one JSON object per benchmark")
    readers = sorted(item.value for item in CONFIGURED_BENCHMARKS)
    if unread := sorted(set(value) - set(readers)):
        raise UsageError(
            f"{path} names {', '.join(unread)}, but only {', '.join(readers)} reads settings from it"
        )
    config = value.get(benchmark.value)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise UsageError(f"{path}: {benchmark.value} must be a JSON object")
    print(f"roboscope eval: {benchmark.value} settings from {path}", file=sys.stderr)
    return {benchmark.value: config}


def policy_from_args(
    args: argparse.Namespace,
    benchmark: BenchmarkName,
    *,
    imports_kit: Callable[[str, Sequence[str]], bool] = python_imports_kit,
    kit_root: Callable[[], Path] | None = None,
) -> Path:
    """The file the runtime takes the Policy from, written from ``--policy``."""

    assignments, command = split_policy(args.policy)
    benchmark_config = benchmark_config_beside(command, benchmark)
    if _is_python(command[0]) and not imports_kit(command[0], assignments):
        # The Policy's interpreter lacks the kit: put this installation's kit on its path, the way
        # simulator Workers import it.
        if kit_root is None:
            from roboscope_kit.runtime.benchmark.kit_path import kit_import_root

            kit_root = kit_import_root
        given = [item.split("=", 1)[1] for item in assignments if item.startswith("PYTHONPATH=")]
        inherited = given[-1] if given else os.environ.get("PYTHONPATH", "")
        path = os.pathsep.join(item for item in (str(kit_root()), inherited) if item)
        others = [item for item in assignments if not item.startswith("PYTHONPATH=")]
        assignments = [f"PYTHONPATH={path}", *others]
    if assignments:
        command = ["/usr/bin/env", *assignments, *command]
    path = write_policy_config(policy_config_text(command, Path.cwd(), benchmark_config))
    try:
        load_policy_runtime_config(path)
    except ValueError as exc:
        raise UsageError(f"--policy: {exc}") from exc
    return path


# ---------------------------------------------------------------------------------------------------------
# eval


def eval_runtime_argv(
    args: argparse.Namespace, benchmark: BenchmarkName, suite: str, manifest: Path, output_dir: Path,
    policy_config: Path,
) -> list[str]:
    """The benchmark runtime's argument list for one suite of ``roboscope eval``."""

    argv = [
        "--benchmark", benchmark.value,
        "--suite", suite,
        "--benchmark-manifest", str(manifest),
        "--output-dir", str(output_dir),
    ]
    if args.checkpoint is not None:
        argv += ["--checkpoint-source", str(_absolute(args.checkpoint))]
    argv += ["--policy-config", str(policy_config)]
    for flag, value in (
        ("--episodes", args.episodes),
        ("--tasks", args.tasks),
        ("--eval-mode", args.eval_mode),
        ("--shard-index", args.shard_index),
        ("--shard-count", args.shard_count),
        ("--shard-episodes", args.shard_episodes),
        ("--autotune-strategy", args.autotune_strategy),
        ("--run-cache", args.run_cache),
        ("--concurrency", args.concurrency),
        ("--replicas", args.replicas),
        ("--videos", getattr(args, "videos", None)),
        ("--max-videos", getattr(args, "max_videos", None)),
        ("--repeats", getattr(args, "repeats", None)),
    ):
        if value is not None:
            argv += [flag, str(value)]
    for flag, enabled in (
        ("--quick-test", args.quick_test),
        ("--cuda-mps", args.cuda_mps),
        ("--profile", args.profile),
        ("--trace", getattr(args, "trace", False)),
    ):
        if enabled:
            argv.append(flag)
    return argv


@dataclass(frozen=True)
class Invocation:
    """What ``eval`` or ``check`` hands to the benchmark runtime."""

    argv: list[str]
    output_dir: Path
    manifest: Path | None = None


# What `roboscope eval BENCHMARK` runs where that is not every suite of the manifest: libero_90 is LIBERO's
# training suite, and target50 holds the tasks of RoboCasa365's other three suites.
DEFAULT_SUITES: dict[BenchmarkName, tuple[str, ...]] = {
    BenchmarkName.LIBERO: ("libero_spatial", "libero_object", "libero_goal", "libero_10"),
    BenchmarkName.ROBOCASA365: ("target50",),
}
# Benchmarks whose suites need different checkpoints or Policies, so none is a default.
SUITE_REQUIRED = frozenset({BenchmarkName.CALVIN, BenchmarkName.SIMPLER_ENV, BenchmarkName.MANISKILL})


def validate_suites(benchmark: BenchmarkName, suites: Sequence[str]) -> None:
    """Refuse unknown and repeated suites, naming all of them."""

    problems = []
    for suite in dict.fromkeys(suites):
        try:
            validate_suite(benchmark, suite)
        except UsageError as exc:
            problems.append(str(exc))
        if suites.count(suite) > 1:
            problems.append(f"suite {suite!r} is given more than once")
    if not suites and benchmark in SUITE_REQUIRED:
        problems.append(
            f"{benchmark.value} has no default suite; give one or more of "
            + ", ".join(shipped_suites(benchmark))
        )
    if problems:
        raise UsageError("; ".join(problems))


def default_suites(benchmark: BenchmarkName, manifest: Path) -> list[str]:
    suites = DEFAULT_SUITES.get(benchmark)
    if suites is None:
        try:
            value = json.loads(manifest.read_text(encoding="utf-8"))
            suites = value["supported_suites"][benchmark.value]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise UsageError(f"{manifest} does not list the suites of {benchmark.value}") from exc
    print(f"{PROG} eval {benchmark.value}: no suite given, running {' '.join(suites)}", file=sys.stderr)
    return list(suites)


@dataclass(frozen=True)
class EvalPlan:
    """The suites one ``roboscope eval`` runs, in order, and the directory that holds their results."""

    output_dir: Path
    runs: dict[str, Invocation]
    # With --resume: the suites whose runs are already complete, which this command skips.
    complete: tuple[str, ...] = ()
    resume: bool = False


def plan_evals(args: argparse.Namespace, now: datetime | None = None) -> EvalPlan:
    benchmark = BenchmarkName(args.benchmark)
    validate_suites(benchmark, args.suites)
    try:
        check_video_request(benchmark, getattr(args, "videos", None), getattr(args, "max_videos", None))
        check_trace_request(benchmark, bool(getattr(args, "trace", False)), getattr(args, "repeats", None))
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    if args.checkpoint is None and benchmark not in BUILTIN_BENCHMARKS:
        raise UsageError("give the checkpoint with --checkpoint PATH")
    policy = policy_from_args(args, benchmark)
    manifest = resolve_manifest(benchmark, args.runtime)
    if args.checkpoint is None:
        # A built-in benchmark's manifest names the checkpoint that ships beside it.
        shipped = manifest_defaults(manifest).get("default_checkpoint")
        if not shipped:
            raise UsageError("give the checkpoint with --checkpoint PATH")
        args = argparse.Namespace(**{**vars(args), "checkpoint": manifest.parent / str(shipped)})
    if getattr(args, "resume", False) and args.output_dir is None:
        raise UsageError("--resume needs --output-dir, the directory of the run to continue")
    suites = args.suites or default_suites(benchmark, manifest)
    label = suites[0] if len(suites) == 1 else ""
    if args.quick_test:
        label = f"{label}-quick" if label else "quick"
    root = (
        _absolute(args.output_dir) if args.output_dir is not None
        else default_output_dir(benchmark, label, now or datetime.now(), Path.cwd() / RUNS_DIR_NAME)
    )
    runs = {}
    complete = []
    for suite in suites:
        output_dir = root if len(suites) == 1 else root / suite
        argv = eval_runtime_argv(args, benchmark, suite, manifest, output_dir, policy)
        if getattr(args, "resume", False):
            # A suite with a run continues it; one that had not started yet starts.
            if len(suites) == 1 or has_run_state(output_dir):
                argv.append("--resume")
            if len(suites) > 1 and has_run_state(output_dir) and is_complete(output_dir):
                complete.append(suite)
        runs[suite] = Invocation(argv, output_dir, manifest)
    return EvalPlan(root, runs, tuple(complete), bool(getattr(args, "resume", False)))


def plan_eval(args: argparse.Namespace, now: datetime | None = None) -> Invocation:
    """The plan of a command that runs one suite."""

    (invocation,) = plan_evals(args, now).runs.values()
    return invocation


def eval_summary(
    benchmark: str, suite: str, output_dir: Path, exit_code: int, wall_s: float, *, reduced: bool = False,
) -> dict:
    """One suite's summary; ``reduced``: ``--tasks`` or ``--episodes`` was given."""

    summary: dict[str, Any] = {
        "command": "eval",
        "benchmark": benchmark,
        "suite": suite,
        "exit_code": exit_code,
        "output_dir": str(output_dir),
        "wall_s": round(wall_s, 1),
    }
    try:
        result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        result = None
    if exit_code != EXIT_OK:
        try:
            lines = (output_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
            summary["error"] = json.loads(lines[-1]).get("message") if lines else None
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
    if isinstance(result, dict):
        standard = result.get("result") or {}
        official = result.get("official_result")
        suite_rate = (
            float(official["suite_success_rate"])
            if benchmark == BenchmarkName.VLA_ARENA.value
            and isinstance(official, dict)
            and isinstance(official.get("suite_success_rate"), (int, float))
            and not isinstance(official.get("suite_success_rate"), bool)
            else None
        )
        summary.update({
            "episodes": standard.get("episodes"),
            "successes": standard.get("successes"),
            "success_rate": standard.get("success_rate"),
            **({"suite_success_rate": suite_rate} if suite_rate is not None else {}),
            **({"excluded_episodes": excluded} if (excluded := standard.get("excluded_episodes")) else {}),
            "evaluation_s": (result.get("phase_timings") or {}).get("evaluation_s"),
            "autotune": result.get("autotune"),
        })
        for field in ("success_evaluated_episodes", "return_evaluated_episodes"):
            if field in standard:
                summary[field] = standard[field]
        selection = result.get("selection") or {}
        if reduced and selection.get("partial"):
            summary["selection"] = selection
            if (shard := result.get("shard")) and "index" in shard:
                summary["shard"] = {"index": shard["index"], "count": shard["count"]}
            recovery = result.get("recovery") or {}
            if recovery.get("oom_events") or recovery.get("worker_failures"):
                summary["warning"] = (
                    "Workers failed or ran out of memory, so these results may be unreliable; run again with "
                    "a smaller --concurrency"
                )
    return summary


def format_episode_counts(summary: Mapping[str, Any]) -> str:
    """Report success over scored episodes and count return-only episodes separately."""
    rate = summary.get("success_rate")
    rate_text = f" ({rate:.1%})" if isinstance(rate, (int, float)) else ""
    returns = summary.get("return_evaluated_episodes", 0)
    if returns:
        noun = "episode" if returns == 1 else "episodes"
        return_text = f"{returns} return-only {noun} evaluated"
        scored = summary["success_evaluated_episodes"]
        if not scored:
            return return_text
        return f"{summary['successes']}/{scored} success-scored episodes succeeded{rate_text}; {return_text}"
    return f"{summary['successes']}/{summary['episodes']} episodes succeeded{rate_text}"


def excluded_text(summary: dict) -> str:
    """Episodes the benchmark's own evaluator did not count, which the success rate leaves out."""

    count = summary.get("excluded_episodes")
    return f", {count} excluded by the benchmark's evaluator" if count else ""


def format_eval_summary(summary: dict) -> str:
    target = f"{summary['benchmark']}/{summary['suite']}"
    if summary["exit_code"] == EXIT_OK and summary.get("episodes") is not None:
        evaluation_s = summary.get("evaluation_s")
        timing = f", evaluation {evaluation_s:.0f} s" if isinstance(evaluation_s, (int, float)) else ""
        selection = summary.get("selection")
        shard = summary.get("shard")
        partial = ""
        if shard:  # The selection is the whole workload, of which this run evaluated one shard.
            partial = (
                f" [shard index {shard['index']} of {shard['count']}, part of {selection['episodes']} "
                f"selected episodes, {selection['full_episodes']} in full]"
            )
        elif selection:
            partial = f" [partial: {selection['episodes']} of {selection['full_episodes']} episodes]"
        warning = f"\n{PROG} eval {target}: {summary['warning']}" if "warning" in summary else ""
        return (
            f"{PROG} eval {target}: {format_episode_counts(summary)}"
            f"{excluded_text(summary)}{partial}{timing}, wall {summary['wall_s']:.0f} s; results in "
            f"{summary['output_dir']}{warning}"
        )
    # The last line of a recorded error is the exception itself, after any Worker traceback.
    lines = [line.strip() for line in str(summary.get("error") or "").splitlines() if line.strip()]
    # ``package.module.SomeError: text`` reads better as ``SomeError: text``.
    cause = f" ({re.sub(r'^(?:[A-Za-z_][A-Za-z0-9_]*[.])+', '', lines[-1])})" if lines else ""
    if has_run_state(Path(summary["output_dir"])):
        hint = (
            f"to continue the run, give the same command with --resume --output-dir {summary['output_dir']}; "
            "to start over, run it with a new --output-dir (the default creates one)"
        )
    else:
        hint = "run the command again with a new --output-dir (the default creates one)"
    return (
        f"{PROG} eval {target}: failed with exit code {summary['exit_code']}{cause}; the traceback is in "
        f"{summary['output_dir']}/errors.jsonl. {hint[0].upper()}{hint[1:]}"
    )


def run_runtime(invocation: Invocation) -> int:
    """Run the benchmark runtime in this process and map its outcome to an exit code."""

    from roboscope_kit.runtime.benchmark import cli as runtime_cli

    try:
        return EXIT_OK if runtime_cli.main(invocation.argv) == 0 else EXIT_FAILED
    except SystemExit as exc:  # The runtime turns SIGTERM and SIGHUP into SystemExit(128 + N).
        return exc.code if isinstance(exc.code, int) else EXIT_FAILED
    except KeyboardInterrupt:
        return 128 + 2
    except Exception:
        # The runtime records the error with its traceback before it raises; the summary line names the
        # cause, so the terminal shows the traceback only when no record holds it.
        if not _traceback_recorded(invocation.output_dir):
            traceback.print_exc()
        return EXIT_FAILED


def _traceback_recorded(output_dir: Path) -> bool:
    try:
        lines = (output_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
        return bool(lines) and bool(json.loads(lines[-1]).get("traceback"))
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def require_nvidia_driver() -> None:
    """Explain a missing driver before the runtime would fail on ``nvidia-smi``."""

    if "CUDA_VISIBLE_DEVICES" not in os.environ and shutil.which("nvidia-smi") is None:
        raise UsageError("nvidia-smi was not found; evaluation needs an NVIDIA GPU with its driver installed")


def kit_version() -> str:
    try:
        return version("roboscope-kit")
    except PackageNotFoundError:
        return "unknown"


def gpu_names() -> list[str]:
    """The NVIDIA GPUs ``nvidia-smi`` lists, or none when it is missing or fails."""

    if shutil.which("nvidia-smi") is None:
        return []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def checkpoint_summary(checkpoint: Path) -> dict[str, Any]:
    """Whether the checkpoint exists, its file count and size, and a digest of its file names and sizes."""

    if not checkpoint.exists():
        return {"path": str(checkpoint), "exists": False}
    files = [checkpoint] if checkpoint.is_file() else sorted(p for p in checkpoint.rglob("*") if p.is_file())
    entries = [[str(p.relative_to(checkpoint)) if p != checkpoint else "", p.stat().st_size] for p in files]
    encoded = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return {
        "path": str(checkpoint),
        "exists": True,
        "files": len(entries),
        "bytes": sum(size for _, size in entries),
        "digest": hashlib.sha256(encoded).hexdigest(),
    }


def output_dir_in_use(output_dir: Path) -> bool:
    """Whether the runtime would refuse ``output_dir``: it holds anything but an error-only retry."""

    if not output_dir.is_dir():
        return output_dir.exists()
    return any(entry.name != "errors.jsonl" for entry in output_dir.iterdir())


def _flag_value(argv: Sequence[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _invocation_dry_run_report(
    benchmark: str, suite: str, invocation: Invocation, gpus: list[str],
) -> dict[str, Any]:
    argv = invocation.argv
    manifest = invocation.manifest
    checkpoint = Path(_flag_value(argv, "--checkpoint-source"))
    policy_config = Path(_flag_value(argv, "--policy-config"))
    policy_cwd = None
    try:
        loaded_policy = json.loads(policy_config.read_text(encoding="utf-8"))
        if isinstance(loaded_policy, dict):
            policy_cwd = loaded_policy.get("cwd")
    except (OSError, json.JSONDecodeError):
        pass
    return {
        "command": "eval",
        "dry_run": True,
        "benchmark": benchmark,
        "suite": suite,
        "kit_version": kit_version(),
        "python": str(_absolute(sys.executable)),
        "benchmark_manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "checkpoint": checkpoint_summary(checkpoint),
        "policy_config": str(policy_config),
        "policy_cwd": policy_cwd,
        "requires_gpu": bool(manifest_defaults(manifest).get("requires_gpu", True)),
        "output_dir": str(invocation.output_dir),
        "output_dir_in_use": output_dir_in_use(invocation.output_dir),
        "gpus": gpus,
        "runtime_argv": argv,
    }


def dry_run_report(args: argparse.Namespace, plan: EvalPlan) -> dict[str, Any]:
    """What ``eval`` would run here, with what a multi-host run compares across hosts."""

    if (args.concurrency is None) != (args.replicas is None):
        raise UsageError("--concurrency and --replicas must be given together")
    gpus = gpu_names()
    if len(plan.runs) == 1:
        ((suite, invocation),) = plan.runs.items()
        return _invocation_dry_run_report(args.benchmark, suite, invocation, gpus)
    runs = {
        suite: _invocation_dry_run_report(args.benchmark, suite, invocation, gpus)
        for suite, invocation in plan.runs.items()
    }
    return {
        "command": "eval",
        "dry_run": True,
        "benchmark": args.benchmark,
        "suites": list(plan.runs),
        "kit_version": kit_version(),
        "python": str(_absolute(sys.executable)),
        "output_dir": str(plan.output_dir),
        "requires_gpu": any(item["requires_gpu"] for item in runs.values()),
        "gpus": gpus,
        "runs": runs,
    }


def command_eval(args: argparse.Namespace) -> int:
    if args.hosts is not None:
        if getattr(args, "resume", False):
            raise UsageError(
                "--resume cannot be combined with --hosts; rerun the same --hosts command with the same "
                "--output-dir to follow or retry shards"
            )
        from roboscope_kit import hosts

        return hosts.run(args)
    if args.detach:
        raise UsageError("--detach needs --hosts")
    plan = plan_evals(args)
    if args.dry_run:
        print(json.dumps(dry_run_report(args, plan), sort_keys=True, indent=None if args.json else 2))
        return EXIT_OK
    if any(manifest_defaults(run.manifest).get("requires_gpu", True) for run in plan.runs.values()):
        require_nvidia_driver()
    prepare_default_runs_dir(args, "eval")
    if len(plan.runs) > 1:
        return run_suites(args, plan)
    ((suite, invocation),) = plan.runs.items()
    summary = run_suite(args, suite, invocation)
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    return summary["exit_code"]


def _eval_config_tags(args: argparse.Namespace) -> list[str]:
    tags: list[str] = []
    if getattr(args, "cuda_mps", False):
        tags.append("CUDA MPS")
    if getattr(args, "quick_test", False):
        tags.append("quick-test")
    if getattr(args, "resume", False):
        tags.append("resume")
    eval_mode = getattr(args, "eval_mode", None)
    if eval_mode:
        tags.append(str(eval_mode))
    return tags


def run_suite(
    args: argparse.Namespace,
    suite: str,
    invocation: Invocation,
    *,
    suite_position: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Evaluate one suite and print its summary line, unless the command prints JSON."""

    started = time.monotonic()
    with EvalProgressWatcher(
        args.benchmark,
        suite,
        invocation.output_dir,
        suite_position=suite_position,
        config_tags=_eval_config_tags(args),
        enabled=not bool(getattr(args, "json", False)),
    ) as watcher:
        exit_code = run_runtime(invocation)
        watcher.stop(ok=(exit_code == EXIT_OK))
    summary = eval_summary(
        args.benchmark, suite, invocation.output_dir, exit_code, time.monotonic() - started,
        reduced=args.tasks is not None or args.episodes is not None,
    )
    if not args.json:
        print(format_eval_summary(summary), file=sys.stderr if exit_code else sys.stdout, flush=True)
    return summary


def check_suites(plan: EvalPlan) -> list[str]:
    """Everything that would make the runtime refuse one of the suites, found before any of them runs."""

    from roboscope_kit.runtime.benchmark import cli as runtime_cli

    refused: dict[str, list[str]] = {}
    resuming = [suite for suite, invocation in plan.runs.items() if "--resume" in invocation.argv]
    for suite, invocation in plan.runs.items():
        if suite in resuming:
            problem = runtime_cli.check_resume_request(invocation.argv)
        else:
            problem = runtime_cli.check_request(invocation.argv)
        if problem is not None:
            refused.setdefault(problem, []).append(suite)
    problems = [f"{', '.join(suites)}: {problem}" for problem, suites in refused.items()]
    if plan.resume:
        if not resuming:
            problems.append(f"--resume: {plan.output_dir} holds no run to resume")
        elif len(plan.complete) == len(plan.runs):
            problems.append(f"--resume: every suite in {plan.output_dir} is already complete")
    elif plan.output_dir.exists() and (not plan.output_dir.is_dir() or any(plan.output_dir.iterdir())):
        problems.append(
            f"--output-dir {plan.output_dir} must be new or empty for several suites, or hold their "
            "interrupted run to continue with --resume"
        )
    return problems


def run_suites(args: argparse.Namespace, plan: EvalPlan) -> int:
    """Check every suite, then evaluate them in order; one that fails does not stop the next."""

    from roboscope_kit.runtime.benchmark import cli as runtime_cli

    started = time.monotonic()
    problems = check_suites(plan)
    if problems:
        for problem in problems:
            print(f"{PROG} eval {args.benchmark}: {problem}", file=sys.stderr)
        if args.json:
            print(json.dumps({
                "command": "eval", "benchmark": args.benchmark, "exit_code": EXIT_FAILED,
                "error": "\n".join(problems),
            }, sort_keys=True))
        return EXIT_FAILED
    summaries: list[dict[str, Any]] = []
    begun: list[str] = []
    exit_code = EXIT_OK
    try:
        # The runtime handles signals only while a suite runs; this also covers the time between suites.
        with runtime_cli.exit_on_termination():
            for suite, invocation in plan.runs.items():
                begun.append(suite)
                if suite in plan.complete:
                    summary = eval_summary(args.benchmark, suite, invocation.output_dir, EXIT_OK, 0.0)
                    summary["skipped"] = "complete"
                    if not args.json:
                        print(
                            f"{PROG} eval {args.benchmark}/{suite}: already complete, not evaluated again; "
                            f"results in {invocation.output_dir}",
                            flush=True,
                        )
                    summaries.append(summary)
                    continue
                summary = run_suite(
                    args, suite, invocation, suite_position=(len(begun), len(plan.runs)),
                )
                summaries.append(summary)
                if summary["exit_code"] > 128:
                    exit_code = summary["exit_code"]
                    break
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else EXIT_FAILED
    except KeyboardInterrupt:
        exit_code = 128 + 2
    failed = [summary["suite"] for summary in summaries if summary["exit_code"] != EXIT_OK]
    total = {
        "command": "eval",
        "benchmark": args.benchmark,
        "exit_code": exit_code or (EXIT_FAILED if failed else EXIT_OK),
        "output_dir": str(plan.output_dir),
        "wall_s": round(time.monotonic() - started, 1),
        "suites": summaries,
        "failed": failed,
        "not_run": list(plan.runs)[len(begun):],
        **total_counts(summaries),
    }
    if partial := [summary["suite"] for summary in summaries if "selection" in summary]:
        total["partial"] = partial
    if args.json:
        print(json.dumps(total, sort_keys=True))
    else:
        print(format_total(total, len(plan.runs)), file=sys.stderr if total["exit_code"] else sys.stdout)
    return total["exit_code"]


def total_counts(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pool success-scored episodes across finished suites, excluding return-only episodes."""

    finished = [item for item in summaries if item["exit_code"] == EXIT_OK and item.get("episodes")]
    episodes = sum(item["episodes"] for item in finished)
    successes = sum(item["successes"] or 0 for item in finished)
    scored = sum(item.get("success_evaluated_episodes", item["episodes"]) for item in finished)
    has_rate = scored and all(
        item.get("success_rate") is not None or item.get("success_evaluated_episodes") == 0
        for item in finished
    )
    excluded = sum(item.get("excluded_episodes", 0) for item in summaries if item["exit_code"] == EXIT_OK)
    suite_rates = [
        float(item["suite_success_rate"])
        for item in finished
        if isinstance(item.get("suite_success_rate"), (int, float))
    ]
    suite_macro = (
        sum(suite_rates) / len(suite_rates) if finished and len(suite_rates) == len(finished) else None
    )
    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": successes / scored if has_rate else None,
        **({"suite_macro_success_rate": suite_macro} if suite_macro is not None else {}),
        **({"excluded_episodes": excluded} if excluded else {}),
        **({
            "success_evaluated_episodes": scored,
            "return_evaluated_episodes": episodes - scored,
        } if any("return_evaluated_episodes" in item for item in finished) else {}),
    }


def format_total(total: dict[str, Any], count: int) -> str:
    done = len(total["suites"]) - len(total["failed"])
    macro = total.get("suite_macro_success_rate")
    kind = "shards of partial runs" if any("shard" in item for item in total["suites"]) else "partial"
    text = (
        f"{PROG} eval {total['benchmark']}: {done} of {count} suites finished, "
        f"{format_episode_counts(total)}"
        + (f", suite macro {macro:.1%}" if isinstance(macro, (int, float)) else "")
        + excluded_text(total)
        + (f" [{kind}: {', '.join(total['partial'])}]" if "partial" in total else "")
        + f", wall {total['wall_s']:.0f} s; results in {total['output_dir']}"
    )
    for name, suites in (("failed", total["failed"]), ("not run", total["not_run"])):
        if suites:
            text += f"; {name}: {', '.join(suites)}"
    return text


# ---------------------------------------------------------------------------------------------------------
# replay


@dataclass(frozen=True)
class ReplayPlan:
    """Validated inputs for one ``roboscope replay`` diagnostic run."""

    benchmark: BenchmarkName
    suite: str
    manifest_path: Path
    manifest: Any
    replay_manifest: Any
    output_dir: Path
    no_render: bool
    concurrency: int
    replicas: int
    policy: Any | None
    policy_config_path: Path | None
    checkpoint: Path | None
    action_representation: str
    settle_steps: int | None
    max_steps: int | None
    video_mode: str
    max_videos: int | None
    trace: bool


def plan_replay(args: argparse.Namespace, now: datetime | None = None) -> ReplayPlan:
    from roboscope_kit.runtime.benchmark.manifest import load_benchmark_manifest
    from roboscope_kit.runtime.benchmarks.libero.factory import LIBERO_TASK_COUNTS
    from roboscope_kit.runtime.benchmarks.libero.replay import (
        LIBERO_ACTION_REPRESENTATIONS,
        load_replay_manifest,
    )

    benchmark = BenchmarkName(args.benchmark)
    if benchmark not in REPLAY_BENCHMARKS:
        supported = ", ".join(item.value for item in REPLAY_BENCHMARKS)
        raise UsageError(f"replay is not supported for {benchmark.value}; supported: {supported}")
    validate_suite(benchmark, args.suite)
    if args.concurrency < 1:
        raise UsageError("--concurrency must be positive")
    if args.replicas is not None and args.replicas < 1:
        raise UsageError("--replicas must be positive")
    if args.replicas is not None and args.policy is None:
        raise UsageError("--replicas requires --policy and --checkpoint")
    if (args.policy is None) != (args.checkpoint is None):
        raise UsageError("--policy and --checkpoint must be given together")
    if args.settle_steps is not None and args.settle_steps < 0:
        raise UsageError("--settle-steps cannot be negative")
    if args.max_steps is not None and args.max_steps < 1:
        raise UsageError("--max-steps must be positive")
    if args.action_representation not in LIBERO_ACTION_REPRESENTATIONS:
        supported_actions = ", ".join(LIBERO_ACTION_REPRESENTATIONS)
        raise UsageError(
            f"--action-representation must be one of {supported_actions}; got {args.action_representation!r}"
        )
    try:
        check_video_request(benchmark, args.videos, args.max_videos)
    except ValueError as exc:
        raise UsageError(str(exc)) from exc
    video_mode = args.videos or "none"
    if args.no_render and args.policy is not None:
        raise UsageError("--no-render cannot be combined with --policy")
    if args.no_render and video_mode != "none":
        raise UsageError("--no-render cannot be combined with --videos")

    manifest_path = resolve_manifest(benchmark, args.runtime)
    try:
        manifest = load_benchmark_manifest(manifest_path)
        manifest.validate_request(benchmark, args.suite)
        replay_manifest = load_replay_manifest(
            args.replay_manifest,
            num_tasks=LIBERO_TASK_COUNTS[args.suite],
            verify_digests=True,
        )
    except (ValueError, OSError) as exc:
        raise UsageError(str(exc)) from exc

    if replay_manifest.requires_policy and args.policy is None:
        raise UsageError(
            "replay manifest contains items without action_tape; supply --policy and --checkpoint"
        )

    policy_config_path: Path | None = None
    policy = None
    checkpoint: Path | None = None
    if args.policy is not None:
        checkpoint = _absolute(args.checkpoint)
        if not checkpoint.exists():
            raise UsageError(f"checkpoint path does not exist: {checkpoint}")
        policy_config_path = policy_from_args(args, benchmark)
        try:
            policy = load_policy_runtime_config(policy_config_path)
        except ValueError as exc:
            raise UsageError(f"--policy: {exc}") from exc

    output_dir = (
        _absolute(args.output_dir)
        if args.output_dir is not None
        else default_output_dir(
            benchmark, f"{args.suite}-replay", now or datetime.now(), Path.cwd() / RUNS_DIR_NAME
        )
    )
    return ReplayPlan(
        benchmark=benchmark,
        suite=args.suite,
        manifest_path=manifest_path,
        manifest=manifest,
        replay_manifest=replay_manifest,
        output_dir=output_dir,
        no_render=bool(args.no_render),
        concurrency=int(args.concurrency),
        replicas=int(args.replicas) if args.replicas is not None else (1 if policy is not None else 0),
        policy=policy,
        policy_config_path=policy_config_path,
        checkpoint=checkpoint,
        action_representation=args.action_representation,
        settle_steps=args.settle_steps,
        max_steps=args.max_steps,
        video_mode=video_mode,
        max_videos=args.max_videos,
        trace=bool(args.trace),
    )


def replay_dry_run_report(plan: ReplayPlan) -> dict[str, Any]:
    needs_gpu = (
        not plan.no_render
        and bool(plan.manifest.defaults.get("requires_gpu", True))
        and str(plan.manifest.defaults.get("render_backend", "egl")) != "osmesa"
    )
    report: dict[str, Any] = {
        "command": "replay",
        "diagnostic": True,
        "official": False,
        "dry_run": True,
        "benchmark": plan.benchmark.value,
        "suite": plan.suite,
        "kit_version": kit_version(),
        "python": str(_absolute(sys.executable)),
        "benchmark_manifest": str(plan.manifest_path),
        "manifest_sha256": hashlib.sha256(plan.manifest_path.read_bytes()).hexdigest(),
        "replay_manifest": str(plan.replay_manifest.path),
        "replay_manifest_sha256": plan.replay_manifest.sha256,
        "items": len(plan.replay_manifest.items),
        "requires_policy": plan.replay_manifest.requires_policy,
        "no_render": plan.no_render,
        "requires_gpu": needs_gpu,
        "concurrency": plan.concurrency,
        "replicas": plan.replicas,
        "output_dir": str(plan.output_dir),
        "output_dir_in_use": output_dir_in_use(plan.output_dir),
        "gpus": [] if plan.no_render else gpu_names(),
    }
    if plan.checkpoint is not None:
        report["checkpoint"] = checkpoint_summary(plan.checkpoint)
    if plan.policy_config_path is not None:
        report["policy_config"] = str(plan.policy_config_path)
    return report


def command_replay(args: argparse.Namespace) -> int:
    from roboscope_kit.runtime.benchmark import cli as runtime_cli
    from roboscope_kit.runtime.benchmark.adapters import CPU_DEVICE
    from roboscope_kit.runtime.benchmarks.libero.replay import run_libero_replay

    plan = plan_replay(args)
    if args.dry_run:
        print(json.dumps(replay_dry_run_report(plan), sort_keys=True, indent=None if args.json else 2))
        return EXIT_OK

    needs_gpu = (
        not plan.no_render
        and bool(plan.manifest.defaults.get("requires_gpu", True))
        and str(plan.manifest.defaults.get("render_backend", "egl")) != "osmesa"
    )
    if needs_gpu:
        require_nvidia_driver()
        gpu_devices = runtime_cli.detect_gpu_devices()
        if not gpu_devices:
            raise UsageError("rendered LIBERO replay requires at least one visible GPU")
    elif plan.no_render:
        gpu_devices = (CPU_DEVICE,)
    else:
        gpu_devices = runtime_cli.detect_gpu_devices() or (CPU_DEVICE,)

    prepare_default_runs_dir(args, "replay")
    started = time.monotonic()
    exit_code = EXIT_OK
    result: dict[str, Any] | None = None
    error_message: str | None = None
    try:
        with runtime_cli.exit_on_termination():
            result = run_libero_replay(
                manifest=plan.manifest,
                replay_manifest=plan.replay_manifest,
                suite=plan.suite,
                output_dir=plan.output_dir,
                no_render=plan.no_render,
                concurrency=plan.concurrency,
                replicas=max(1, plan.replicas),
                policy=plan.policy,
                checkpoint_path=plan.checkpoint,
                action_representation=plan.action_representation,
                settle_steps=plan.settle_steps,
                max_steps=plan.max_steps,
                video_mode=plan.video_mode,
                max_videos=plan.max_videos,
                trace=plan.trace,
                gpu_devices=gpu_devices,
            )
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else EXIT_FAILED
    except KeyboardInterrupt:
        exit_code = 128 + 2
    except Exception as exc:
        exit_code = EXIT_FAILED
        error_message = " ".join(str(exc).splitlines())
        print(f"{PROG} replay {plan.benchmark.value}/{plan.suite}: failed: {error_message}", file=sys.stderr)

    wall_s = round(time.monotonic() - started, 1)
    summary: dict[str, Any] = {
        "command": "replay",
        "diagnostic": True,
        "official": False,
        "benchmark": plan.benchmark.value,
        "suite": plan.suite,
        "exit_code": exit_code,
        "output_dir": str(plan.output_dir),
        "wall_s": wall_s,
    }
    if error_message is not None:
        summary["error"] = error_message
    if isinstance(result, dict):
        standard = result.get("result") or {}
        summary.update(
            {
                "episodes": standard.get("episodes"),
                "successes": standard.get("successes"),
                "success_rate": standard.get("success_rate"),
                "replay_s": (result.get("phase_timings") or {}).get("replay_s"),
                "no_render": plan.no_render,
            }
        )
    if args.json:
        print(json.dumps(summary, sort_keys=True))
    elif exit_code == EXIT_OK and summary.get("episodes") is not None:
        rate = summary.get("success_rate")
        rate_text = f" ({rate:.1%})" if isinstance(rate, (int, float)) else ""
        render_tag = ", no-render" if plan.no_render else ""
        print(
            f"{PROG} replay {plan.benchmark.value}/{plan.suite}: "
            f"{summary['successes']}/{summary['episodes']} episodes succeeded{rate_text} "
            f"[diagnostic{render_tag}; excluded from official aggregation], "
            f"wall {wall_s:.1f} s; results in {plan.output_dir}",
            flush=True,
        )
    return exit_code


# ---------------------------------------------------------------------------------------------------------
# merge


def plan_merge(args: argparse.Namespace, now: datetime | None = None) -> Invocation:
    """The shard merge's argument list for ``roboscope merge``."""

    benchmark = BenchmarkName(args.benchmark)
    validate_suite(benchmark, args.suite)
    manifest = resolve_manifest(benchmark, args.runtime)
    output_dir = (
        _absolute(args.output_dir) if args.output_dir is not None
        else default_output_dir(
            benchmark, f"{args.suite}-merged", now or datetime.now(), Path.cwd() / RUNS_DIR_NAME,
        )
    )
    argv = ["--benchmark", benchmark.value, "--suite", args.suite]
    if args.episodes is not None:
        argv += ["--episodes", str(args.episodes)]
    if args.tasks is not None:
        argv += ["--tasks", args.tasks]
    argv += ["--benchmark-manifest", str(manifest)]
    for shard_dir in args.shard_dir:
        argv += ["--shard-dir", str(_absolute(shard_dir))]
    argv += ["--output-dir", str(output_dir)]
    return Invocation(argv, output_dir)


def command_merge(args: argparse.Namespace) -> int:
    from roboscope_kit.runtime.benchmark import shard_merge

    invocation = plan_merge(args)
    prepare_default_runs_dir(args, "merge")
    exit_code = EXIT_OK if shard_merge.main(invocation.argv) == 0 else EXIT_FAILED
    if exit_code == EXIT_OK:
        result = invocation.output_dir / "result.json"
        print(f"{PROG} merge {args.benchmark}/{args.suite}: merged into {result}")
    return exit_code


# ---------------------------------------------------------------------------------------------------------
# check


def plan_check(args: argparse.Namespace, now: datetime | None = None) -> Invocation:
    benchmark = BenchmarkName(args.benchmark)
    manifest = resolve_manifest(benchmark, args.runtime)
    output_dir = (
        _absolute(args.output_dir) if args.output_dir is not None
        else default_output_dir(benchmark, "self-test", now or datetime.now(), Path.cwd() / RUNS_DIR_NAME)
    )
    argv = [
        "--benchmark", benchmark.value, "--self-test",
        "--benchmark-manifest", str(manifest), "--output-dir", str(output_dir),
    ]
    return Invocation(argv, output_dir, manifest)


def command_check(args: argparse.Namespace) -> int:
    invocation = plan_check(args)
    prepare_default_runs_dir(args, "check")
    # The runtime is often found through the registry, so say which one was checked.
    runtime = invocation.manifest.parent
    exit_code = run_runtime(invocation)
    if exit_code == EXIT_OK:
        print(
            f"{PROG} check {args.benchmark}: runtime {runtime} passed; report in "
            f"{invocation.output_dir / 'self-test.json'}"
        )
    else:
        print(
            f"{PROG} check {args.benchmark}: runtime {runtime} failed with exit code {exit_code}; the "
            f"traceback is in {invocation.output_dir / 'errors.jsonl'}",
            file=sys.stderr,
        )
    return exit_code


# ---------------------------------------------------------------------------------------------------------
# build


def install_dir_for(benchmark: BenchmarkName, given: Path | None) -> Path:
    return _absolute(given) if given is not None else benchmarks_dir() / benchmark.value


def unsupported_build_message(benchmark: BenchmarkName, install_dir: str) -> str:
    return (
        f"`{PROG} build` does not build {benchmark.value} yet. Build it from a clone:\n"
        f"  git clone {REPOSITORY_URL}\n"
        f"  KIT_PYTHON={sys.executable} bash RoboScope-Kit/benchmarks/{benchmark.value}/build-runtime.sh "
        f"{install_dir}"
    )


RELOCATE_HINT_HEADER = (
    "To continue on a larger disk, move the directory there and link it back, then run the build again:"
)


def relocate_hint(benchmark: BenchmarkName, install_dir: Path) -> str:
    """How to continue a build on another disk without downloading again what ``install_dir`` holds."""

    return (
        f"{RELOCATE_HINT_HEADER}\n"
        f"  mv {install_dir} <dir-on-larger-disk>\n"
        f"  ln -s <dir-on-larger-disk> {install_dir}\n"
        f"  {PROG} build {benchmark.value} {install_dir}"
    )


def check_disk(benchmark: BenchmarkName, install_dir: Path, required_gb: int) -> None:
    """Refuse a first build where the install directory's file system lacks ``required_gb`` free."""

    if (install_dir / MANIFEST_NAME).is_file():
        return  # Rebuilding an existing runtime reuses most of what it downloaded.
    probe = install_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < required_gb * 10**9:
        raise UsageError(
            f"{probe} has {free / 10**9:.1f} GB free; building this runtime needs about {required_gb} GB. "
            f"Nothing was downloaded. Build on a larger disk with `{PROG} build {benchmark.value} <dir>`, or "
            "set ROBOSCOPE_HOME to a directory there to build every runtime under it"
            + (f".\n{relocate_hint(benchmark, install_dir)}" if install_dir.exists() else "")
        )


def ensure_gitignore(directory: Path, text: str, command: str) -> None:
    """Write a ``*`` ``.gitignore`` in ``directory`` so what it holds inside a Git tree stays untracked.

    Existing ``.gitignore`` files and Git repository roots (directories holding ``.git``) are untouched.
    """

    if not directory.is_dir() or (directory / ".git").exists():
        return
    gitignore = directory / ".gitignore"
    if gitignore.exists() or gitignore.is_symlink():
        return
    try:
        gitignore.write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"{PROG} {command}: could not write {gitignore}: {exc}", file=sys.stderr)


def prepare_default_runs_dir(args: argparse.Namespace, command: str) -> None:
    """Create ``./roboscope-runs`` with a ``*`` ``.gitignore`` when the command writes its results there."""

    if args.output_dir is not None:
        return
    runs = Path.cwd() / RUNS_DIR_NAME
    try:
        runs.mkdir(parents=True, exist_ok=True)
    except OSError:
        return  # The runtime names the output directory it cannot create.
    ensure_gitignore(runs, RUNS_GITIGNORE_TEXT, command)


def build_builtin(benchmark: BenchmarkName, given: Path | None) -> int:
    """Install a built-in benchmark's runtime: copy what the package ships and register the directory.

    The simulator is in the package, so the runtime is the manifest and the files beside it: the reference
    checkpoint and an example Policy to run and edit. ``eval`` and ``check`` also run without this step, from
    the package's own copy.
    """

    install_dir = install_dir_for(benchmark, given)
    source = shipped_benchmark_dir(benchmark, MANIFEST_NAME)
    if source is None:
        raise UsageError(
            f"this roboscope-kit installation carries no {benchmark.value} benchmark; reinstall it"
        )
    print(f"{PROG} build {benchmark.value}: copying {source} to {install_dir}", file=sys.stderr)
    # A rebuild keeps an example Policy that is already there: the user may have edited it.
    kept = {policy.name for policy in install_dir.glob("*_policy.py")}
    shutil.copytree(
        source, install_dir, dirs_exist_ok=True,
        ignore=lambda directory, names: kept & set(names) if Path(directory) == source else (),
    )
    ensure_gitignore(install_dir, RUNTIME_GITIGNORE_TEXT, "build")
    registry = register_runtime(benchmark, install_dir)
    print(f"{PROG} build {benchmark.value}: built {install_dir}; registered in {registry}")
    for policy in sorted(install_dir.glob("*_policy.py")):
        suites = " ".join(shipped_suites(benchmark))
        command = f"{PROG} eval {benchmark.value} {suites} --policy {policy}"
        print(f"{PROG} build {benchmark.value}: try `{command}`")
    return EXIT_OK


def registered_runtime_environment() -> dict[str, str]:
    """``ROBOSCOPE_RUNTIME_<BENCHMARK>`` for each registered runtime that is still there.

    A build script reads these to take what another benchmark's runtime already holds, as RoboInF takes the
    RoboTwin assets, instead of downloading it again.
    """

    return {
        f"ROBOSCOPE_RUNTIME_{name.upper()}": directory
        for name, directory in registered_runtimes().items()
        if (Path(directory) / MANIFEST_NAME).is_file()
    }


def _check_build_host(benchmark: BenchmarkName) -> None:
    """Stop before prompting for licenses when the host cannot install ``benchmark``."""

    if benchmark is not BenchmarkName.ROBODOJO or sys.platform != "linux":
        return
    try:
        libc = os.confstr("CS_GNU_LIBC_VERSION") or ""
    except (AttributeError, OSError, ValueError):
        libc = ""
    match = re.match(r"^glibc (\d+)\.(\d+)", libc)
    if match is None or (int(match.group(1)), int(match.group(2))) < (2, 35):
        raise UsageError(
            f"RoboDojo needs glibc 2.35 or newer for Isaac Sim 5.1 (Ubuntu 22.04 or later); "
            f"this system has {libc or 'no glibc'}. Nothing was downloaded."
        )


def prompt_licenses(
    benchmark: BenchmarkName,
    pending: Sequence[Any],
    install_dir: Path,
    *,
    explicit_dir: bool = True,
) -> None:
    """Ask interactively for ``pending`` licenses, or explain non-interactive acceptance."""

    if not pending:
        return
    if sys.stdin is None or not sys.stdin.isatty():
        guidance = how_to_accept(
            pending,
            f"{PROG} build {benchmark.value}",
            install_dir if explicit_dir else None,
            interactive_hint=True,
            accepted_file=install_dir / ACCEPTED_NAME,
        )
        raise UsageError(
            f"building {benchmark.value} requires accepting third-party license terms, and stdin is not an "
            f"interactive terminal so it cannot prompt for confirmation. Nothing was downloaded.\n{guidance}"
        )
    print(f"{PROG} build {benchmark.value}: read these license terms before building:\n{describe(pending)}",
          file=sys.stderr)
    print("Accept these terms? [y/N]: ", end="", file=sys.stderr, flush=True)
    if sys.stdin.readline().strip().lower() not in {"y", "yes"}:
        raise UsageError("the license terms were not accepted. Nothing was downloaded.")


def confirm_licenses(
    benchmark: BenchmarkName, install_dir: Path, accepted: bool, *, explicit_dir: bool = True,
) -> None:
    """Refuse to build until the benchmark's licenses are accepted, asking on a terminal."""

    pending = [] if accepted else pending_licenses(benchmark, install_dir)
    prompt_licenses(benchmark, pending, install_dir, explicit_dir=explicit_dir)


def command_build(args: argparse.Namespace, run: Callable[..., Any] = subprocess.run) -> int:
    jobs = getattr(args, "jobs", None)
    if jobs is not None and not (1 <= jobs <= 16):
        raise UsageError("--jobs must be between 1 and 16")
    if args.hosts is not None:
        from roboscope_kit import build_hosts

        return build_hosts.run(args)
    for flag, given in (("--env", args.env), ("--detach", args.detach)):
        if given:
            raise UsageError(f"{flag} needs --hosts")
    benchmark = BenchmarkName(args.benchmark)
    if benchmark in BUILTIN_BENCHMARKS:
        install_dir = install_dir_for(benchmark, args.install_dir)
        source = shipped_benchmark_dir(benchmark, MANIFEST_NAME)
        if source is None:
            raise UsageError(
                f"this roboscope-kit installation carries no {benchmark.value} benchmark; reinstall it"
            )
        if args.dry_run:
            report = {
                "command": "build", "dry_run": True, "benchmark": benchmark.value,
                "kit_version": kit_version(), "python": str(_absolute(sys.executable)), "script": None,
                "install_dir": str(install_dir), "built": (install_dir / MANIFEST_NAME).is_file(),
                "licenses_accepted": True,
            }
            print(json.dumps(report, sort_keys=True, indent=None if args.json else 2))
            return EXIT_OK
        return build_builtin(benchmark, args.install_dir)
    if benchmark not in BUILDABLE_BENCHMARKS:
        given = str(install_dir_for(benchmark, args.install_dir)) if args.install_dir else "<install-dir>"
        raise UsageError(unsupported_build_message(benchmark, given))
    install_dir = install_dir_for(benchmark, args.install_dir)
    script = build_script(benchmark)
    check_disk(benchmark, install_dir, BUILDABLE_BENCHMARKS[benchmark])
    _check_build_host(benchmark)
    if args.dry_run:
        accepted = bool(args.accept_licenses) or not pending_licenses(benchmark, install_dir)
        report = {
            "command": "build", "dry_run": True, "benchmark": benchmark.value, "kit_version": kit_version(),
            "python": str(_absolute(sys.executable)), "script": str(script), "install_dir": str(install_dir),
            "built": (install_dir / MANIFEST_NAME).is_file(), "licenses_accepted": accepted,
        }
        print(json.dumps(report, sort_keys=True, indent=None if args.json else 2))
        return EXIT_OK
    confirm_licenses(benchmark, install_dir, args.accept_licenses, explicit_dir=args.install_dir is not None)
    options = [ACCEPT_OPTION] if benchmark in BENCHMARK_LICENSES else []
    env = {
        **registered_runtime_environment(), **os.environ, **accept_environment(benchmark),
        "KIT_PYTHON": os.environ.get("KIT_PYTHON") or str(_absolute(sys.executable)),
    }
    if jobs is not None:
        env[JOBS_ENV] = str(jobs)
        env[CONNECTIONS_ENV] = str(jobs)
    verbose = bool(getattr(args, "verbose", False))
    use_rich = run is subprocess.run and is_rich_tty(verbose=verbose)
    mirrors_summary: str | None = None
    if not getattr(args, "no_mirror", False):
        selection = configure_build_mirrors(benchmark, env, cache_dir=mirrors_cache_dir())
        if selection.env_updates:
            env = {**env, **selection.env_updates}
        if selection.selected:
            mirrors_summary = ", ".join(f"{ch}={lbl}" for ch, lbl in selection.selected.items())
        if not use_rich and (notice := selection.format_notice(benchmark)):
            print(notice, file=sys.stderr, flush=True)
    log_path: Path | None = None
    error_tail: list[str] = []
    if use_rich:
        try:
            returncode, log_path, error_tail = run_build_command(
                ["bash", str(script), *options, str(install_dir)],
                env=env,
                benchmark=benchmark.value,
                install_dir=install_dir,
                mirrors_summary=mirrors_summary,
                concurrency_summary=f"{jobs} streams" if jobs is not None else None,
                verbose=verbose,
            )
        finally:
            ensure_gitignore(install_dir, RUNTIME_GITIGNORE_TEXT, "build")
    else:
        print(f"{PROG} build {benchmark.value}: running {script} {install_dir}", file=sys.stderr)
        try:
            result = run(["bash", str(script), *options, str(install_dir)], env=env, check=False)
            returncode = result.returncode
        finally:
            ensure_gitignore(install_dir, RUNTIME_GITIGNORE_TEXT, "build")
    if returncode != 0:
        if use_rich and error_tail:
            print(f"{PROG} build {benchmark.value}: last build output:", file=sys.stderr)
            for line in error_tail[-12:]:
                print(f"  | {line}", file=sys.stderr)
            if log_path is not None:
                print(f"  full build log: {log_path}", file=sys.stderr)
        print(
            f"{PROG} build {benchmark.value}: the build script exited with {returncode}. Run the same "
            f"command again to continue: {install_dir} keeps the finished steps and downloads."
            + (f"\n{relocate_hint(benchmark, install_dir)}" if install_dir.exists() else ""),
            file=sys.stderr,
        )
        return EXIT_FAILED
    registry = register_runtime(benchmark, install_dir)
    print(f"{PROG} build {benchmark.value}: built {install_dir}; registered in {registry}")
    return EXIT_OK


# ---------------------------------------------------------------------------------------------------------
# Parser


class _AutotuneAction(argparse.Action):
    """Select K/g autotuning and clear any earlier --concurrency/--replicas."""

    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str,
        default: Any = False,
        help: str | None = None,
    ) -> None:
        super().__init__(option_strings, dest, nargs=0, default=default, help=help)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, True)
        namespace.concurrency = None
        namespace.replicas = None


def _benchmark_argument(parser: argparse.ArgumentParser, help_text: str, names: Sequence[str] = ()) -> None:
    choices = tuple(names) or tuple(item.value for item in BenchmarkName)
    parser.add_argument(
        "benchmark", choices=choices, metavar="BENCHMARK", help=f"{help_text}: {', '.join(choices)}",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(
        prog=PROG,
        description="Evaluate a Policy on RoboScope simulation benchmarks.",
        epilog=f"Documentation: {REPOSITORY_URL}/blob/main/packages/roboscope-kit/README.md",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    evaluate = commands.add_parser(
        "eval", help="evaluate a Policy on a benchmark's suites",
        description="Evaluate a Policy on one or more suites of a benchmark, one after another. For each, "
        "the runtime starts the Policy, drives the simulators, tunes concurrency and scores the results.",
    )
    _benchmark_argument(evaluate, "benchmark to evaluate")
    evaluate.add_argument(
        "suites", nargs="*", metavar="SUITE",
        help="suites to evaluate (default: the benchmark's suites; "
        f"{', '.join(sorted(SUITE_REQUIRED))} have no default)",
    )
    evaluate.add_argument(
        "--policy", required=True, metavar="COMMAND",
        help="Policy script, run with this Python; or the quoted command that starts the Policy, as typed in "
        "a terminal: 'NAME=VALUE /path/to/python policy.py --option'. It starts in the current directory",
    )
    evaluate.add_argument(
        "--checkpoint", type=Path, metavar="PATH",
        help="local checkpoint file or directory, passed to Policy.load(); required, except that toy "
        "defaults to the reference controller it ships",
    )
    evaluate.add_argument(
        "--runtime", type=Path, metavar="DIR",
        help="the benchmark's runtime directory, or its benchmark-manifest.json "
        "(default: the runtime `roboscope build` registered, then $ROBOSCOPE_HOME/benchmarks/<benchmark>)",
    )
    evaluate.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="new or empty run directory (default: ./roboscope-runs/<benchmark>-<suite>-<time>); "
        "with several suites, each has its own directory <suite> in it",
    )
    evaluate.add_argument(
        "--resume", action="store_true",
        help="continue the interrupted run in --output-dir with the run's own command: keep its completed "
        "episodes and evaluate the rest; with several suites, skip those already complete",
    )
    evaluate.add_argument(
        "--tasks", metavar="TASK[,TASK...]",
        help="evaluate only these tasks of every suite (default: all); LIBERO benchmarks take task ids",
    )
    evaluate.add_argument(
        "--episodes", type=int, metavar="N",
        help="evaluate the first N episodes of every task (CALVIN: the first N sequences; SimplerEnv: of "
        "every variant; default: all)",
    )
    evaluate.add_argument(
        "--quick-test", action="store_true",
        help="run a short real evaluation with one Worker and one Server",
    )
    evaluate.add_argument(
        "--videos", choices=VIDEO_MODES, help="episodes that keep a video in <output-dir>/videos/: none "
        "(default), all, failures or successes; a quick test records only when given; LIBERO, RoboTwin and "
        "RoboCasa benchmarks",
    )
    evaluate.add_argument(
        "--max-videos", type=int, metavar="N", help="keep at most N videos across the run; needs --videos",
    )
    evaluate.add_argument(
        "--trace",
        action="store_true",
        help="[experimental] record per-step privileged simulator state in <output-dir>/trace/ for failure "
        "attribution; LIBERO only",
    )
    evaluate.add_argument(
        "--repeats",
        type=int,
        metavar="N",
        help="[experimental] run each episode N times from the same initial state to measure stability "
        "(diagnostic, not an official score); LIBERO only",
    )
    evaluate.add_argument(
        "--eval-mode", choices=EVAL_MODES,
        help="strict (default, protocol-faithful) or fast (opt-in throughput optimizations)",
    )
    evaluate.add_argument(
        "--concurrency", type=int, metavar="K", help="evaluate with K Workers instead of autotuning; "
        "requires --replicas",
    )
    evaluate.add_argument(
        "--replicas", type=int, metavar="G", help="evaluate with G Policy replicas instead of autotuning; "
        "requires --concurrency",
    )
    evaluate.add_argument(
        "--autotune", action=_AutotuneAction, help="autotune K/g (default); clears any earlier "
        "--concurrency and --replicas",
    )
    evaluate.add_argument(
        "--autotune-strategy", metavar="STRATEGY", help="K/g autotune strategy overriding the manifest's",
    )
    evaluate.add_argument(
        "--run-cache", choices=CACHE_MODES, help="use (default), refresh or off: reuse this host's earlier "
        "K/g search and task times",
    )
    evaluate.add_argument(
        "--cuda-mps", action="store_true",
        help="run Policy replicas, and the simulators of benchmarks that support it (RoboDojo), "
        "under CUDA MPS",
    )
    evaluate.add_argument(
        "--profile", action="store_true", help="capture each Worker's first episode with Nsight Systems; "
        "needs --quick-test or --concurrency and --replicas",
    )
    evaluate.add_argument(
        "--shard-index", type=int, metavar="INDEX", help="run only shard INDEX of a cross-instance run",
    )
    evaluate.add_argument(
        "--shard-count", type=int, metavar="COUNT", help="total shard count (default: from the workload)",
    )
    evaluate.add_argument(
        "--shard-episodes", type=int, metavar="EPISODES", help="episode budget per derived shard",
    )
    evaluate.add_argument(
        "--hosts", metavar="HOSTS", help="run one shard on each of these comma-separated registered hosts or "
        "SSH destinations and merge them; paths name files on the hosts (see `roboscope hosts`)",
    )
    evaluate.add_argument(
        "--detach", action="store_true", help="with --hosts: start the shards and return; run the same "
        "command with the same --output-dir to follow and merge them",
    )
    evaluate.add_argument(
        "--dry-run", action="store_true", help="check the arguments and print what would run, as JSON, "
        "without running it; with --hosts, check every host",
    )
    evaluate.add_argument("--json", action="store_true", help="print the final summary as one JSON line")
    evaluate.set_defaults(handler=command_eval)

    replay = commands.add_parser(
        "replay",
        help="run opt-in diagnostic replay from supplied initial states and/or action tapes",
        description="Run diagnostic replay items (custom initial states, settle/horizon overrides, "
        "Policy-free action tapes, optional --no-render headless physics). Output records are marked "
        "diagnostic and excluded from official benchmark aggregation and shard merging.",
    )
    _benchmark_argument(
        replay,
        "benchmark to replay",
        names=tuple(item.value for item in REPLAY_BENCHMARKS),
    )
    replay.add_argument("suite", metavar="SUITE", help="benchmark suite to replay")
    replay.add_argument(
        "--replay-manifest",
        type=Path,
        required=True,
        metavar="FILE",
        help="JSON replay manifest listing diagnostic items (init_state, action_tape, settle_steps, "
        "max_steps) with SHA-256 digests",
    )
    replay.add_argument(
        "--runtime",
        type=Path,
        metavar="DIR",
        help="the benchmark's runtime directory, or its benchmark-manifest.json "
        "(default: the runtime `roboscope build` registered, then $ROBOSCOPE_HOME/benchmarks/<benchmark>)",
    )
    replay.add_argument(
        "--output-dir",
        type=Path,
        metavar="DIR",
        help="new or empty directory for diagnostic replay artifacts "
        "(default: ./roboscope-runs/<benchmark>-<suite>-replay-<time>)",
    )
    replay.add_argument(
        "--no-render",
        action="store_true",
        help="run headless without camera rendering (action-tape replay only; requires no GPU)",
    )
    replay.add_argument(
        "--concurrency",
        type=int,
        default=1,
        metavar="K",
        help="number of replay Worker processes (default: 1)",
    )
    replay.add_argument(
        "--policy",
        metavar="COMMAND",
        help="optional Policy command when replaying items without an action_tape; requires --checkpoint",
    )
    replay.add_argument(
        "--checkpoint",
        type=Path,
        metavar="PATH",
        help="local checkpoint file or directory for --policy",
    )
    replay.add_argument(
        "--replicas",
        type=int,
        metavar="G",
        help="number of Policy replicas when --policy is given (default: 1)",
    )
    replay.add_argument(
        "--action-representation",
        default="libero.delta-eef-v1",
        metavar="REPR",
        help="native LIBERO action representation for action tapes (default: libero.delta-eef-v1)",
    )
    replay.add_argument(
        "--settle-steps",
        type=int,
        metavar="N",
        help="default dummy settle steps when an item omits settle_steps (default: manifest value, 10)",
    )
    replay.add_argument(
        "--max-steps",
        type=int,
        metavar="N",
        help="default per-episode step horizon when an item omits max_steps (default: suite horizon)",
    )
    replay.add_argument(
        "--videos",
        choices=VIDEO_MODES,
        help="episodes that keep a video in <output-dir>/videos/: none (default), all, failures or "
        "successes (cannot be combined with --no-render)",
    )
    replay.add_argument(
        "--max-videos",
        type=int,
        metavar="N",
        help="keep at most N videos across replay Workers; needs --videos",
    )
    replay.add_argument(
        "--trace",
        action="store_true",
        help="record per-step privileged simulator state in <output-dir>/trace/",
    )
    replay.add_argument(
        "--dry-run",
        action="store_true",
        help="validate the replay manifest, SHA-256 digests and arguments and print JSON without running",
    )
    replay.add_argument("--json", action="store_true", help="print the final summary as one JSON line")
    replay.set_defaults(handler=command_replay)

    check = commands.add_parser(
        "check", help="check a built benchmark runtime without loading a Policy",
        description="Run the benchmark's runtime checks (its self-test) without loading a Policy.",
    )
    _benchmark_argument(check, "benchmark to check")
    check.add_argument(
        "runtime", type=Path, nargs="?", metavar="RUNTIME",
        help="runtime directory or its benchmark-manifest.json (default: the registered runtime, then "
        "$ROBOSCOPE_HOME/benchmarks/<benchmark>)",
    )
    check.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="new or empty directory for the report (default: ./roboscope-runs/<benchmark>-self-test-<time>)",
    )
    check.set_defaults(handler=command_check)

    build = commands.add_parser(
        "build", help="build a benchmark's pinned simulator runtime",
        description="Build a benchmark's pinned simulator runtime with the build script shipped in this "
        "package, then register where it is installed. Supported: "
        + ", ".join(item.value for item in (*BUILDABLE_BENCHMARKS, *sorted(BUILTIN_BENCHMARKS))) + ".",
    )
    _benchmark_argument(build, "benchmark to build")
    build.add_argument(
        "install_dir", type=Path, nargs="?", metavar="INSTALL_DIR",
        help="directory to build into (default: $ROBOSCOPE_HOME/benchmarks/<benchmark>, with ROBOSCOPE_HOME "
        "defaulting to ~/.roboscope)",
    )
    build.add_argument(
        ACCEPT_OPTION, action="store_true",
        help="accept the license terms the benchmark's simulator is under, without asking: "
        + "; ".join(
            f"{item.value}: {', '.join(f'{terms.name}, {terms.url}' for terms in licenses)}"
            for item, licenses in BENCHMARK_LICENSES.items()
        ),
    )
    build.add_argument(
        "--hosts", metavar="HOSTS", help="build on each of these comma-separated registered hosts or SSH "
        "destinations; INSTALL_DIR names a directory on each host (see `roboscope hosts`)",
    )
    build.add_argument(
        "--env", action="append", default=[], metavar="[HOST:]NAME=VALUE",
        help="with --hosts: an environment variable for the build on every host, or HOST:NAME=VALUE for "
        "one host in --hosts (overrides global variables); repeat for more",
    )
    build.add_argument(
        "--detach", action="store_true", help="with --hosts: start the builds and return; run the same "
        "command to follow them",
    )
    build.add_argument(
        "--dry-run", action="store_true", help="check the arguments and the disk and print what would be "
        "built; with --hosts, check every host",
    )
    build.add_argument(
        "--json", action="store_true", help="with --hosts or --dry-run: print the result as one JSON line",
    )
    build.add_argument(
        "--no-mirror", action="store_true",
        help="use upstream download endpoints without probing or switching to mirrors",
    )
    build.add_argument(
        "-j", "--jobs", type=int, default=None, metavar="N",
        help="concurrent download streams and parallel file fetches (1–16, default 8 streams)",
    )
    build.add_argument(
        "-v", "--verbose", action="store_true",
        help="stream raw build script output directly instead of the live progress dashboard",
    )
    build.set_defaults(handler=command_build)

    merge = commands.add_parser(
        "merge", help="merge the shards of a cross-instance evaluation",
        description="Check that the shard runs of one evaluation cover its workload exactly once and merge "
        "their records into one result.json.",
    )
    _benchmark_argument(merge, "benchmark the shards evaluated")
    merge.add_argument("suite", metavar="SUITE", help="suite the shards evaluated")
    merge.add_argument(
        "--shard-dir", type=Path, action="append", required=True, metavar="DIR",
        help="output directory of one shard run; repeat for every shard",
    )
    merge.add_argument(
        "--runtime", type=Path, metavar="DIR",
        help="runtime directory the shards used, or its benchmark-manifest.json (default: the runtime "
        "`roboscope build` registered, then $ROBOSCOPE_HOME/benchmarks/<benchmark>)",
    )
    merge.add_argument(
        "--output-dir", type=Path, metavar="DIR",
        help="new or empty directory for the merged result.json "
        "(default: ./roboscope-runs/<benchmark>-<suite>-merged-<time>)",
    )
    merge.add_argument(
        "--episodes", type=int, metavar="N", help="episode count the shard runs used, if not the default",
    )
    merge.add_argument(
        "--tasks", metavar="TASK[,TASK...]", help="tasks the shard runs selected, if not all",
    )
    merge.set_defaults(handler=command_merge)

    hosts = commands.add_parser(
        "hosts", help="register the SSH hosts `eval --hosts` runs shards on",
        description="List the registered hosts with their kit version, GPUs, runtimes and free space; add or "
        "remove one. `roboscope eval ... --hosts a,b` runs one shard on each.",
    )
    hosts.add_argument("--json", action="store_true", help="print JSON")
    host_actions = hosts.add_subparsers(dest="hosts_action", metavar="ACTION")
    add = host_actions.add_parser(
        "add", help="set up key login to a host, check it and register it",
        description="Set up SSH key login to DESTINATION (asking its password once if needed), check the kit "
        "there and register it as NAME.",
    )
    add.add_argument("name", metavar="NAME", help="name to give the host in --hosts")
    add.add_argument(
        "destination", metavar="DESTINATION",
        help="SSH destination: an ~/.ssh/config host, user@host or ssh://user@host:port",
    )
    add.add_argument(
        "--roboscope", metavar="COMMAND",
        help="the roboscope command on the host, used as it is (default: roboscope on its PATH if it is this "
        "machine's version, else an installation of this version that `hosts add` makes)",
    )
    add.add_argument(
        "--no-install", action="store_true", help="do not install roboscope-kit on the host",
    )
    add.add_argument(
        "--wheel", type=Path, metavar="FILE", help="install this roboscope-kit wheel from this machine "
        "instead of this machine's version from the package index",
    )
    add.add_argument(
        "--index-url", metavar="URL", help="package index for the installation (default: the host's own)",
    )
    add.add_argument(
        "--env", action="append", default=[], metavar="NAME=VALUE",
        help="environment variable for the kit installation on the host, such as a proxy or mirror (e.g. "
        "https_proxy= to disable a host proxy); repeat for more",
    )
    add.add_argument(
        "--dir", default="roboscope-runs", metavar="DIR",
        help="directory on the host for shard runs; relative to its home (default: roboscope-runs)",
    )
    add.add_argument("--json", action="store_true", help="print JSON")
    remove = host_actions.add_parser("remove", help="remove a registered host")
    remove.add_argument("name", metavar="NAME", help="registered host name")
    probe = host_actions.add_parser(
        "probe", help="describe this machine as a host, as JSON",
        description="Print this machine's kit version, Python, GPUs, CPU quota, built runtimes and free "
        "space; `hosts add` and `hosts` run it on each host.",
    )
    probe.add_argument(
        "--dir", metavar="DIR", help="directory whose free space to report (default: roboscope-runs)",
    )
    probe.add_argument("--json", action="store_true", help="print one JSON line")
    hosts.set_defaults(handler=_command_hosts)
    return parser


def _command_hosts(args: argparse.Namespace) -> int:
    from roboscope_kit import hosts

    return hosts.command_hosts(args)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in arguments
    command = next((item for item in arguments if not item.startswith("-")), None)
    try:
        args = build_parser().parse_args(arguments)
    except _ParseError as exc:
        hints = [
            f"{option} was removed: {replacement}" for option, replacement in REMOVED_OPTIONS.items()
            if command in ("eval", "merge")
            and any(item == option or item.startswith(f"{option}=") for item in arguments)
        ]
        message = "; ".join([str(exc), *hints])
        exc.parser.print_usage(sys.stderr)
        print(f"{exc.parser.prog}: error: {message}", file=sys.stderr)
        return _usage_failure(command, message, as_json)
    args.argv = arguments
    try:
        return args.handler(args)
    except UsageError as exc:
        print(f"{PROG} {args.command}: error: {exc}", file=sys.stderr)
        return _usage_failure(args.command, str(exc), as_json)


def _usage_failure(command: str | None, message: str, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"command": command, "exit_code": EXIT_USAGE, "error": message}, sort_keys=True))
    return EXIT_USAGE


__all__ = ["main"]
