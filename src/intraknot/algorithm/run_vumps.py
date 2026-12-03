# Copyright (C) 2026 Changkai Zhang.
#
# This file is part of IntraKnot.
#
# IntraKnot is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
#
# IntraKnot is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with IntraKnot. If not, see <https://www.gnu.org/licenses/>.


"""IntraKnot-aware VUMPS runner.

This script is a standalone entry point executed by Slurm from within a run
directory. It reads `config.toml`, builds an infinite Hamiltonian through
Alice, runs VUMPS, and writes its outputs to `main/` (the convergence
history and the checkpoints shared by every attempt) and to a fresh
attempt directory (logs and the status of that attempt).

Usage
-----
    uv run run_vumps.py --run-dir /path/to/runs/my_run

The script resolves the next attempt automatically by inspecting
`main/attempts/` and incrementing the highest existing index.

VUMPS optimizes one unit cell of an infinite MPS. `geometry.lx` is the
number of sites in that cell, which Alice exposes as `geo.L`. `bcx` must
be `"IBC"`, so that the bond leaving the last site enters the next copy
of the cell. The energy Alice reports is an energy per site. `info.json`
records it as both `energy` and `energy_per_site`, and records the total
over the cell as `energy_unit_cell`.

Initialization
--------------
`alice.init_imps` builds a fresh cell. `[algorithm] init` selects how,
once it has been established that no live checkpoint is waiting:

    [algorithm]
    engine    = "vumps"
    init      = "product"  # "product" (default), "random", "resume", or "ckpt"
    init_bond = 16         # width of init="random"; ignored for "product"
    max_bond  = 64
    seed      = 42
    dtype     = "float64"  # or "complex128", for a chiral seed

- `init = "product"` builds a deterministic cell of width 1. It belongs
  with `scheme = "2s"` or `"1sp"`, both of which can grow the bond.
  `scheme = "1s"` cannot leave width 1, and that combination is rejected.
- `init = "random"` builds a random cell of width `init_bond`, or of width
  `max_bond` when `init_bond` is omitted.
- `init = "ckpt"` loads the iMPS from `init_ckpt`, which defaults to
  `initial.ckpt` in the run directory, and begins a new iteration count
  from that state. A finite MPS checkpoint is rejected.
- A `main/vumps.ckpt` left by an attempt that was killed mid-run is loaded
  before `init` is consulted. The remaining iteration budget is `n_iters`
  minus the count stored in that file.
- `init = "resume"` loads `main/artifacts/state.ckpt` after a previous
  attempt returned without converging, and the budget is reduced in the
  same way. A converged archive is left in place. If no archive can be
  used, the attempt warns and builds a random cell instead.

`init_config` (or a list under the key `config`) is forwarded to
`init_imps` as the per-site sector pattern. Omit it to let Alice pick a
charge-neutral pattern.

Checkpointing
-------------
`checkpoint_dir` and `artifacts_dir` both lie under `main/` and are shared
by every attempt, the same arrangement DMRG uses. Two state files are
involved:

- `main/vumps.ckpt`, written by Alice after every iteration and removed on
  any clean return from `vumps.run`.
- `main/artifacts/state.ckpt`, the final `Summary`, written on that same
  clean return.

The iteration count stored in either file is the number of iterations
performed by the `vumps.run` call that wrote it. On resumption that count
is subtracted from `n_iters`.

Outputs
-------
Written to `main/` (shared across every attempt of this run):

vumps.ckpt
    Live per-iteration checkpoint. Removed by Alice on a clean return.
artifacts/state.ckpt
    Final `Summary` archived by Alice on a clean return, converged or not.
conv.csv
    Per-iteration diagnostics appended across attempts: iteration,
    energy_per_site, delta_energy, gradient, discarded_weight, converged.
    Iteration numbers are offset by the count stored in the checkpoint this
    attempt resumed from.
.vumps.lock
    Exclusive lock held for the duration of the attempt and removed when
    the attempt returns, including when it exits on a failure. A second
    launch that finds the lock held exits without writing status. On a
    filesystem that cannot lock, the attempt proceeds and a warning is
    logged.

Written under the attempt directory (`main/attempts/attempt_NN/`):

alice.log, iknot.log
    Alice's log, and the combined IntraKnot plus Alice log.
info.json
    Scalars as of this attempt: algorithm, alice_version, system_size (the
    cell), energy, energy_per_site, energy_unit_cell, converged, n_iters
    (checkpoint count plus this attempt), attempt_n_iters, max_bond_dim,
    bond_dims, gradient, discarded_weight.
status.json
    AttemptStatus record written by IntraKnot.

Real-world settings
-------------------
`env_window` must be at least 2. `davidson_tol` must stay below `grad_tol`,
since the gradient cannot fall below the tolerance of the eigensolver.
`max_bond` is required: without a cap the bond grows until the node runs
out of memory. `env_cache_dir` accepts a literal path, or `false` to keep
the environment in memory. A value containing `$` is rejected, because
Alice does not expand shell variables and a path such as `$SLURM_TMPDIR`
would be created verbatim. A relative path is resolved against the run
directory.

Under Slurm, `SLURM_CPUS_PER_TASK` is applied to OpenMP and to PyTorch
before the numerical libraries are imported. OpenBLAS is pinned to a
single thread, so that its pool does not compete with PyTorch's.
"""

from __future__ import annotations

import os


def _pin_blas_threads() -> None:
    """Size BLAS thread pools from the Slurm allocation.

    Called before NumPy, PyTorch, or Alice are imported. OpenBLAS and
    PyTorch otherwise each start a pool on every core, and on a full node
    the extra stacks are enough to push a wide environment over the
    memory limit. OpenBLAS is pinned to one thread; PyTorch receives the
    allocation through `OMP_NUM_THREADS` and, after import, through
    `torch.set_num_threads`.
    """
    raw = os.environ.get("SLURM_CPUS_PER_TASK")
    if not raw:
        return
    cpus = int(raw)
    if cpus < 1:
        raise ValueError(f"SLURM_CPUS_PER_TASK must be positive, got {raw!r}")
    os.environ["OMP_NUM_THREADS"] = str(cpus)
    os.environ["MKL_NUM_THREADS"] = str(cpus)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = str(min(cpus, 64))


_pin_blas_threads()

import argparse
import csv
import datetime
import fcntl
import json
import logging
import math
import socket
import sys
import tomllib
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

_slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
if _slurm_cpus:
    torch.set_num_threads(int(_slurm_cpus))

import alice
from alice import build_ihamiltonian, build_interaction, iMPS, init_imps, vumps
from nicole import load_space

# IntraKnot status helpers — imported from the installed package when run via
# `uv run`, or resolved by climbing the directory tree for direct invocation.
try:
    from intraknot.status import (
        AttemptStatus,
        FailureReason,
        MainStatus,
        RunState,
        classify_runtime_failure,
        runtime_failure_log,
        write_status,
    )
except ImportError:
    # Fallback: add src/ of the project root so the runner works when invoked
    # directly without `uv run` / an installed editable package.
    _here = Path(__file__).resolve()
    # Climb from  <project>/campaigns/<id>/algorithm/  or
    #             <project>/runs/<id>/algorithm/
    # to find src/intraknot/.
    for _parent in _here.parents:
        _candidate = _parent / "src" / "intraknot"
        if _candidate.is_dir():
            sys.path.insert(0, str(_parent / "src"))
            break
    from intraknot.status import (  # type: ignore[no-redef]
        AttemptStatus,
        FailureReason,
        MainStatus,
        RunState,
        classify_runtime_failure,
        runtime_failure_log,
        write_status,
    )


logger = logging.getLogger(__name__)

#: `[algorithm]` keys this runner reads and Alice's `Options` does not.
_RUNNER_KEYS = frozenset({
    "engine",
    "init",
    "init_bond",
    "init_ckpt",
    "init_config",
    "config",
    "seed",
    "dtype",
})

_INIT_STRATEGIES = frozenset({"product", "random", "resume", "ckpt"})

_DTYPES = {
    "float64": torch.float64,
    "complex128": torch.complex128,
}


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

class _ShortLevelFormatter(logging.Formatter):
    """Formatter that abbreviates WARNING to WARN so the bracketed level tag
    is always exactly 6 characters (`[WARN ]`, `[INFO ]`, …) rather than
    overflowing to `[WARNING]`.
    """

    _ABBREV: Dict[str, str] = {"WARNING": "WARN"}

    def format(self, record: logging.LogRecord) -> str:
        original = record.levelname
        record.levelname = self._ABBREV.get(original, original)
        formatted = super().format(record)
        record.levelname = original
        return formatted


class _NonFiniteValue(RuntimeError):
    """Raised when VUMPS returns a NaN or infinite scalar."""


class _EngineMismatch(ValueError):
    """Raised when `config.toml` selects an engine other than VUMPS."""


class _CheckpointMissing(FileNotFoundError):
    """Raised when this attempt was told to load a checkpoint that is absent.

    Raised for `init = "resume"` with nothing saved, and for `init = "ckpt"`
    whose file is not there. Running the same attempt again fails the same
    way, so the status is `invalid`.
    """


class _CheckpointIncompatible(ValueError):
    """Raised when a saved state cannot be continued under the current config.

    The file is unreadable, the state is a finite MPS or the wrong cell, the
    bond is wider than `max_bond`, or `config.toml` has changed since the
    checkpoint was written.
    """


# ---------------------------------------------------------------------------
# Attempt directory resolution
# ---------------------------------------------------------------------------

def _resolve_attempt_dir(run_dir: Path) -> Tuple[Path, str]:
    """Return the path and name of the next attempt directory.

    Creates `main/attempts/` if absent. The next attempt index is one more
    than the highest existing `attempt_NN` directory. Names that do not parse
    as an integer suffix (e.g. `attempt_backup`) are ignored so they cannot
    abort attempt numbering.

    Parameters
    ----------
    run_dir:
        Root of the run directory.

    Returns
    -------
    attempt_dir, attempt_name
        Absolute path and bare name (e.g. `"attempt_02"`).
    """
    attempts_root = run_dir / "main" / "attempts"
    attempts_root.mkdir(parents=True, exist_ok=True)

    indices = []
    for path in attempts_root.iterdir():
        if path.is_dir() and path.name.startswith("attempt_"):
            try:
                indices.append(int(path.name.removeprefix("attempt_")))
            except ValueError:
                continue
    name = f"attempt_{max(indices, default=0) + 1:02d}"
    return attempts_root / name, name


def _update_current(run_dir: Path, attempt_name: str) -> None:
    """Point `main/current` at the given attempt.

    Tries a symlink first. Falls back to `main/current.txt` on a filesystem
    that cannot create one. The checkpoint itself stays at `main/vumps.ckpt`;
    this link only names the attempt that is running.

    Parameters
    ----------
    run_dir:
        Root of the run directory.
    attempt_name:
        Bare attempt name, e.g. `"attempt_02"`.
    """
    current = run_dir / "main" / "current"
    target = Path("attempts") / attempt_name
    try:
        if current.is_symlink() or current.exists():
            current.unlink()
        current.symlink_to(target)
    except (OSError, NotImplementedError):
        (run_dir / "main" / "current.txt").write_text(attempt_name + "\n")


# ---------------------------------------------------------------------------
# Small parsers
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Write `payload` as JSON, replacing `path` only after the write finishes.

    Parameters
    ----------
    path:
        Destination path.
    payload:
        JSON-compatible mapping. Non-finite floats raise `ValueError`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _require_positive_int(name: str, value: object, *, minimum: int = 1) -> int:
    """Return `value` when it is an int at least `minimum`.

    Parameters
    ----------
    name:
        `[algorithm]` key, used in the error message.
    value:
        Parsed TOML value.
    minimum:
        Smallest accepted integer.

    Returns
    -------
    int
        `value`.

    Raises
    ------
    ValueError
        If `value` is not an int, or is below `minimum`. Booleans are
        rejected: they are a subclass of int and are not a count.
    """
    if type(value) is not int or value < minimum:
        raise ValueError(
            f"algorithm.{name} must be an integer >= {minimum}, got {value!r}"
        )
    return value


def _require_finite(name: str, value: object, *, positive: bool) -> float:
    """Return `value` as a finite float.

    Parameters
    ----------
    name:
        `[algorithm]` key, used in the error message.
    value:
        Parsed TOML value.
    positive:
        When `True`, zero is rejected as well as negatives.

    Returns
    -------
    float
        `value` converted to float.

    Raises
    ------
    ValueError
        If `value` is not a finite number in the accepted range.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"algorithm.{name} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0 or (positive and number == 0):
        kind = "finite and positive" if positive else "finite and non-negative"
        raise ValueError(f"algorithm.{name} must be {kind}, got {value!r}")
    return number


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def _validate_config(cfg_algo: Dict[str, Any]) -> None:
    """Reject orchestration settings this runner cannot carry out.

    `[algorithm] engine` decides which runner the submit script invokes, so
    a mismatch here means the wrong runner was dispatched. Unknown keys are
    rejected as well: `Options.from_toml` drops them silently, and a misspelled
    tolerance would otherwise run for days at Alice's default.

    Parameters
    ----------
    cfg_algo:
        `config["algorithm"]` dict.

    Raises
    ------
    _EngineMismatch
        If `engine` is set to anything other than `"vumps"`.
    ValueError
        If a key, `init`, `dtype`, or `seed` is not usable.
    """
    engine = str(cfg_algo.get("engine", "vumps")).lower()
    if engine != "vumps":
        raise _EngineMismatch(
            f"run_vumps.py requires algorithm.engine='vumps', got {engine!r}"
        )

    known = {item.name for item in fields(vumps.Options)}
    unknown = sorted(set(cfg_algo) - known - _RUNNER_KEYS)
    if unknown:
        names = ", ".join(unknown)
        raise ValueError(f"unknown algorithm settings: {names}")

    init = cfg_algo.get("init", "product")
    if init not in _INIT_STRATEGIES:
        raise ValueError(
            "algorithm.init must be 'product', 'random', 'resume', or 'ckpt', "
            f"got {init!r}"
        )

    dtype = cfg_algo.get("dtype", "float64")
    if dtype not in _DTYPES:
        raise ValueError(
            "algorithm.dtype must be 'float64' or 'complex128', "
            f"got {dtype!r}"
        )

    if "seed" in cfg_algo and type(cfg_algo["seed"]) is not int:
        raise ValueError(
            f"algorithm.seed must be an integer, got {cfg_algo['seed']!r}"
        )

    raw_config = cfg_algo.get("init_config", None)
    if raw_config is None and isinstance(cfg_algo.get("config"), list):
        raw_config = cfg_algo["config"]
    if raw_config is not None:
        if (
            not isinstance(raw_config, list)
            or any(type(item) is not int or item < 0 for item in raw_config)
        ):
            raise ValueError(
                "algorithm.init_config must be a list of non-negative "
                f"sector indices, got {raw_config!r}"
            )


def _validate_options(opts: vumps.Options) -> None:
    """Reject option values Alice would only fail on deep into the run.

    Parameters
    ----------
    opts:
        VUMPS options parsed from the `[algorithm]` section.

    Raises
    ------
    ValueError
        If a budget, tolerance, or bond cap is outside the range the
        algorithm can run with.
    """
    if opts.scheme not in {"1s", "2s", "1sp"}:
        raise ValueError(
            f"algorithm.scheme must be '1s', '2s', or '1sp', got {opts.scheme!r}"
        )
    _require_positive_int("n_iters", opts.n_iters)
    _require_positive_int("max_bond", opts.max_bond)
    _require_positive_int("davidson_max_iter", opts.davidson_max_iter)
    _require_positive_int("davidson_max_subspace", opts.davidson_max_subspace)
    _require_positive_int("gauge_maxiter", opts.gauge_maxiter)
    _require_positive_int("env_maxiter", opts.env_maxiter)
    _require_positive_int("env_window", opts.env_window, minimum=2)
    _require_positive_int("expand_k", opts.expand_k)
    if opts.expand_alpha is not None:
        _require_positive_int("expand_alpha", opts.expand_alpha)

    _require_finite("trunc_thresh", opts.trunc_thresh, positive=False)
    davidson_tol = _require_finite("davidson_tol", opts.davidson_tol, positive=True)
    grad_tol = _require_finite("grad_tol", opts.grad_tol, positive=True)
    _require_finite("gauge_tol", opts.gauge_tol, positive=True)
    _require_finite("env_tol", opts.env_tol, positive=True)
    if davidson_tol >= grad_tol:
        raise ValueError(
            "algorithm.davidson_tol must be smaller than algorithm.grad_tol; "
            f"got davidson_tol={davidson_tol!r}, grad_tol={grad_tol!r}. "
            "The gradient cannot fall below the eigensolver tolerance"
        )


def _apply_env_cache(opts: vumps.Options, run_dir: Path) -> None:
    """Normalize `env_cache_dir` and reject an unexpanded shell path.

    TOML has no null. `false` and `""` both mean "keep the blocks in
    memory". A relative path is anchored at the run directory so the cache
    does not follow the process's working directory. `$` is rejected because
    Alice treats the string as a literal directory name.

    Parameters
    ----------
    opts:
        Options about to be passed to `vumps.run`. Updated in place.
    run_dir:
        Root of the run directory.

    Raises
    ------
    ValueError
        If `env_cache_dir` is not a boolean, an empty string, or a path.
    """
    cache = opts.env_cache_dir
    if cache is False or cache == "":
        opts.env_cache_dir = None
        return
    if cache is None:
        return
    if not isinstance(cache, str) or "$" in cache:
        raise ValueError(
            "algorithm.env_cache_dir must be false or a literal path, "
            f"got {cache!r}"
        )
    path = Path(cache)
    if not path.is_absolute():
        path = run_dir / path
    opts.env_cache_dir = str(path)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

_SERIES: Tuple[str, ...] = ("energies", "gradients", "discarded_weights")


def _history_of(summary: vumps.Summary, *, from_disk: bool) -> Dict[str, List[float]]:
    """Copy the diagnostic series off `summary` and check they line up.

    Parameters
    ----------
    summary:
        A `vumps.Summary` just returned by `vumps.run`, or loaded from disk.
    from_disk:
        When `True`, a length mismatch is a bad checkpoint. When `False`,
        it means this call returned an inconsistent summary.

    Returns
    -------
    dict
        `energies`, `gradients`, and `discarded_weights`, each a list of
        floats of length `summary.n_iters`.

    Raises
    ------
    _CheckpointIncompatible
        If a loaded summary's series lengths disagree with `n_iters`.
    _NonFiniteValue
        If any recorded scalar is NaN or infinite.
    RuntimeError
        If a summary just returned by `vumps.run` has disagreeing lengths
        or records no iterations.
    """
    history = {
        key: [float(value) for value in getattr(summary, key)]
        for key in _SERIES
    }
    mismatch = any(len(values) != summary.n_iters for values in history.values())
    if summary.n_iters < 1 or mismatch:
        message = (
            f"VUMPS history length disagrees with n_iters={summary.n_iters}: "
            + ", ".join(f"{key}={len(history[key])}" for key in _SERIES)
        )
        if from_disk:
            raise _CheckpointIncompatible(message)
        raise RuntimeError(message)
    for key, values in history.items():
        if not all(math.isfinite(value) for value in values):
            raise _NonFiniteValue(f"non-finite value in VUMPS {key}")
    if not math.isfinite(float(summary.energy)):
        raise _NonFiniteValue("VUMPS returned a non-finite energy")
    return history


def _require_cell(
    state: object,
    cell: int,
    max_bond: int,
    *,
    saved: bool,
) -> None:
    """Require `state` to be an iMPS of this cell, no wider than `max_bond`.

    Parameters
    ----------
    state:
        Candidate initial state.
    cell:
        Unit-cell length (`geo.L`).
    max_bond:
        Configured bond cap.
    saved:
        When `True`, a failure is `_CheckpointIncompatible`. A freshly built
        cell raises `TypeError` or `ValueError` instead, which the caller
        reports as a bad parameter.

    Raises
    ------
    _CheckpointIncompatible
        If `saved` is true and the state cannot be continued.
    TypeError
        If a fresh state is not an iMPS of `cell` sites.
    ValueError
        If a fresh state is wider than `max_bond`.
    """
    width = max(state.bond_dims) if getattr(state, "bond_dims", None) else 0
    is_cell = isinstance(state, iMPS) and getattr(state, "N", None) == cell
    if not is_cell:
        message = (
            f"VUMPS needs an iMPS unit cell of {cell} sites, "
            f"got {type(state).__name__}"
        )
        if saved:
            raise _CheckpointIncompatible(message)
        raise TypeError(message)
    if width > max_bond:
        message = (
            f"state bond dimension {width} exceeds algorithm.max_bond = {max_bond}"
        )
        if saved:
            raise _CheckpointIncompatible(message)
        raise ValueError(message)


def _load_summary(path: Path, cell: int, max_bond: int) -> vumps.Summary:
    """Load a VUMPS summary and reject a state this run cannot continue.

    Parameters
    ----------
    path:
        `vumps.ckpt` or `state.ckpt` written by Alice.
    cell:
        Unit-cell length this config builds.
    max_bond:
        Configured bond cap.

    Returns
    -------
    vumps.Summary
        Loaded summary. Its series have been checked.

    Raises
    ------
    _CheckpointIncompatible
        If the file is unreadable, the state is not this cell, or the
        recorded series disagree with `n_iters`.
    _NonFiniteValue
        If a recorded scalar is NaN or infinite.
    """
    try:
        summary = vumps.Summary.load(path)
    except _NonFiniteValue:
        raise
    except _CheckpointIncompatible:
        raise
    except Exception as exc:
        raise _CheckpointIncompatible(
            f"cannot load a VUMPS state from {path}"
        ) from exc
    _require_cell(summary.state, cell, max_bond, saved=True)
    _history_of(summary, from_disk=True)
    return summary


def _find_resume_checkpoint(run_dir: Path) -> Optional[Path]:
    """Return the checkpoint a resumed attempt should continue from.

    A `main/vumps.ckpt` is present only when the previous attempt was killed
    mid-run, and that file takes priority. Otherwise
    `main/artifacts/state.ckpt` is returned when the archived summary did
    not converge. A converged archive means there is nothing to resume, as
    does the absence of either file.

    Parameters
    ----------
    run_dir:
        Root of the run directory.

    Returns
    -------
    Path or None
        Checkpoint to load, or `None` when there is nothing to resume.
    """
    live = run_dir / "main" / "vumps.ckpt"
    if live.is_file():
        return live
    archived = run_dir / "main" / "artifacts" / "state.ckpt"
    if not archived.is_file():
        return None
    previous = vumps.Summary.load(archived)
    if previous.converged:
        return None
    return archived


# ---------------------------------------------------------------------------
# Physical-space helper
# ---------------------------------------------------------------------------

def _load_space_from_cfg(cfg_model: Dict[str, Any]) -> Tuple[Any, Dict]:
    """Call `load_space` with the parameters implied by the model config.

    `build_interaction` returns `(interactions, Spc, geo)` but does not expose
    the operator dict `Op` needed by `alice.init_imps`. This helper derives
    the correct `load_space` call from the model config so the caller can
    obtain `(Spc, Op)` for a fresh cell.

    Supported categories: `"bosonic"` (Spin), `"fermionic"` (Ferm),
    `"conductor"` (Band).

    Parameters
    ----------
    cfg_model:
        Alice-compatible model config dict with `"geometry"` and `"model"`
        sub-keys.

    Returns
    -------
    Spc, Op
        Physical `Index` and operator dict, as returned by `load_space`.

    Raises
    ------
    ValueError
        For unknown `category` values.
    """
    model_cfg = cfg_model.get("model", {})
    category = model_cfg.get("category", "bosonic").lower()
    symmetry = model_cfg.get("symmetry", "U1")

    if category == "bosonic":
        spin = model_cfg.get("spin", 0.5)
        return load_space("Spin", symmetry, {"J": spin})
    if category == "fermionic":
        return load_space("Ferm", symmetry)
    if category == "conductor":
        return load_space("Band", symmetry)

    raise ValueError(
        f"Unknown model category {category!r}. "
        "Expected 'bosonic', 'fermionic', or 'conductor'."
    )


def _sector_config(cfg_algo: Dict[str, Any]) -> Optional[List[int]]:
    """Return the explicit sector pattern, if the config names one.

    Parameters
    ----------
    cfg_algo:
        `config["algorithm"]` dict.

    Returns
    -------
    list of int or None
        Sector index per site. `init_config` wins over a list stored under
        `config`, which is the key used by existing hand-written configs.
    """
    raw = cfg_algo.get("init_config", None)
    if raw is None and isinstance(cfg_algo.get("config"), list):
        raw = cfg_algo["config"]
    if raw is None:
        return None
    return [int(item) for item in raw]


def _initial_state(
    run_dir: Path,
    cfg_model: Dict[str, Any],
    cfg_algo: Dict[str, Any],
    opts: vumps.Options,
    cell: int,
    prior_checkpoint: Optional[Path],
) -> Tuple[iMPS, int, Optional[float]]:
    """Build or load the iMPS this attempt starts from.

    Parameters
    ----------
    run_dir:
        Root of the run directory.
    cfg_model:
        Dict with `"geometry"` and `"model"`, for `load_space`.
    cfg_algo:
        `config["algorithm"]` dict.
    opts:
        Validated VUMPS options.
    cell:
        Unit-cell length.
    prior_checkpoint:
        Path returned by `_find_resume_checkpoint`, or `None`. It is
        consulted when `init` is `"resume"` and no `main/vumps.ckpt` is
        present.

    Returns
    -------
    imps, iters_done, resumed_energy
        The initial iMPS, the iteration count stored in the checkpoint
        (`0` unless resuming), and the energy recorded there (`None`
        unless resuming). The energy seeds the first `delta_energy` of
        `conv.csv`.

    Raises
    ------
    _CheckpointMissing
        If `init = "ckpt"` and the file is not there.
    _CheckpointIncompatible
        If a checkpoint is not an iMPS of this cell within `max_bond`.
    ValueError
        If `scheme = "1s"` is paired with a width-1 cell, or `init_bond`
        exceeds `max_bond`.
    """
    strategy = cfg_algo.get("init", "product")
    live = run_dir / "main" / "vumps.ckpt"
    if live.is_file():
        logger.info("Resuming from checkpoint: %s", live)
        loaded = _load_summary(live, cell, opts.max_bond)
        logger.info(
            "  loaded %d iteration(s), energy=%.10g, converged=%s",
            loaded.n_iters, loaded.energy, loaded.converged,
        )
        return loaded.state, loaded.n_iters, float(loaded.energy)

    if strategy == "resume":
        if prior_checkpoint is not None:
            logger.info("Resuming from checkpoint: %s", prior_checkpoint)
            loaded = _load_summary(prior_checkpoint, cell, opts.max_bond)
            logger.info(
                "  loaded %d iteration(s), energy=%.10g, converged=%s",
                loaded.n_iters, loaded.energy, loaded.converged,
            )
            return loaded.state, loaded.n_iters, float(loaded.energy)
        logger.warning(
            "init=resume requested but no prior checkpoint found; "
            "falling back to random initialization."
        )
        strategy = "random"

    if strategy == "ckpt":
        raw = cfg_algo.get("init_ckpt", None)
        ckpt_path = Path(raw) if raw else (run_dir / "initial.ckpt")
        if not ckpt_path.is_absolute():
            ckpt_path = run_dir / ckpt_path
        if not ckpt_path.is_file():
            raise _CheckpointMissing(
                f"init='ckpt' but checkpoint not found: {ckpt_path}"
            )
        logger.info("Loading initial iMPS state from %s", ckpt_path)
        loaded = _load_summary(ckpt_path, cell, opts.max_bond)
        logger.info("  bond dims: %s", list(loaded.bond_dims))
        return loaded.state, 0, None

    if strategy == "product":
        width = 1
    else:
        width = _require_positive_int(
            "init_bond", cfg_algo.get("init_bond", opts.max_bond),
        )
        if width > opts.max_bond:
            raise ValueError(
                f"algorithm.init_bond={width} exceeds algorithm.max_bond="
                f"{opts.max_bond}"
            )

    if opts.scheme == "1s" and width == 1:
        raise ValueError(
            "scheme '1s' cannot grow a product state. Use scheme '2s' or "
            "'1sp', or set init = 'random' with init_bond > 1"
        )

    space, operators = _load_space_from_cfg(cfg_model)
    seed = cfg_algo.get("seed", 42)
    dtype = _DTYPES[cfg_algo.get("dtype", "float64")]
    sector = _sector_config(cfg_algo)
    if strategy == "product":
        logger.info("Initializing product iMPS (bond_dim=1, config=%s)", sector)
    else:
        logger.info(
            "Initializing random iMPS: bond_dim=%d, seed=%d, dtype=%s, config=%s",
            width, seed, cfg_algo.get("dtype", "float64"), sector,
        )
    imps = init_imps(
        cell, space, operators,
        bond_dim=width, config=sector, seed=seed, dtype=dtype,
    )
    _require_cell(imps, cell, opts.max_bond, saved=False)
    return imps, 0, None


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def _write_observables(
    attempt_dir: Path,
    summary: vumps.Summary,
    cell: int,
    iters_done: int,
) -> None:
    """Write `info.json` for this attempt.

    Parameters
    ----------
    attempt_dir:
        Attempt output directory.
    summary:
        This attempt's VUMPS summary. Its energy is per site.
    cell:
        Unit-cell length.
    iters_done:
        Iteration count stored in the checkpoint this attempt resumed
        from (`0` for a fresh run), so `n_iters` reports that count plus
        the iterations of this attempt.
    """
    energy = float(summary.energy)
    bond_dims = [int(dim) for dim in summary.bond_dims]
    gradients = summary.gradients
    weights = summary.discarded_weights
    payload: Dict[str, Any] = {
        "algorithm": "vumps",
        "alice_version": alice.__version__,
        "system_size": cell,
        "energy": energy,
        "energy_per_site": energy,
        "energy_unit_cell": energy * cell,
        "converged": bool(summary.converged),
        "n_iters": iters_done + summary.n_iters,
        "attempt_n_iters": summary.n_iters,
        "max_bond_dim": max(bond_dims) if bond_dims else 0,
        "bond_dims": bond_dims,
        "gradient": float(gradients[-1]) if gradients else None,
        "discarded_weight": float(weights[-1]) if weights else None,
    }
    _write_json(attempt_dir / "info.json", payload)


def _write_convergence(
    run_dir: Path,
    summary: vumps.Summary,
    iters_done: int,
    resumed_energy: Optional[float],
) -> None:
    """Append this attempt's diagnostics to the shared `main/conv.csv`.

    `summary` covers only the iterations of this `vumps.run` call. Rows are
    appended, with the header written once, and iteration numbers are
    offset by `iters_done`.

    Parameters
    ----------
    run_dir:
        Root of the run directory. The file is `run_dir/main/conv.csv`.
    summary:
        This attempt's VUMPS summary. `energies` are energies per site.
    iters_done:
        Iteration count stored in the checkpoint this attempt resumed
        from (`0` for a fresh run).
    resumed_energy:
        Energy recorded in that checkpoint, so the first row of a resumed
        attempt has a real `delta_energy`. `None` for a fresh run.
    """
    path = run_dir / "main" / "conv.csv"
    write_header = not path.exists()
    energies = summary.energies
    gradients = summary.gradients
    weights = summary.discarded_weights
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow([
                "iteration",
                "energy_per_site",
                "delta_energy",
                "gradient",
                "discarded_weight",
                "converged",
            ])
        previous = resumed_energy
        for index, energy in enumerate(energies):
            if previous is None:
                delta = "nan"
            else:
                delta = f"{abs(energy - previous):.6e}"
            gradient = gradients[index]
            weight = weights[index] if index < len(weights) else 0.0
            converged = (index == len(energies) - 1) and summary.converged
            writer.writerow([
                iters_done + index + 1,
                f"{energy:.12g}",
                delta,
                f"{gradient:.6e}",
                f"{weight:.6e}",
                converged,
            ])
            previous = energy


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def _execute(run_dir: Path, config_path: Path) -> None:
    """Run one VUMPS attempt. `run` holds the lock around this call.

    Parameters
    ----------
    run_dir:
        Root of the run directory.
    config_path:
        Absolute path of `config.toml`. Passed through to
        `build_interaction` so a plugin path is resolved against the run
        directory rather than the process's working directory.
    """
    with config_path.open("rb") as handle:
        cfg = tomllib.load(handle)

    cfg_model = {
        "geometry": cfg.get("geometry", {}),
        "model": cfg.get("model", {}),
        "plugin": cfg.get("plugin", {}),
    }
    cfg_algo = cfg.get("algorithm", {})

    attempt_dir, attempt_name = _resolve_attempt_dir(run_dir)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    _update_current(run_dir, attempt_name)

    alice.configure_logging(log_file=str(attempt_dir / "alice.log"))
    log_fmt = dict(
        fmt="%(asctime)s [%(levelname)-5s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for handler in logging.getLogger("alice").handlers:
        if isinstance(handler, logging.FileHandler):
            handler.setFormatter(_ShortLevelFormatter(**log_fmt))
    iknot_log = attempt_dir / "iknot.log"
    file_handler = logging.FileHandler(iknot_log)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(_ShortLevelFormatter(**log_fmt))
    logging.getLogger().addHandler(file_handler)
    logger.setLevel(logging.INFO)

    logger.info("IntraKnot VUMPS runner")
    logger.info("  run_dir    : %s", run_dir)
    logger.info("  attempt    : %s", attempt_name)

    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    hostname = socket.gethostname()
    main_status_path = run_dir / "main" / "status.json"
    write_status(
        main_status_path,
        MainStatus(
            state=RunState.RUNNING,
            current_attempt=attempt_name,
            restartable=False,
            nodename=hostname.split(".")[0],
            hostname=hostname,
        ),
    )
    attempt_status_path = attempt_dir / "status.json"
    write_status(
        attempt_status_path,
        AttemptStatus(state=RunState.RUNNING, started_at=started_at),
    )

    end_state = RunState.FAILED
    end_reason: Optional[FailureReason] = FailureReason.SCHEDULER_FAILURE
    restartable = True

    try:
        _validate_config(cfg_algo)
        opts = vumps.Options.from_toml(cfg_algo)
        _validate_options(opts)
        _apply_env_cache(opts, run_dir)

        # The path, not the already-parsed dict: relative plugin specs are
        # resolved against the run directory. Jobs are not always started
        # with that directory as the working directory.
        interactions, spc, geo = build_interaction(config_path)
        impo = build_ihamiltonian(interactions, geo.L, spc)
        cell = geo.L

        prior = _find_resume_checkpoint(run_dir)
        imps, iters_done, resumed_energy = _initial_state(
            run_dir, cfg_model, cfg_algo, opts, cell, prior,
        )

        # Shared with every attempt, the same place DMRG writes dmrg.ckpt.
        opts.checkpoint_dir = str(run_dir / "main")
        opts.artifacts_dir = str(run_dir / "main" / "artifacts")

        if iters_done > 0:
            remaining = max(1, opts.n_iters - iters_done)
            logger.info(
                "  resuming: %d iteration(s) already done, %d remaining",
                iters_done, remaining,
            )
            opts.n_iters = remaining

        summary = vumps.run(imps, impo, opts)
        _history_of(summary, from_disk=False)
        _write_observables(attempt_dir, summary, cell, iters_done)
        _write_convergence(run_dir, summary, iters_done, resumed_energy)

        if summary.converged:
            end_state = RunState.COMPLETED
            end_reason = FailureReason.CONVERGED
            restartable = False
        else:
            end_state = RunState.FAILED
            end_reason = FailureReason.NOT_CONVERGED
            restartable = True

    except _EngineMismatch:
        logger.exception("Engine mismatch: wrong runner dispatched")
        end_state = RunState.INVALID
        end_reason = FailureReason.BAD_PARAMETERS
        restartable = False
    except _CheckpointMissing:
        logger.exception("Required VUMPS checkpoint missing")
        end_state = RunState.INVALID
        end_reason = FailureReason.CHECKPOINT_MISSING
        restartable = False
    except _CheckpointIncompatible:
        logger.exception("VUMPS checkpoint cannot be continued")
        end_state = RunState.INVALID
        end_reason = FailureReason.CHECKPOINT_INCOMPATIBLE
        restartable = False
    except _NonFiniteValue:
        logger.exception("Non-finite VUMPS observable")
        end_reason = FailureReason.NAN_DETECTED
        restartable = False
    # Checkpoint and non-finite failures subclass FileNotFoundError, ValueError,
    # or RuntimeError. They have to be handled before classify_runtime_failure,
    # which would record them as a bad parameter or a numerical failure.
    except Exception as exc:
        end_state, end_reason, restartable = classify_runtime_failure(exc)
        logger.exception(runtime_failure_log(end_reason, "VUMPS"))

    ended_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    write_status(
        attempt_status_path,
        AttemptStatus(
            state=end_state,
            reason=end_reason,
            restartable=restartable,
            started_at=started_at,
            ended_at=ended_at,
        ),
    )
    write_status(
        main_status_path,
        MainStatus(
            state=end_state,
            current_attempt=attempt_name,
            reason=end_reason,
            restartable=restartable,
            nodename=hostname.split(".")[0],
            hostname=hostname,
        ),
    )
    logger.info(
        "Attempt finished: state=%s reason=%s",
        end_state.value,
        end_reason.value if end_reason else None,
    )
    if end_state != RunState.COMPLETED:
        sys.exit(1)


def run(run_dir: Path) -> None:
    """Execute one VUMPS attempt for the given run directory.

    Holds `main/.vumps.lock` for the duration of the attempt and removes
    the file when the attempt returns, including when the attempt exits
    on a failure. A second launch that finds the lock held exits without
    writing status, and so cannot replace the record of the attempt that
    is actually running.

    Parameters
    ----------
    run_dir:
        Root of the run directory (must contain `config.toml`).

    Raises
    ------
    FileNotFoundError
        If `config.toml` is absent.
    """
    run_dir = run_dir.resolve()
    config_path = run_dir / "config.toml"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.toml not found in {run_dir}")

    main = run_dir / "main"
    main.mkdir(parents=True, exist_ok=True)
    lock_path = main / ".vumps.lock"
    with lock_path.open("a") as lock_fh:
        acquired = False
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            logger.error(
                "Another VUMPS attempt already holds %s; refusing to start",
                lock_path,
            )
            sys.exit(1)
        except OSError:
            logger.warning(
                "File locking is unavailable on %s; continuing without it",
                lock_path,
            )
        try:
            _execute(run_dir, config_path)
        finally:
            if acquired:
                lock_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "IntraKnot VUMPS runner.\n\n"
            "Runs one VUMPS attempt for the specified run directory, "
            "reading scientific configuration from config.toml and writing "
            "outputs to main/ and main/attempts/attempt_NN/.\n\n"
            "Example:\n"
            "  uv run run_vumps.py --run-dir /scratch/user/runs/heis_cell2_chi64"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        metavar="PATH",
        help="Root of the run directory (must contain config.toml).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(args.run_dir)
