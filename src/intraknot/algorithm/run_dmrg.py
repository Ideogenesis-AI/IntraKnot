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


"""IntraKnot-aware DMRG runner.

This script is a standalone entry point executed by Slurm from within a run
directory. It reads `config.toml`, builds the Hamiltonian via Alice, runs
DMRG, and writes its outputs to `main/` (checkpoints, artifacts, and the
accumulated convergence history) and to a fresh attempt directory (logs and
per-attempt status).

Usage
-----
    uv run run_dmrg.py --run-dir /path/to/runs/my_run

The script resolves the next attempt automatically by inspecting
`main/attempts/` and incrementing the highest existing index. If a previous
attempt left resumable state behind (see "DMRG checkpointing" below), the MPS
state is loaded from it and DMRG continues from the last completed sweep;
otherwise a fresh MPS is initialized via `alice.init_mps`.

MPS initialisation
------------------
`alice.init_mps` is used for fresh starts. The `[algorithm]` section
controls the initial bond dimension and random seed:

    [algorithm]
    init     = "random"   # "random" (default), "product", "resume", or "ckpt"
    max_bond = 32         # bond dimension for init="random"; ignored for "product"
    seed     = 42         # random seed for init="random"

- `init = "product"` calls `init_mps(..., bond_dim=1)` — a deterministic
  product state; recommended as the starting point for 2-site or CBE DMRG.
- `init = "random"` calls `init_mps(..., bond_dim=max_bond)` — a random MPS
  pre-populated with the correct symmetry structure.
- `init = "ckpt"` loads the MPS state from a checkpoint file without
  inheriting any other run metadata (sweep count, energies, etc.). The
  checkpoint path is taken from `init_ckpt` if present; otherwise it
  defaults to `initial.ckpt` in the run root directory. The checkpoint can
  be any file loadable by `dmrg.Summary.load` (e.g. `state.ckpt` or
  `dmrg.ckpt` from a prior run).

DMRG checkpointing
------------------
`checkpoint_dir` is `main/` and `artifacts_dir` is `main/artifacts/`,
and every attempt of the run shares those two directories. Alice writes
the per-sweep `dmrg.ckpt` into the first and the final `state.ckpt` into
the second. Two kinds of resumable state can be left behind:

- `dmrg.ckpt` — Alice's atomically-written per-sweep checkpoint. Present
  only if a prior attempt was killed or crashed mid-sweep (timeout, OOM,
  preemption, node failure); a clean return from `dmrg.run()` always removes
  it, converged or not.
- `artifacts/state.ckpt` — Alice's archived final `Summary`, written on
  every clean return from `dmrg.run()` (converged or not, unlike the
  previous release where only convergence triggered an equivalent write).
  If a prior attempt returned cleanly without converging (sweep budget
  exhausted), this is the resumable state, since `dmrg.ckpt` no longer
  exists in that case.

`_find_resume_checkpoint` looks in these two locations. There is no scan
of attempt directories, because every attempt writes to the same place.
A `main/dmrg.ckpt` left by an attempt that was killed mid-sweep is loaded
before `init` is consulted, and the remaining sweep budget is reduced by
`summary.n_sweeps`. After a clean return that did not converge,
`init = "resume"` loads `artifacts/state.ckpt`, and the sweep budget is
reduced in the same way.

Outputs
-------
Written to `main/` (shared across every attempt of this run):

dmrg.ckpt
    PyTorch checkpoint written by Alice after every sweep (atomic rename from
    `dmrg_lock.ckpt`), loadable via `dmrg.Summary.load`. Removed by Alice on
    any clean return from `dmrg.run()`, converged or not.
artifacts/state.ckpt
    Final `Summary` archived by Alice on every clean return from
    `dmrg.run()`, carrying the correct `converged` flag (unlike `dmrg.ckpt`,
    whose own `converged` field is hardcoded `False` since it is written
    before the convergence check runs each sweep). Overwritten by each
    attempt that reaches a clean return.
conv.csv
    Per-sweep diagnostics accumulated across every attempt: sweep, energy,
    delta_energy, discarded_weight, converged. Sweep numbers are offset by
    the number of sweeps completed by prior attempts, so the file reads as
    one continuous history regardless of how many attempts it took.

Written to `main/attempts/attempt_NN/` (one attempt's own execution):

alice.log
    Alice logging output from this attempt (DEBUG and above, timestamped).
iknot.log
    Combined log: IntraKnot bookkeeping messages plus Alice output (via
    log propagation to the root logger).
info.json
    Key scalar results as of this attempt: algorithm, alice_version,
    system_size, energy, energy_per_site, converged, n_sweeps
    (total across all attempts), max_bond_dim, bond_dims.
status.json
    AttemptStatus record written by IntraKnot (not by Alice).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import math
import socket
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import alice
from alice import MPS, build_hamiltonian, build_interaction, init_mps
from alice import dmrg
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


# ---------------------------------------------------------------------------
# Attempt directory resolution
# ---------------------------------------------------------------------------

def _resolve_attempt_dir(run_dir: Path) -> Tuple[Path, str]:
    """Return the path and name of the next attempt directory.

    Creates `main/attempts/` if absent. The next attempt index is one more
    than the highest existing `attempt_NN` directory.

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

    existing = sorted(
        d.name for d in attempts_root.iterdir()
        if d.is_dir() and d.name.startswith("attempt_")
    )
    if existing:
        last_idx = int(existing[-1].split("_")[1])
        next_idx = last_idx + 1
    else:
        next_idx = 1

    name = f"attempt_{next_idx:02d}"
    return attempts_root / name, name


def _find_resume_checkpoint(run_dir: Path) -> Optional[Path]:
    """Return the checkpoint to resume from, or `None` for a fresh start.

    `checkpoint_dir` is `main/` and `artifacts_dir` is `main/artifacts/`
    (see `run` below), so each kind of resumable state has a single
    location rather than one copy under every attempt:

    - `main/dmrg.ckpt`, if a prior attempt crashed or was killed mid-sweep
      (Alice's atomic per-sweep write survives that).
    - Otherwise `main/artifacts/state.ckpt`, if a prior attempt returned
      cleanly without converging (Alice removes `dmrg.ckpt` on any clean
      return, so the archived artifact is the only state left in that case).
      Only returned when its `converged` flag is `False`; a converged
      archive means there is nothing left to resume.

    Parameters
    ----------
    run_dir:
        Root of the run directory.

    Returns
    -------
    Path | None
        Path to the checkpoint to resume from, or `None` if neither exists.
    """
    live = run_dir / "main" / "dmrg.ckpt"
    if live.exists():
        return live

    archived = run_dir / "main" / "artifacts" / "state.ckpt"
    if archived.exists():
        prev = dmrg.Summary.load(archived)
        if not prev.converged:
            return archived

    return None


def _update_current(run_dir: Path, attempt_name: str) -> None:
    """Update `main/current` symlink (or `main/current.txt`) to point to the given attempt.

    Tries a symlink first; falls back to `current.txt` on filesystems that
    do not support symlinks.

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
# Physical-space helper
# ---------------------------------------------------------------------------

def _load_space_from_cfg(cfg_model: Dict[str, Any]) -> Tuple[Any, Dict]:
    """Call `load_space` with the parameters implied by the model config.

    `build_interaction` returns `(interactions, Spc, geo)` but does not expose
    the operator dict `Op` needed by `alice.init_mps`. This helper derives
    the correct `load_space` call from the model config so the caller can
    obtain `(Spc, Op)` for MPS initialisation.

    Supported categories: `"bosonic"` (Spin), `"fermionic"` (Ferm),
    `"conductor"` (Band).

    Parameters
    ----------
    cfg_model:
        Alice-compatible model config dict with `"geometry"` and `"model"`
        sub-keys (i.e. the dict passed directly to `build_interaction`).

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


# ---------------------------------------------------------------------------
# MPS initialisation
# ---------------------------------------------------------------------------

def _init_mps(
    cfg_model: Dict[str, Any],
    cfg_algo: Dict[str, Any],
    L: int,
    prior_checkpoint: Optional[Path],
    run_dir: Path,
) -> Tuple[MPS, int, Optional[float]]:
    """Initialize the MPS for a DMRG run.

    A `main/dmrg.ckpt` left by an attempt that was killed mid-sweep is
    loaded before any of the strategies below. The sweep count stored in
    it is returned so the caller can shorten `n_sweeps`.

    When that file is absent, the strategy is taken from `cfg_algo["init"]`:

    - `"product"` — deterministic product state via `init_mps(..., bond_dim=1)`.
      Bond dimension grows during DMRG. Best paired with 2-site or CBE DMRG.
    - `"random"` — random MPS via `init_mps(..., bond_dim=max_bond)`.
    - `"resume"` — load `summary.state` from `prior_checkpoint` (the
      unconverged `artifacts/state.ckpt`) and reduce the sweep budget by
      the number of sweeps already completed.
    - `"ckpt"` — load **only** the MPS state from an explicit checkpoint file,
      ignoring all other run metadata (sweep count, energies, convergence).
      The checkpoint path is read from `cfg_algo["init_ckpt"]`; if absent,
      defaults to `run_dir / "initial.ckpt"`.

    Falls back to `"random"` if `"resume"` is requested but no checkpoint
    exists.

    The optional `cfg_algo["target_qn"]` key sets the desired right-boundary
    charge passed to `alice.init_mps` as `target_qn`. It is only used for
    `"product"` and `"random"` strategies; `"ckpt"` and `"resume"` ignore it.
    TOML arrays are converted to tuples to match Alice's convention for
    product-group symmetries (e.g. `U1,U1` or `U1,SU2`).

    Parameters
    ----------
    cfg_model:
        Alice-compatible model config dict (`{"geometry": ..., "model": ...}`),
        used to initialize the physical Hilbert space.
    cfg_algo:
        `config["algorithm"]` dict.
    L:
        Chain length.
    prior_checkpoint:
        Path of an unconverged `main/artifacts/state.ckpt`, as returned by
        `_find_resume_checkpoint`, or `None`. Consulted only for
        `init = "resume"`, and only when `main/dmrg.ckpt` is absent.
    run_dir:
        Root of the run directory; used to resolve the default `initial.ckpt`
        path when `init = "ckpt"` and no explicit `init_ckpt` is configured.

    Returns
    -------
    mps, sweeps_done, resumed_energy
        The initial MPS in right-canonical form (`center = 0`), the number
        of DMRG sweeps already completed (non-zero only when resuming), and
        the energy at the end of that last sweep (`None` unless resuming),
        used by the caller to seed `conv.csv`'s first `delta_energy`.

    Raises
    ------
    FileNotFoundError
        If `init = "ckpt"` and the resolved checkpoint file does not exist.
    ValueError
        If `target_qn` is set and is not reachable for the given `L` and
        physical space (propagated from `alice.init_mps`).
    """
    init_strategy = cfg_algo.get("init", "random")
    bond_dim = cfg_algo.get("max_bond", 32)
    seed = cfg_algo.get("seed", 42)

    live = run_dir / "main" / "dmrg.ckpt"
    if live.is_file():
        logger.info("Resuming from checkpoint: %s", live)
        prev = dmrg.Summary.load(live)
        mps = prev.state
        mps.canonical(0)
        logger.info(
            "  loaded %d sweeps, energy=%.10g, converged=%s",
            prev.n_sweeps, prev.energy, prev.converged,
        )
        return mps, prev.n_sweeps, prev.energy

    if init_strategy == "ckpt":
        raw = cfg_algo.get("init_ckpt", None)
        ckpt_path = Path(raw) if raw else (run_dir / "initial.ckpt")
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"init=ckpt requested but checkpoint not found: {ckpt_path}"
            )
        logger.info("Loading initial MPS state from: %s", ckpt_path)
        source = dmrg.Summary.load(ckpt_path)
        mps = source.state
        mps.canonical(0)
        logger.info("  bond dims: %s", source.bond_dims)
        return mps, 0, None

    if init_strategy == "resume":
        if prior_checkpoint is not None:
            logger.info("Resuming from checkpoint: %s", prior_checkpoint)
            prev = dmrg.Summary.load(prior_checkpoint)
            mps = prev.state
            mps.canonical(0)
            logger.info(
                "  loaded %d sweeps, energy=%.10g, converged=%s",
                prev.n_sweeps, prev.energy, prev.converged,
            )
            return mps, prev.n_sweeps, prev.energy
        logger.warning(
            "init=resume requested but no prior checkpoint found; "
            "falling back to random initialization."
        )

    Spc, Op = _load_space_from_cfg(cfg_model)

    # Read target_qn; TOML arrays arrive as list — convert to tuple so that
    # Alice receives the correct type for product-group symmetries.
    raw_qn = cfg_algo.get("target_qn", None)
    target_qn = tuple(raw_qn) if isinstance(raw_qn, list) else raw_qn

    if init_strategy == "product":
        logger.info(
            "Initializing product-state MPS (bond_dim=1, target_qn=%s)",
            target_qn,
        )
        logger.info("")
        mps = init_mps(L, Spc, Op, bond_dim=1, target_qn=target_qn, seed=seed)
    else:
        logger.info(
            "Initializing random MPS: bond_dim=%d, seed=%d, target_qn=%s",
            bond_dim, seed, target_qn,
        )
        logger.info("")
        mps = init_mps(L, Spc, Op, bond_dim=bond_dim, target_qn=target_qn, seed=seed)

    return mps, 0, None


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

class _EngineMismatch(ValueError):
    """Raised when `config.toml` selects an engine other than DMRG."""


def _validate_config(cfg_algo: Dict[str, Any]) -> None:
    """Reject orchestration settings inconsistent with this runner.

    `[algorithm] engine` decides which runner the submit script invokes, so
    a mismatch here means the wrong runner was dispatched. Failing fast is
    safer than silently running a different algorithm.

    Parameters
    ----------
    cfg_algo:
        `config["algorithm"]` dict.

    Raises
    ------
    _EngineMismatch
        If `engine` is set to anything other than `"dmrg"`.
    """
    engine = str(cfg_algo.get("engine", "dmrg")).lower()
    if engine != "dmrg":
        raise _EngineMismatch(
            f"run_dmrg.py requires algorithm.engine='dmrg', got {engine!r}"
        )


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------

def _write_observables(
    attempt_dir: Path,
    summary: dmrg.Summary,
    L: int,
    sweeps_done: int,
) -> None:
    """Write `info.json` to the attempt directory.

    Parameters
    ----------
    attempt_dir:
        Attempt output directory.
    summary:
        This attempt's DMRG summary.
    L:
        Chain length (for per-site energy).
    sweeps_done:
        Number of sweeps completed by prior attempts before this one
        started (`0` for a fresh run), so `n_sweeps` reports the total
        across every attempt rather than just this one.
    """
    obs: Dict[str, Any] = {
        "algorithm": "dmrg",
        "alice_version": alice.__version__,
        "system_size": L,
        "energy": summary.energy,
        "energy_per_site": summary.energy / L if L > 0 else float("nan"),
        "converged": summary.converged,
        "n_sweeps": sweeps_done + summary.n_sweeps,
        "max_bond_dim": max(summary.bond_dims) if summary.bond_dims else 0,
        "bond_dims": summary.bond_dims,
    }
    (attempt_dir / "info.json").write_text(
        json.dumps(obs, indent=2) + "\n"
    )


def _write_convergence(
    run_dir: Path,
    summary: dmrg.Summary,
    sweeps_done: int,
    resumed_energy: Optional[float],
) -> None:
    """Append this attempt's per-sweep diagnostics to the shared `main/conv.csv`.

    Unlike `info.json` (a per-attempt snapshot), `conv.csv` accumulates
    across every attempt of the same run: DMRG's sweep budget is reduced on
    resume, so `summary.energies` here only covers the sweeps completed by
    *this* attempt. Rows are appended (header written only once) with sweep
    numbers offset by `sweeps_done` so the full sweep history reads as one
    continuous table regardless of how many attempts it took.

    Parameters
    ----------
    run_dir:
        Root of the run directory; the file is `run_dir/main/conv.csv`.
    summary:
        This attempt's DMRG summary.
    sweeps_done:
        Number of sweeps completed by prior attempts before this one
        started (`0` for a fresh run).
    resumed_energy:
        Energy at the end of the last sweep of the prior attempt (from the
        resumed checkpoint), used so the first row's `delta_energy` on a
        resumed attempt is a real value instead of `NaN`. `None` for a
        fresh run (whose first row has no prior energy to diff against).
    """
    path = run_dir / "main" / "conv.csv"
    write_header = not path.exists()
    energies: List[float] = summary.energies
    dw: List[float] = summary.discarded_weights

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["sweep", "energy", "delta_energy", "discarded_weight", "converged"])
        prev_energy = resumed_energy
        for i, e in enumerate(energies):
            delta = abs(e - prev_energy) if prev_energy is not None else math.nan
            # converged only on the last sweep if summary.converged is True.
            conv = (i == len(energies) - 1) and summary.converged
            writer.writerow([
                sweeps_done + i + 1,
                f"{e:.12g}",
                f"{delta:.6e}" if not math.isnan(delta) else "nan",
                f"{dw[i]:.6e}" if i < len(dw) else "0.0",
                conv,
            ])
            prev_energy = e


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run(run_dir: Path) -> None:
    """Execute one DMRG attempt for the given run directory.

    Writes all outputs to a newly created `main/attempts/attempt_NN/`
    directory and updates `main/status.json` and `main/current`.

    Parameters
    ----------
    run_dir:
        Root of the run directory (must contain `config.toml`).
    """
    run_dir = run_dir.resolve()
    config_path = run_dir / "config.toml"
    if not config_path.exists():
        raise FileNotFoundError(f"config.toml not found in {run_dir}")

    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)

    cfg_model = {
        "geometry": cfg.get("geometry", {}),
        "model":    cfg.get("model", {}),
        "plugin":   cfg.get("plugin", {}),
    }
    cfg_algo = cfg.get("algorithm", {})

    # Resolve attempt directory and announce intent.
    attempt_dir, attempt_name = _resolve_attempt_dir(run_dir)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    _update_current(run_dir, attempt_name)

    # Configure Alice's own logger: stream (INFO+) and alice.log (DEBUG+).
    alice.configure_logging(log_file=str(attempt_dir / "alice.log"))
    # Replace the formatter on Alice's file handler so alice.log also uses the
    # abbreviated WARN tag.  Alice attaches handlers in configure_logging(), so
    # we patch them here without modifying the Alice package.
    _log_fmt = dict(fmt="%(asctime)s [%(levelname)-5s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for _h in logging.getLogger("alice").handlers:
        if isinstance(_h, logging.FileHandler):
            _h.setFormatter(_ShortLevelFormatter(**_log_fmt))
    # Attach a second file handler to the root logger so that all records
    # (IntraKnot's own + Alice's via propagation) also land in iknot.log.
    iknot_log = attempt_dir / "iknot.log"
    file_handler = logging.FileHandler(iknot_log)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(_ShortLevelFormatter(**_log_fmt))
    logging.getLogger().addHandler(file_handler)
    # The root logger's default level is WARNING, which silently drops INFO
    # records from this runner before they reach any handler. Set the runner
    # logger's level explicitly so its messages propagate to the root handlers.
    logger.setLevel(logging.INFO)

    logger.info("IntraKnot DMRG runner")
    logger.info("  run_dir    : %s", run_dir)
    logger.info("  attempt    : %s", attempt_name)

    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # Mark main as running, recording which node is executing the attempt.
    main_status_path = run_dir / "main" / "status.json"
    write_status(
        main_status_path,
        MainStatus(
            state=RunState.RUNNING,
            current_attempt=attempt_name,
            restartable=False,
            nodename=socket.gethostname().split(".")[0],
            hostname=socket.gethostname(),
        ),
    )

    attempt_status_path = attempt_dir / "status.json"
    write_status(
        attempt_status_path,
        AttemptStatus(state=RunState.RUNNING, started_at=started_at),
    )

    # Locate any prior checkpoint for resume support (main/dmrg.ckpt or
    # main/artifacts/state.ckpt; see _find_resume_checkpoint).
    prior_checkpoint = _find_resume_checkpoint(run_dir)

    summary: Optional[dmrg.Summary] = None
    end_state = RunState.FAILED
    end_reason: Optional[FailureReason] = FailureReason.SCHEDULER_FAILURE
    restartable = True

    try:
        _validate_config(cfg_algo)

        # Build Hamiltonian.
        interactions, spc, geo = build_interaction(cfg_model)
        mpo = build_hamiltonian(interactions, geo.L, spc)
        L = geo.L

        # Initialise MPS (fresh, resumed from checkpoint, or loaded from ckpt file).
        mps, sweeps_done, resumed_energy = _init_mps(
            cfg_model, cfg_algo, L, prior_checkpoint, run_dir,
        )

        # Build DMRG options from the `[algorithm]` section. Override
        # checkpoint_dir and artifacts_dir so Alice writes dmrg.ckpt and the
        # archived state.ckpt to main/, shared across every attempt of this
        # run instead of nested under this attempt's own directory.
        opts = dmrg.Options.from_toml(cfg_algo)
        opts.checkpoint_dir = str(run_dir / "main")
        opts.artifacts_dir = str(run_dir / "main" / "artifacts")

        # Reduce the sweep budget when resuming so the total sweep count
        # relative to the original n_sweeps target stays consistent.
        if sweeps_done > 0:
            remaining = max(1, opts.n_sweeps - sweeps_done)
            logger.info(
                "  resuming: %d sweep(s) already done, %d remaining",
                sweeps_done, remaining,
            )
            opts.n_sweeps = remaining

        # --- Run DMRG ---
        summary = dmrg.run(mps, mpo, opts)
        # Alice has already archived artifacts/state.ckpt and removed
        # dmrg.ckpt/dmrg_lock.ckpt from main/ (converged or not), so no
        # further checkpoint bookkeeping is needed here.

        # Write observables and convergence table.
        _write_observables(attempt_dir, summary, L, sweeps_done)
        _write_convergence(run_dir, summary, sweeps_done, resumed_energy)

        # Determine final status.
        if summary.converged:
            end_state = RunState.COMPLETED
            end_reason = FailureReason.CONVERGED
            restartable = False
        else:
            end_state = RunState.FAILED
            end_reason = FailureReason.NOT_CONVERGED
            restartable = True

    # _EngineMismatch is a ValueError and has to be handled before
    # classify_runtime_failure, which would log it as a bad configuration.
    except _EngineMismatch:
        logger.exception("Engine mismatch: wrong runner dispatched")
        end_state = RunState.INVALID
        end_reason = FailureReason.BAD_PARAMETERS
        restartable = False
    except Exception as exc:
        end_state, end_reason, restartable = classify_runtime_failure(exc)
        logger.exception(runtime_failure_log(end_reason, "DMRG"))

    ended_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # Write attempt status.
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

    # Update main status, preserving the hostname recorded at start.
    write_status(
        main_status_path,
        MainStatus(
            state=end_state,
            current_attempt=attempt_name,
            reason=end_reason,
            restartable=restartable,
            nodename=socket.gethostname().split(".")[0],
            hostname=socket.gethostname(),
        ),
    )

    logger.info(
        "Attempt finished: state=%s reason=%s",
        end_state.value,
        end_reason.value if end_reason else None,
    )

    if end_state != RunState.COMPLETED:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "IntraKnot DMRG runner.\n\n"
            "Runs one DMRG attempt for the specified run directory, "
            "reading scientific configuration from config.toml and writing "
            "outputs to main/attempts/attempt_NN/.\n\n"
            "Example:\n"
            "  uv run run_dmrg.py --run-dir /scratch/user/runs/heis_L64_chi128_g1.0"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        metavar="PATH",
        help="Root of the run directory (must contain config.toml).",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(args.run_dir)
