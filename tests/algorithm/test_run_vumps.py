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


"""Tests for src/intraknot/algorithm/run_vumps.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from intraknot.status import FailureReason, RunState, read_status

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class _Cell:
    """Stand-in for an iMPS unit cell."""

    def __init__(self, n: int = 4, bonds: list | None = None):
        self.N = n
        self.bond_dims = [1, 1, 1, 1] if bonds is None else bonds


def _write_config(run_dir: Path, algorithm: str = 'init = "product"\n') -> None:
    """Write a minimal VUMPS `config.toml`.

    Parameters
    ----------
    run_dir:
        Run directory that will receive `config.toml`.
    algorithm:
        Lines appended to the `[algorithm]` section. The default supplies
        `init`, so a caller that sets `init` itself must not rely on it.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.toml").write_text(
        '[geometry]\nlattice = "chain"\nlx = 4\nbcx = "IBC"\n'
        '[model]\ncategory = "bosonic"\nlabel = "Heisenberg"\n'
        'symmetry = "U1"\nspin = 0.5\nJ = 1.0\n'
        '[algorithm]\nengine = "vumps"\n'
        "n_iters = 2\nmax_bond = 4\n"
        "grad_tol = 1e-8\ndavidson_tol = 1e-12\n"
        + algorithm
    )


def _options(**overrides) -> SimpleNamespace:
    """Return a stand-in for `vumps.Options` with valid defaults."""
    values = dict(
        scheme="2s",
        n_iters=2,
        max_bond=4,
        trunc_thresh=1e-15,
        davidson_tol=1e-12,
        davidson_max_iter=20,
        davidson_max_subspace=10,
        grad_tol=1e-8,
        gauge_tol=1e-12,
        gauge_maxiter=20,
        env_tol=1e-8,
        env_maxiter=20,
        env_warm_start=True,
        env_cache_dir=None,
        env_async_io=True,
        env_window=2,
        expand_k=4,
        expand_alpha=None,
        checkpoint_dir=None,
        artifacts_dir=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _summary(*, converged: bool = True, n_iters: int = 2) -> SimpleNamespace:
    """Return a stand-in for one `vumps.run` call's summary."""
    energies = [-0.40, -0.44][:n_iters]
    gradients = [1e-3, 1e-9][:n_iters]
    weights = [1e-4, 1e-8][:n_iters]
    return SimpleNamespace(
        energy=energies[-1],
        state=_Cell(),
        energies=energies,
        gradients=gradients,
        discarded_weights=weights,
        converged=converged,
        n_iters=n_iters,
        bond_dims=[2, 2, 2, 2],
    )


class _Archive:
    """`vumps.Summary` replacement that records what it was asked to save."""

    loaded: SimpleNamespace | None = None

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"state")

    @classmethod
    def load(cls, path):
        if cls.loaded is None:
            raise AssertionError(f"unexpected load of {path}")
        return cls.loaded


def _run(run_dir: Path, *, summary=None, options=None, init_bond_dims=None):
    """Call `run_vumps.run` with Alice patched out.

    Parameters
    ----------
    run_dir:
        Run directory containing `config.toml`.
    summary:
        Object returned by `vumps.run`. Defaults to a converged summary.
    options:
        Object returned by `Options.from_toml`.
    init_bond_dims:
        Bond dimensions of the cell `init_imps` returns.

    Returns
    -------
    SimpleNamespace
        The options object the runner validated and then mutated.
    """
    from intraknot.algorithm import run_vumps

    if summary is None:
        summary = _summary()
    if options is None:
        options = _options()
    geo = SimpleNamespace(L=4)
    _Archive.loaded = None

    with (
        patch.object(run_vumps, "alice") as mock_alice,
        patch.object(run_vumps, "logging") as mock_logging,
        patch.object(run_vumps, "build_interaction") as mock_build,
        patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
        patch.object(run_vumps, "load_space", return_value=(MagicMock(), {})),
        patch.object(run_vumps, "init_imps", return_value=_Cell(bonds=init_bond_dims)),
        patch.object(run_vumps, "iMPS", _Cell),
        patch.object(run_vumps.vumps.Options, "from_toml", return_value=options),
        patch.object(run_vumps.vumps, "run", return_value=summary),
        patch.object(run_vumps.vumps, "Summary", _Archive),
    ):
        mock_alice.__version__ = "0.0.0"
        mock_logging.INFO = 20
        mock_logging.getLogger.return_value.handlers = []
        mock_build.return_value = ([], MagicMock(), geo)
        run_vumps.run(run_dir)
    return options


def _loaded(energies: list, *, converged: bool = False) -> SimpleNamespace:
    """Build a summary that `Summary.load` can return."""
    count = len(energies)
    return SimpleNamespace(
        energy=energies[-1],
        state=_Cell(bonds=[2, 2, 2, 2]),
        energies=list(energies),
        gradients=[1e-3] * count,
        discarded_weights=[1e-4] * count,
        converged=converged,
        n_iters=count,
        bond_dims=[2, 2, 2, 2],
    )


# ---------------------------------------------------------------------------
# Attempt directories
# ---------------------------------------------------------------------------

class TestAttemptDirectory:
    """Tests for `_resolve_attempt_dir`."""

    def test_first_attempt_is_01(self, tmp_path):
        from intraknot.algorithm.run_vumps import _resolve_attempt_dir
        path, name = _resolve_attempt_dir(tmp_path)
        assert name == "attempt_01"
        assert path == tmp_path / "main" / "attempts" / "attempt_01"

    def test_ignores_non_numeric_suffix(self, tmp_path):
        from intraknot.algorithm.run_vumps import _resolve_attempt_dir
        root = tmp_path / "main" / "attempts"
        root.mkdir(parents=True)
        (root / "attempt_backup").mkdir()
        (root / "attempt_01").mkdir()
        _, name = _resolve_attempt_dir(tmp_path)
        assert name == "attempt_02"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    """Option and engine checks that should fail before any tensor work."""

    def test_rejects_other_engine(self):
        from intraknot.algorithm.run_vumps import _EngineMismatch, _validate_config
        with pytest.raises(_EngineMismatch, match="engine"):
            _validate_config({"engine": "dmrg"})

    def test_rejects_unknown_key(self):
        from intraknot.algorithm.run_vumps import _validate_config
        with pytest.raises(ValueError, match="e_tol"):
            _validate_config({"engine": "vumps", "e_tol": 1e-8})

    def test_davidson_tol_must_be_below_grad_tol(self):
        from intraknot.algorithm.run_vumps import _validate_options
        opts = _options(davidson_tol=1e-8, grad_tol=1e-8)
        with pytest.raises(ValueError, match="davidson_tol"):
            _validate_options(opts)

    def test_env_window_minimum_is_two(self):
        from intraknot.algorithm.run_vumps import _validate_options
        with pytest.raises(ValueError, match="env_window"):
            _validate_options(_options(env_window=1))

    def test_max_bond_is_required(self):
        from intraknot.algorithm.run_vumps import _validate_options
        with pytest.raises(ValueError, match="max_bond"):
            _validate_options(_options(max_bond=None))

    def test_env_cache_false_means_memory(self, tmp_path):
        from intraknot.algorithm.run_vumps import _apply_env_cache
        opts = _options(env_cache_dir=False)
        _apply_env_cache(opts, tmp_path)
        assert opts.env_cache_dir is None

    def test_env_cache_rejects_shell_variables(self, tmp_path):
        from intraknot.algorithm.run_vumps import _apply_env_cache
        opts = _options(env_cache_dir="$SLURM_TMPDIR/cache")
        with pytest.raises(ValueError, match="env_cache_dir"):
            _apply_env_cache(opts, tmp_path)

    def test_relative_env_cache_is_anchored_at_the_run(self, tmp_path):
        from intraknot.algorithm.run_vumps import _apply_env_cache
        opts = _options(env_cache_dir="cache")
        _apply_env_cache(opts, tmp_path)
        assert opts.env_cache_dir == str(tmp_path / "cache")


# ---------------------------------------------------------------------------
# Shared checkpoint under main/
# ---------------------------------------------------------------------------

class TestFindResumeCheckpoint:
    """The live file wins, and a converged archive is not a resume source."""

    def test_none_when_nothing_is_saved(self, tmp_path):
        from intraknot.algorithm.run_vumps import _find_resume_checkpoint
        assert _find_resume_checkpoint(tmp_path) is None

    def test_live_checkpoint_is_preferred(self, tmp_path):
        from intraknot.algorithm.run_vumps import _find_resume_checkpoint
        main = tmp_path / "main"
        (main / "artifacts").mkdir(parents=True)
        (main / "vumps.ckpt").write_bytes(b"live")
        (main / "artifacts" / "state.ckpt").write_bytes(b"archived")
        assert _find_resume_checkpoint(tmp_path) == main / "vumps.ckpt"

    def test_unconverged_archive_is_used(self, tmp_path):
        from intraknot.algorithm import run_vumps
        archived = tmp_path / "main" / "artifacts" / "state.ckpt"
        archived.parent.mkdir(parents=True)
        archived.write_bytes(b"archived")
        loaded = _loaded([-0.4], converged=False)
        with patch.object(run_vumps.vumps.Summary, "load", return_value=loaded):
            found = run_vumps._find_resume_checkpoint(tmp_path)
        assert found == archived

    def test_converged_archive_is_not_a_resume_source(self, tmp_path):
        from intraknot.algorithm import run_vumps
        archived = tmp_path / "main" / "artifacts" / "state.ckpt"
        archived.parent.mkdir(parents=True)
        archived.write_bytes(b"archived")
        loaded = _loaded([-0.4], converged=True)
        with patch.object(run_vumps.vumps.Summary, "load", return_value=loaded):
            found = run_vumps._find_resume_checkpoint(tmp_path)
        assert found is None

    def test_finite_state_is_rejected(self, tmp_path):
        from intraknot.algorithm import run_vumps

        path = tmp_path / "vumps.ckpt"
        path.write_bytes(b"dmrg")
        loaded = SimpleNamespace(
            energy=-1.0, state=SimpleNamespace(N=4, bond_dims=[2]),
            energies=[-1.0], gradients=[1e-3], discarded_weights=[0.0],
            converged=False, n_iters=1, bond_dims=[2],
        )
        with (
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Summary, "load", return_value=loaded),
            pytest.raises(run_vumps._CheckpointIncompatible, match="iMPS"),
        ):
            run_vumps._load_summary(path, 4, 4)


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------

class TestRun:
    """One attempt, with Alice replaced by fakes."""

    def test_fresh_product_run_writes_shared_outputs(self, tmp_path):
        run_dir = tmp_path / "run"
        _write_config(run_dir)
        options = _run(run_dir)

        attempt = run_dir / "main" / "attempts" / "attempt_01"
        info = json.loads((attempt / "info.json").read_text())
        assert info["algorithm"] == "vumps"
        assert info["system_size"] == 4
        assert info["energy"] == pytest.approx(-0.44)
        assert info["energy_per_site"] == info["energy"]
        assert info["energy_unit_cell"] == pytest.approx(-1.76)
        assert info["converged"] is True
        assert info["n_iters"] == 2
        assert info["attempt_n_iters"] == 2
        assert info["gradient"] == pytest.approx(1e-9)

        with (run_dir / "main" / "conv.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [row["iteration"] for row in rows] == ["1", "2"]
        assert rows[0]["delta_energy"] == "nan"
        assert rows[-1]["converged"] == "True"
        assert "gradient" in rows[0]

        assert not (attempt / "restart.json").exists()
        assert options.checkpoint_dir == str(run_dir / "main")
        assert options.artifacts_dir == str(run_dir / "main" / "artifacts")
        assert not (run_dir / "main" / "vumps.ckpt").exists()
        assert not (run_dir / "main" / ".vumps.lock").exists()

        status = read_status(run_dir / "main" / "status.json")
        assert status.state == RunState.COMPLETED
        assert status.reason == FailureReason.CONVERGED

    def test_builds_the_hamiltonian_from_the_config_path(self, tmp_path):
        from intraknot.algorithm import run_vumps

        run_dir = tmp_path / "run"
        _write_config(run_dir)
        seen = {}

        def _capture(path):
            seen["path"] = path
            return ([], MagicMock(), SimpleNamespace(L=4))

        options = _options()
        summary = _summary()
        _Archive.loaded = None
        with (
            patch.object(run_vumps, "alice") as mock_alice,
            patch.object(run_vumps, "logging") as mock_logging,
            patch.object(run_vumps, "build_interaction", side_effect=_capture),
            patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
            patch.object(run_vumps, "load_space", return_value=(MagicMock(), {})),
            patch.object(run_vumps, "init_imps", return_value=_Cell()),
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Options, "from_toml", return_value=options),
            patch.object(run_vumps.vumps, "run", return_value=summary),
            patch.object(run_vumps.vumps, "Summary", _Archive),
        ):
            mock_alice.__version__ = "0.0.0"
            mock_logging.INFO = 20
            mock_logging.getLogger.return_value.handlers = []
            run_vumps.run(run_dir)
        assert seen["path"] == run_dir / "config.toml"

    def test_one_site_product_state_is_invalid(self, tmp_path):
        run_dir = tmp_path / "run"
        _write_config(run_dir)
        with pytest.raises(SystemExit):
            _run(run_dir, options=_options(scheme="1s"))
        status = read_status(run_dir / "main" / "status.json")
        assert status.state == RunState.INVALID
        assert status.reason == FailureReason.BAD_PARAMETERS
        assert status.restartable is False

    def test_not_converged_is_restartable(self, tmp_path):
        run_dir = tmp_path / "run"
        _write_config(run_dir)
        with pytest.raises(SystemExit):
            _run(run_dir, summary=_summary(converged=False))
        status = read_status(run_dir / "main" / "status.json")
        assert status.state == RunState.FAILED
        assert status.reason == FailureReason.NOT_CONVERGED
        assert status.restartable is True
        assert not (run_dir / "main" / ".vumps.lock").exists()

    def test_live_checkpoint_outranks_product_init(self, tmp_path):
        from intraknot.algorithm import run_vumps

        run_dir = tmp_path / "run"
        _write_config(run_dir)
        live = run_dir / "main" / "vumps.ckpt"
        live.parent.mkdir(parents=True)
        live.write_bytes(b"live")
        _Archive.loaded = _loaded([-0.30, -0.40])
        options = _options(n_iters=5)
        summary = _summary(converged=True, n_iters=1)
        summary.energies = [-0.44]
        summary.gradients = [1e-10]
        summary.discarded_weights = [1e-9]

        with (
            patch.object(run_vumps, "alice") as mock_alice,
            patch.object(run_vumps, "logging") as mock_logging,
            patch.object(run_vumps, "build_interaction",
                         return_value=([], MagicMock(), SimpleNamespace(L=4))),
            patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
            patch.object(run_vumps, "init_imps") as mock_init,
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Options, "from_toml", return_value=options),
            patch.object(run_vumps.vumps, "run", return_value=summary) as mock_run,
            patch.object(run_vumps.vumps, "Summary", _Archive),
        ):
            mock_alice.__version__ = "0.0.0"
            mock_logging.INFO = 20
            mock_logging.getLogger.return_value.handlers = []
            run_vumps.run(run_dir)

        mock_init.assert_not_called()
        assert mock_run.call_args[0][0] is _Archive.loaded.state
        assert options.n_iters == 3
        with (run_dir / "main" / "conv.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [row["iteration"] for row in rows] == ["3"]
        assert rows[0]["delta_energy"] == "4.000000e-02"
        info = json.loads(
            (run_dir / "main" / "attempts" / "attempt_01" / "info.json").read_text()
        )
        assert info["n_iters"] == 3
        assert info["attempt_n_iters"] == 1

    def test_unreadable_live_checkpoint_does_not_build_a_cell(self, tmp_path):
        from intraknot.algorithm import run_vumps

        run_dir = tmp_path / "run"
        _write_config(run_dir)
        live = run_dir / "main" / "vumps.ckpt"
        live.parent.mkdir(parents=True)
        live.write_bytes(b"truncated")
        _Archive.loaded = None

        with (
            patch.object(run_vumps, "alice") as mock_alice,
            patch.object(run_vumps, "logging") as mock_logging,
            patch.object(run_vumps, "build_interaction",
                         return_value=([], MagicMock(), SimpleNamespace(L=4))),
            patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
            patch.object(run_vumps, "init_imps") as mock_init,
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Options, "from_toml", return_value=_options()),
            patch.object(run_vumps.vumps, "run") as mock_run,
            patch.object(run_vumps.vumps, "Summary", _Archive),
        ):
            mock_alice.__version__ = "0.0.0"
            mock_logging.INFO = 20
            mock_logging.getLogger.return_value.handlers = []
            with pytest.raises(SystemExit):
                run_vumps.run(run_dir)

        mock_init.assert_not_called()
        mock_run.assert_not_called()
        status = read_status(run_dir / "main" / "status.json")
        assert status.state == RunState.INVALID
        assert status.reason == FailureReason.CHECKPOINT_INCOMPATIBLE
        assert status.restartable is False

    def test_product_init_ignores_an_unconverged_archive(self, tmp_path):
        from intraknot.algorithm import run_vumps

        run_dir = tmp_path / "run"
        _write_config(run_dir)
        archived = run_dir / "main" / "artifacts" / "state.ckpt"
        archived.parent.mkdir(parents=True)
        archived.write_bytes(b"archived")
        _Archive.loaded = _loaded([-0.30, -0.40])
        options = _options(n_iters=5)
        fresh = _Cell()

        with (
            patch.object(run_vumps, "alice") as mock_alice,
            patch.object(run_vumps, "logging") as mock_logging,
            patch.object(run_vumps, "build_interaction",
                         return_value=([], MagicMock(), SimpleNamespace(L=4))),
            patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
            patch.object(run_vumps, "load_space", return_value=(MagicMock(), {})),
            patch.object(run_vumps, "init_imps", return_value=fresh) as mock_init,
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Options, "from_toml", return_value=options),
            patch.object(run_vumps.vumps, "run", return_value=_summary()) as mock_run,
            patch.object(run_vumps.vumps, "Summary", _Archive),
        ):
            mock_alice.__version__ = "0.0.0"
            mock_logging.INFO = 20
            mock_logging.getLogger.return_value.handlers = []
            run_vumps.run(run_dir)

        mock_init.assert_called_once()
        assert mock_run.call_args[0][0] is fresh
        assert options.n_iters == 5

    def test_resume_reduces_the_budget_and_offsets_the_table(self, tmp_path):
        from intraknot.algorithm import run_vumps

        run_dir = tmp_path / "run"
        _write_config(run_dir, algorithm='init = "resume"\n')
        live = run_dir / "main" / "vumps.ckpt"
        live.parent.mkdir(parents=True)
        live.write_bytes(b"live")
        _Archive.loaded = _loaded([-0.30, -0.40])
        options = _options(n_iters=5)
        summary = _summary(converged=True, n_iters=1)
        summary.energies = [-0.44]
        summary.gradients = [1e-10]
        summary.discarded_weights = [1e-9]

        with (
            patch.object(run_vumps, "alice") as mock_alice,
            patch.object(run_vumps, "logging") as mock_logging,
            patch.object(run_vumps, "build_interaction",
                         return_value=([], MagicMock(), SimpleNamespace(L=4))),
            patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
            patch.object(run_vumps, "init_imps") as mock_init,
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Options, "from_toml", return_value=options),
            patch.object(run_vumps.vumps, "run", return_value=summary) as mock_run,
            patch.object(run_vumps.vumps, "Summary", _Archive),
        ):
            mock_alice.__version__ = "0.0.0"
            mock_logging.INFO = 20
            mock_logging.getLogger.return_value.handlers = []
            run_vumps.run(run_dir)

        mock_init.assert_not_called()
        mock_run.assert_called_once()
        assert options.n_iters == 3
        with (run_dir / "main" / "conv.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [row["iteration"] for row in rows] == ["3"]
        assert rows[0]["delta_energy"] == "4.000000e-02"
        info = json.loads(
            (run_dir / "main" / "attempts" / "attempt_01" / "info.json").read_text()
        )
        assert info["n_iters"] == 3
        assert info["attempt_n_iters"] == 1
        assert not (run_dir / "main" / "attempts" / "attempt_01" / "restart.json").exists()

    def test_converged_archive_starts_a_fresh_cell(self, tmp_path):
        from intraknot.algorithm import run_vumps

        run_dir = tmp_path / "run"
        _write_config(run_dir, algorithm='init = "resume"\n')
        archived = run_dir / "main" / "artifacts" / "state.ckpt"
        archived.parent.mkdir(parents=True)
        archived.write_bytes(b"archived")
        _Archive.loaded = _loaded([-0.44], converged=True)
        with (
            patch.object(run_vumps, "alice") as mock_alice,
            patch.object(run_vumps, "logging") as mock_logging,
            patch.object(run_vumps, "build_interaction",
                         return_value=([], MagicMock(), SimpleNamespace(L=4))),
            patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
            patch.object(run_vumps, "load_space", return_value=(MagicMock(), {})),
            patch.object(run_vumps, "init_imps", return_value=_Cell()) as mock_init,
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Options, "from_toml", return_value=_options()),
            patch.object(run_vumps.vumps, "run", return_value=_summary()) as mock_run,
            patch.object(run_vumps.vumps, "Summary", _Archive),
        ):
            mock_alice.__version__ = "0.0.0"
            mock_logging.INFO = 20
            mock_logging.getLogger.return_value.handlers = []
            run_vumps.run(run_dir)

        mock_init.assert_called_once()
        mock_run.assert_called_once()

    def test_resume_without_a_checkpoint_falls_back_to_random(self, tmp_path):
        from intraknot.algorithm import run_vumps

        run_dir = tmp_path / "run"
        _write_config(run_dir, algorithm='init = "resume"\n')
        with (
            patch.object(run_vumps, "alice") as mock_alice,
            patch.object(run_vumps, "logging") as mock_logging,
            patch.object(run_vumps, "build_interaction",
                         return_value=([], MagicMock(), SimpleNamespace(L=4))),
            patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
            patch.object(run_vumps, "load_space", return_value=(MagicMock(), {})),
            patch.object(run_vumps, "init_imps", return_value=_Cell()) as mock_init,
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Options, "from_toml", return_value=_options()),
            patch.object(run_vumps.vumps, "run", return_value=_summary()),
        ):
            mock_alice.__version__ = "0.0.0"
            mock_logging.INFO = 20
            mock_logging.getLogger.return_value.handlers = []
            run_vumps.run(run_dir)
        mock_init.assert_called_once()
        status = read_status(run_dir / "main" / "status.json")
        assert status.state == RunState.COMPLETED

    def test_engine_mismatch_is_invalid(self, tmp_path):
        run_dir = tmp_path / "run"
        _write_config(run_dir, algorithm='engine = "dmrg"\n')
        # The second engine key overrides the one written by _write_config
        # only if TOML keeps the last duplicate. Write the file outright.
        (run_dir / "config.toml").write_text(
            '[geometry]\nlattice = "chain"\nlx = 4\n'
            '[model]\ncategory = "bosonic"\nlabel = "Heisenberg"\n'
            'symmetry = "U1"\n'
            '[algorithm]\nengine = "dmrg"\n'
        )
        with pytest.raises(SystemExit):
            _run(run_dir)
        status = read_status(run_dir / "main" / "status.json")
        assert status.state == RunState.INVALID
        assert status.reason == FailureReason.BAD_PARAMETERS

    def test_out_of_memory_stays_restartable(self, tmp_path):
        import torch

        from intraknot.algorithm import run_vumps

        run_dir = tmp_path / "run"
        _write_config(run_dir)
        with (
            patch.object(run_vumps, "alice") as mock_alice,
            patch.object(run_vumps, "logging") as mock_logging,
            patch.object(run_vumps, "build_interaction",
                         return_value=([], MagicMock(), SimpleNamespace(L=4))),
            patch.object(run_vumps, "build_ihamiltonian", return_value=MagicMock()),
            patch.object(run_vumps, "load_space", return_value=(MagicMock(), {})),
            patch.object(run_vumps, "init_imps", return_value=_Cell()),
            patch.object(run_vumps, "iMPS", _Cell),
            patch.object(run_vumps.vumps.Options, "from_toml", return_value=_options()),
            patch.object(run_vumps.vumps, "run", side_effect=torch.OutOfMemoryError("oom")),
            pytest.raises(SystemExit),
        ):
            mock_alice.__version__ = "0.0.0"
            mock_logging.INFO = 20
            mock_logging.getLogger.return_value.handlers = []
            run_vumps.run(run_dir)
        status = read_status(run_dir / "main" / "status.json")
        assert status.reason == FailureReason.OUT_OF_MEMORY
        assert status.restartable is True

    def test_non_finite_energy_is_nan_detected(self, tmp_path):
        run_dir = tmp_path / "run"
        _write_config(run_dir)
        summary = _summary()
        summary.energy = float("nan")
        summary.energies = [float("nan"), float("nan")]
        with pytest.raises(SystemExit):
            _run(run_dir, summary=summary)
        status = read_status(run_dir / "main" / "status.json")
        assert status.reason == FailureReason.NAN_DETECTED
        assert status.restartable is False

    def test_second_launch_does_not_overwrite_status(self, tmp_path):
        import fcntl

        run_dir = tmp_path / "run"
        _write_config(run_dir)
        lock_path = run_dir / "main" / ".vumps.lock"
        lock_path.parent.mkdir(parents=True)
        with lock_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from intraknot.algorithm.run_vumps import run
            with pytest.raises(SystemExit):
                run(run_dir)
        assert not (run_dir / "main" / "status.json").exists()
        assert not (run_dir / "main" / "attempts").exists()
        assert lock_path.is_file()
