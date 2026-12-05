# `iknot run`

A run is one simulation case, usually one parameter point. Each run has its own directory with a frozen configuration, a Slurm script, and a log of all execution attempts. Runs are registered in one or more campaigns' `runs.csv` files and carry a unique UUID that is independent of any campaign.

## Common workflows

### Single run

```bash
iknot campaign activate heisenberg_chi_scan

# Create a run with an explicit name, then edit its parameters if needed.
iknot run create chi128
$EDITOR runs/chi128/config.toml   # optional: fine-tune physics config
$EDITOR runs/chi128/slurm.toml    # optional: adjust walltime / memory

# Submit to Slurm, or run locally without Slurm.
iknot run submit chi128
iknot run start  chi128           # local alternative (workstation / CI)

# After the job completes, run a follow-up analysis script.
iknot run exec compute_sf chi128
```

### Parameter scan

```bash
iknot campaign activate heisenberg_chi_scan

# Create one run per value of max_bond (cartesian product across --set keys).
# All runs are tagged with scan_id=chi_study.
iknot run create --scan chi_study --set algorithm.max_bond=64,128,256,512
# → runs/dmrg_heisenberg_chain_len=20_max_bond=64_a3f7b291/
# → runs/dmrg_heisenberg_chain_len=20_max_bond=128_c91d4e02/
# → runs/dmrg_heisenberg_chain_len=20_max_bond=256_7fb83a10/
# → runs/dmrg_heisenberg_chain_len=20_max_bond=512_e204dc58/

# Submit all runs in the scan at once.
iknot run submit --scan chi_study

# Resubmit only the failed ones (status is read live from each run's main/status.json).
iknot run submit --scan chi_study --status failed
```

`create`, `submit`, and `start` are engine-agnostic — the same commands work unchanged for an XTRG campaign, sweeping XTRG-specific keys instead:

```bash
iknot run create --scan beta_study --set algorithm.tau_0=0.01,0.02,0.04
```

### Auto-named single run

```bash
# Omit RUN_ID and use --set; the run ID is derived from the config and overridden keys.
iknot run create --set algorithm.max_bond=128 --set geometry.lx=40
# → runs/dmrg_heisenberg_chain_len=40_max_bond=128_a3f7b291/

iknot run submit dmrg_heisenberg_chain_len=40_max_bond=128_a3f7b291
```

## Reference

### `iknot run create [RUN_ID]`

Creates a new run directory and registers the run in the campaign's `runs.csv`.

There are two modes of operation:

**Explicit-name mode**: provide a positional `RUN_ID`. Optionally supply `--config` to override specific parameters. A UUID is generated and stored in `manifest.yaml` even when the name is user-supplied.

**Auto-name mode**: omit `RUN_ID` and use `--set section.key=value` instead. The run ID is derived from the merged configuration and the explicitly overridden keys. When a `--set` value contains comma-separated entries (e.g. `algorithm.max_bond=64,128,256`), one run is created per combination (cartesian product across all multi-valued keys) and `--scan` is required.

Run ID format:

```
<engine>_<model_label>_<lattice_descriptor>[_<key1>=<val1>_<key2>=<val2>]_<uuid8>
```

- `engine` — algorithm engine from `[algorithm] engine`, lower-case (e.g. `dmrg`); it also selects the runner script that executes the run
- `model_label` — model label from config, lower-case (e.g. `heisenberg`)
- `lattice_descriptor` — geometry-aware size descriptor:
  - 1-D: `<lattice>_len=<lx>` (e.g. `chain_len=20`)
  - 2-D: `<lattice>_cell=<lx>x<ly>` (e.g. `square_cell=8x8`, `kagome_cell=6x6`)
- Override pairs are sorted alphabetically; floats use `g`-format.
- `uuid8` — first 8 hex characters of a UUID4 generated at creation time.

#### Synopsis

```
iknot run create [OPTIONS] [RUN_ID]
```

#### Options

| Option | Default | Description |
|---|---|---|
| `--config PATH` | CWD `config.toml` → none | Per-run TOML override file. Mutually exclusive with `--set`. |
| `--set SECTION.KEY=VALUE` | — | Override a campaign default. Repeatable. Comma-separate values for a scan. Mutually exclusive with `RUN_ID` and `--config`. |
| `--scan SCAN_ID` | — | Tag all created runs with this scan identifier. Required when any `--set` value contains multiple entries. |
| `--campaign TEXT` | active campaign | Campaign ID. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaigns. |
| `--runs-root PATH` | `runs` | Parent directory for runs. |
| `--machine PATH` | `./configs` | Path to the `configs/` directory. |

#### Files created

```
runs/<RUN_ID>/
├── manifest.yaml           # run identity: id, uuid, algorithm, created timestamp
├── config.toml             # scientific configuration (merged from campaign defaults)
├── slurm.toml              # Slurm settings (copied from campaign's slurm.toml)
├── initial.ckpt            # symlink → campaigns/<id>/initial.ckpt (only when init="ckpt")
├── algorithm/
│   ├── run_dmrg.py         # runner scripts (copied from campaign)
│   ├── run_vumps.py
│   └── run_xtrg.py         # the one matching [algorithm] engine is executed
└── main/
    ├── status.json         # initial state: {"state": "pending", ...}
    ├── attempts/           # one subdirectory per execution attempt
    └── logs/               # Slurm output and error logs
```

**`config.toml`** is the run's scientific configuration. It is produced by merging the campaign's `defaults.toml` with any per-run overrides: run-level keys take precedence over campaign defaults at every section (`[geometry]`, `[model]`, `[algorithm]`, `[plugin]`). Edit `config.toml` after the run is created to set parameter values that differ from the campaign baseline — for example, to vary the bond dimension `chi` across the parameter study.

#### Initial state

DMRG and VUMPS build the starting state by one protocol. XTRG does not take part in it; what it does instead is described in XTRG specialties, after the notes that belong only to DMRG or to VUMPS.

A live checkpoint left by an attempt that was killed mid-run is loaded before `init` is consulted: `main/dmrg.ckpt` for DMRG, `main/vumps.ckpt` for VUMPS. The sweep or iteration budget is reduced by the count stored in that file, and `conv.csv` continues from the energy recorded there. An unreadable checkpoint fails the attempt. `init` applies only when no live checkpoint is present.

| Value | Description |
|---|---|
| `"product"` | A deterministic state of bond dimension 1. |
| `"random"` | A random state of width `max_bond`. |
| `"resume"` | The state in `main/artifacts/state.ckpt`, after a clean return that did not converge. The remaining budget is reduced by the count stored there. A converged archive is left in place. If no usable archive is present, the attempt warns and builds a random state instead. |
| `"ckpt"` | The state alone, from `init_ckpt`, or from `initial.ckpt` in the run directory when `init_ckpt` is absent. The sweep or iteration count starts again at zero. |

When `init = "ckpt"`, the checkpoint is resolved as follows:

1. If `init_ckpt` is set (an absolute or relative path), that file is used directly.
2. Otherwise, the runner looks for `initial.ckpt` in the run root directory (same directory as `config.toml`).

When `iknot run create` is called and `init = "ckpt"` is active without an explicit `init_ckpt`, a relative symlink `initial.ckpt → ../../campaigns/<id>/initial.ckpt` is automatically created in the run directory so that all runs in the campaign share a single initial state placed at the campaign root.

```toml
[algorithm]
init         = "ckpt"

# Optional: override the default initial.ckpt location.
# init_ckpt  = "/path/to/some/other/run/state.ckpt"
```

The files under `main/` are shared by every attempt of the run:

| File | Role |
|---|---|
| `dmrg.ckpt` or `vumps.ckpt` | Written after every sweep or iteration and removed on any clean return. Present only when a previous attempt was killed mid-run; the next attempt loads it before consulting `init`. |
| `artifacts/state.ckpt` | Final summary, written on every clean return, whether or not the run converged. Continuing from an unconverged copy requires `init = "resume"`. |
| `conv.csv` | Running record of the calculation, appended across attempts. Sweep or iteration numbers are offset by the count stored in the checkpoint being resumed. DMRG writes the energy, its change, and the discarded weight; VUMPS writes the energy per site and the gradient as well. |

The count stored in a checkpoint is the number of sweeps or iterations performed by the call that wrote it. On resumption that count is subtracted from `n_sweeps` or `n_iters`.

#### DMRG specialties

DMRG searches for the ground state of a finite MPS, and its budget is `[algorithm] n_sweeps`. A product state is the usual starting point for two-site or CBE DMRG. When `init` is omitted, the runner builds a random MPS.

##### `target_qn` — right-boundary quantum number

For `init = "product"` or `init = "random"`, the optional `target_qn` key pins the right-boundary charge of the initial MPS to a chosen quantum-number sector. Alice's `init_mps` raises `ValueError` when the requested sector is unreachable for the given chain length and physical space.

When `target_qn` is omitted, Alice defaults to the vacuum charge (total charge zero), which is correct for even-length chains at half-filling / zero magnetization. For **odd-length chains** (e.g. a 3×3 Kagome lattice with L = 27 sites), the zero-charge sector does not exist and `target_qn` must be set explicitly.

```toml
[algorithm]
init       = "random"

# Spin-½ U1 — odd L, target Sz = −½  (Alice charge convention: 2Sz = −1)
target_qn  = -1

# Band U1,U1 — odd L, target N=13 electrons, Sz = 0
# target_qn = [-1, 0]
```

The value must match Alice's internal charge convention for the active symmetry group:

| Symmetry | Type | Meaning |
|---|---|---|
| `U1` (Spin, Ferm) | integer | `2 × Sz` or `2N − L` |
| `SU2` | integer | total spin `S` in units of ½ |
| `U1,U1` / `Z2,U1` | array of 2 integers | `[charge, spin]` components |
| `U1,SU2` / `Z2,SU2` | array of 2 integers | `[charge, S_in_half_units]` |

`target_qn` does not apply once the state is taken from a checkpoint, whether that is `init = "ckpt"`, `init = "resume"`, or a live `dmrg.ckpt`. The loaded MPS keeps the charge it already carries.

#### VUMPS specialties

VUMPS finds the ground state of one repeated cell of an infinite MPS. `geometry.lx` is the number of sites in that cell, and `bcx = "IBC"` keeps the bond that leaves the last site and enters the next copy. The budget is `[algorithm] n_iters`, and `scheme` is `"1s"`, `"2s"`, or `"1sp"`. `"product"` is the default. A one-site scheme cannot grow a cell of width 1, so `"product"` together with `scheme = "1s"` is rejected. When `init_bond` is set, a random cell uses that width instead of `max_bond`. `init = "ckpt"` must name an iMPS of this cell; a finite MPS is rejected.

`main/.vumps.lock` is an exclusive lock held for the duration of the attempt and removed when the attempt returns. A second launch that finds it held exits without writing status. An unexpected kill can leave the empty file in place; the lock is released with the process, so the following launch can acquire it.

#### XTRG specialties

XTRG has no `init` key: a fresh attempt builds `ρ(τ₀)` from `[algorithm] tau_0` via a Taylor expansion and cools it for a fixed `n_steps` doubling steps to `β_max = 2^n_steps × τ₀`. Because the schedule length is fixed rather than convergence-driven, resumption is automatic rather than configured — `run_xtrg.py` always checks for it, with no `init = "resume"` equivalent to opt into.

`checkpoint_dir` is set to `main/` and `artifacts_dir` to `main/artifacts/`. Both are shared across every attempt of the run, so each checkpoint already lies where the next attempt will look for it. Alice treats any archived `main/artifacts/step_XX.ckpt` as a valid restart point, and the runner takes its starting state from the first of the following that applies:

| Candidate | Situation |
|---|---|
| `artifacts/step_XX.ckpt` named by `resume_from_step` | Re-cooling a segment under changed options |
| `main/xtrg.ckpt` | A previous attempt was interrupted mid-schedule |
| Highest `artifacts/step_XX.ckpt` at or below `n_steps` | A previous attempt finished a shorter schedule |
| Nothing | First attempt: `ρ(τ₀)` is built via Taylor expansion |

The β / log Z / discarded-weight history of the steps already taken is recovered from `main/thermal.ckpt` in all three resuming cases. `info.json` records which candidate was used as `start_step` and `resumed_from`.

```
runs/<RUN_ID>/main/
├── xtrg.ckpt            # latest rho snapshot; deleted on successful completion
├── thermal.ckpt         # beta / log Z / discarded-weight history so far
├── artifacts/
│   └── step_XX.ckpt     # one archive per step, each a valid restart point
└── attempts/
    ├── attempt_01/      # left xtrg.ckpt behind if interrupted mid-schedule
    └── attempt_02/      # resumes from main/xtrg.ckpt automatically
```

##### Cooling an already-finished run further

Raise `n_steps` in the run's `config.toml` and submit the run again with `iknot run submit`: the cooling continues from the newest archived step instead of restarting at τ₀. Two constraints apply.

- `n_steps` counts cooling steps from τ₀, so it is the absolute step index to stop at. Going from 12 to 16 adds four doublings, not sixteen. A value *below* the archived steps is not an error — it shortens the schedule, and the run stops where it is asked to.
- `tau_0` must keep the value the run started with, since it anchors the whole β grid. Changing it ends the attempt as `invalid` with reason `checkpoint_incompatible` rather than producing a series whose temperatures do not match their own `tau_0`.

This only works if the run archived artifacts in the first place (`save_artifacts`, on by default). A run with a `thermal.ckpt` but no archive can only be recomputed from τ₀, and the runner logs a warning saying so rather than doing it silently.

##### Re-cooling a segment at different options

To redo steps a previous attempt already covered — the last few were under-converged and deserve a larger `max_bond`, say — set `resume_from_step` to the step to restart from, alongside the changed options:

```toml
[algorithm]
resume_from_step = 12     # restart from artifacts/step_12.ckpt
n_steps          = 16
max_bond         = 512    # the reason for redoing steps 13-16
```

`resume_from_step` outranks `main/xtrg.ckpt`, so it also overrides ordinary interrupted-run resumption; naming a step that was never archived ends the attempt as `invalid` with reason `checkpoint_missing`. Alice recomputes every step past the restart point, overwriting both the later `thermal.ckpt` entries and their `step_XX.ckpt` archives, so one `thermal.ckpt` can end up merging segments computed under different options with no marker at the junction. While the continuation is in flight the runner keeps the superseded series as `main/thermal_old.ckpt`, removing it only once the replacement history is written and validated; copy the run directory beforehand if the original series is worth keeping as data.

Both workflows edit a run's `config.toml` after creation, which is otherwise discouraged: the physics of the run does not change, only how far down in temperature it goes and at what accuracy. Note that `iknot run resume` is a different mechanism, and still applies only to runs that *failed*.

#### Custom physics via `[plugin]`

The `[plugin]` section lets you replace any of Alice's four built-in pipeline stages with a callable loaded from an external Python file. This is Alice's extension mechanism for non-standard lattice geometries, interaction maps, physical spaces, or Hamiltonians.

| Key | Stage replaced | Callable signature |
|---|---|---|
| `geometry` | Geometry constructor | `(geo_cfg: dict) -> Geometry` |
| `intrcmap` | Interaction-map builder | `(geo: Geometry) -> List[Interaction]` |
| `space` | Physical-space (operator-set) factory | `(model_cfg: dict) -> Tuple[Index, dict]` |
| `model` | Model (coupling + tensor) builder | `(interactions, geo, model_cfg) -> None` |

Each value is a `"path/to/file.py:function_name"` plugin spec. Relative paths are resolved against the run's `algorithm/` directory.

```toml
[plugin]
# Replace only the model stage; all other stages use Alice's built-ins.
model = "algorithm/my_hubbard.py:build_model"
```

All four keys are optional and independent: specify only the stages you want to override. Entries in `[plugin]` take precedence over Alice's built-in dispatch tables but are overridden by any callable passed directly to `build_interaction` at the Python API level.

**`slurm.toml`** is a copy of the campaign's `slurm.toml`. Edit it here for single-run submit and resume overrides (e.g. a longer walltime for a larger bond dimension) without affecting other runs in the campaign.

---

### `iknot run submit [RUN_ID]`

Writes `main/submit.slurm` from the run's `slurm.toml` and submits it to the Slurm scheduler with `sbatch`. The assigned job ID is recorded in `main/job_id.txt`.

The script invokes `algorithm/run_<engine>.py`, where `engine` comes from `[algorithm] engine` in the run's `config.toml`. Submission fails immediately if that runner is not present in the run's `algorithm/` directory.

Provide either a positional `RUN_ID` to submit a single run, or `--scan` to submit all runs belonging to a scan (optionally filtered by `--status`).

#### Synopsis

```
iknot run submit [OPTIONS] [RUN_ID]
```

#### Options

| Option | Default | Description |
|---|---|---|
| `--scan SCAN_ID` | — | Submit all runs with this scan ID. Mutually exclusive with `RUN_ID`. |
| `--status STATUS` | — | When `--scan` is given, restrict to runs with this status (e.g. `pending`, `failed`). |
| `--campaign TEXT` | active campaign | Campaign ID. Required when `--scan` is used and no campaign is active. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaigns. |
| `--runs-root PATH` | `runs` | Parent directory for runs. |
| `--machine PATH` | `./configs` | Path to the `configs/` directory. |

---

### `iknot run start [RUN_ID]`

Writes `main/submit.slurm` and executes it directly with `sh` on the local machine, without requiring a Slurm daemon. `SLURM_JOB_ID` is set to `local` and `SLURM_NODELIST` to `localhost` so the runner script works without modification.

Use this command on workstations or in CI environments where Slurm is not available.

Provide either a positional `RUN_ID` to start a single run, or `--scan` to start all runs belonging to a scan (optionally filtered by `--status`).

#### Synopsis

```
iknot run start [OPTIONS] [RUN_ID]
```

#### Options

| Option | Default | Description |
|---|---|---|
| `--scan SCAN_ID` | — | Start all runs with this scan ID. Mutually exclusive with `RUN_ID`. |
| `--status STATUS` | — | When `--scan` is given, restrict to runs with this status (e.g. `pending`, `failed`). |
| `--campaign TEXT` | active campaign | Campaign ID. Required when `--scan` is used and no campaign is active. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaigns. |
| `--runs-root PATH` | `runs` | Parent directory for runs. |
| `--machine PATH` | `./configs` | Path to the `configs/` directory. |

---

### `iknot run resume <RUN_ID>`

Creates the next attempt for a failed run and optionally resubmits it to Slurm. The scientific configuration (`config.toml`) is never modified; only the execution infrastructure is recreated.

Before resuming, the command reads `main/status.json` and verifies that the run is resumable: `state` must be `failed` and `restartable` must be `true`. If either condition is not met, the command exits with an error and no files are modified.

See `iknot campaign resume` for the full table of failure reasons and their restartability.

#### Synopsis

```
iknot run resume [OPTIONS] RUN_ID
```

#### Options

| Option | Default | Description |
|---|---|---|
| `--runs-root PATH` | `runs` | Parent directory for runs. |
| `--machine PATH` | `./configs` | Path to the `configs/` directory. |
| `--no-submit` | off | Create the attempt directory and write the Slurm script without calling `sbatch`. |

#### Attempt directory layout

Each resumption writes a fresh `main/submit.slurm`. The runner creates the next numbered attempt directory when the job starts:

```
runs/<RUN_ID>/main/
├── status.json
├── current -> attempts/attempt_02   # updated symlink
├── job_id.txt                       # updated with new Slurm job ID
├── submit.slurm                     # regenerated from slurm.toml
├── logs/
└── attempts/
    ├── attempt_01/                  # previous (failed) attempt
    └── attempt_02/                  # newly created attempt
```

---

### `iknot run exec <SCRIPT_NAME> <RUN_ID>`

Runs a follow-up (exec) script against a completed run. Exec jobs are bespoke Python scripts for post-processing, measurement, or analysis that depend on the run's output (e.g. computing a structure factor or entanglement spectrum from a converged DMRG ground state, or a thermal expectation value from an XTRG cooling trajectory).

#### Synopsis

```
iknot run exec [OPTIONS] SCRIPT_NAME RUN_ID
```

#### Options

| Option | Default | Description |
|---|---|---|
| `--runs-root PATH` | `runs` | Parent directory for runs. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaigns. |
| `--campaign TEXT` | active campaign | Campaign ID. |
| `--machine PATH` | `./configs` | Path to the `configs/` directory. |
| `--local` | off | Run with `sh` instead of submitting to Slurm. |
| `--attempt TEXT` | none | Pin the exec script to a specific attempt (e.g. `attempt_01`). Only effective with `--local`; passed to the script as the `IKNOT_ATTEMPT` environment variable. |
| `--delete` | off | Delete the exec slot and the promoted script instead of running anything. See [Deleting an exec job](#deleting-an-exec-job). |
| `--yes`, `-y` | off | Skip the confirmation prompt when `--delete` is given. |

#### Script search path

`SCRIPT_NAME` is the script filename without the `.py` extension (e.g. `compute_sf`). The script is located by searching in order:

1. `runs/<RUN_ID>/algorithm/<SCRIPT_NAME>.py` — a run-specific override already promoted to the run directory.
2. `campaigns/<CAMPAIGN_ID>/algorithm/<SCRIPT_NAME>.py` — the campaign's shared script.
3. The `intraknot` package — bundled scripts distributed with IntraKnot.

Exec reads account and mail settings from `[basic]` and resources from `[exec]` in the machine’s `slurm.toml`. It never reads or writes `runs/<RUN_ID>/slurm.toml`. Use `--machine DIR` to select the directory containing `paths.toml` and `slurm.toml` (default `./configs`).

The machine Slurm file is required even with `--local`. IntraKnot validates it before copying a script into `runs/<RUN_ID>/algorithm/` or creating an exec slot. It writes `runs/<RUN_ID>/exec/<SCRIPT_NAME>/submit.slurm` and submits with `sbatch` or runs the script with bash for `--local`.

**Promotion only happens once.** The copy into `runs/<RUN_ID>/algorithm/` is skipped if that file already exists, and the search path checks the run directory *before* the campaign directory. This means that once a script has been promoted to a run, editing the campaign-level (or package) copy has no effect on that run — `iknot run exec` keeps using the stale run-level copy. Either edit `runs/<RUN_ID>/algorithm/<SCRIPT_NAME>.py` directly, or delete it first (see below) so it gets re-promoted from the campaign.

#### Output layout

```
runs/<RUN_ID>/exec/<SCRIPT_NAME>/
├── submit.slurm
├── logs/               # Slurm output and error logs
└── status.json         # written by the script on completion
```

#### Deleting an exec job

```
iknot run exec <SCRIPT_NAME> <RUN_ID> --delete [--yes]
```

Removes `runs/<RUN_ID>/exec/<SCRIPT_NAME>/` (including `logs/`, `status.json`, and `job_id.txt`) and the promoted script `runs/<RUN_ID>/algorithm/<SCRIPT_NAME>.py`. This is the way to un-stick a run-level override: after deleting, the next `iknot run exec <SCRIPT_NAME> <RUN_ID>` re-promotes the script from the campaign (or package).

- Prompts for confirmation unless `--yes` is given.
- `--delete` cannot be combined with `--local` or `--attempt`.
- If neither the exec slot nor the promoted script exists, the command is a no-op (prints "Nothing to delete" and exits 0).

---

### `iknot run delete <RUN_ID>`

Deregisters a run from a campaign's `runs.csv`. By default the run directory is preserved on disk.

#### Synopsis

```
iknot run delete [OPTIONS] RUN_ID
```

#### Options

| Option | Default | Description |
|---|---|---|
| `--campaign TEXT` | active campaign | Campaign ID. Used only without `--delete-dir`. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaigns. |
| `--runs-root PATH` | `runs` | Parent directory for runs. |
| `--delete-dir` | off | Remove the run from **every** campaign's `runs.csv`, then delete the run directory from disk. |
| `--yes` / `-y` | off | Skip the confirmation prompt when `--delete-dir` is given. |

Without `--delete-dir`, only the single active (or specified) campaign's `runs.csv` registration is removed. The directory and all its data remain intact, and the run can be re-registered by editing `runs.csv` directly.

With `--delete-dir`, every campaign under `--campaigns-root` is scanned and the run is removed from each one before the directory is deleted. This is the correct way to fully destroy a run that belongs to multiple campaigns.
