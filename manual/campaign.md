# `iknot campaign`

A campaign is a scientific grouping of related runs — typically a parameter study or a set of model variants sharing the same algorithm and resource settings. Every run belongs to exactly one campaign.

## Common workflow

```bash
# 1. Create the campaign directory.
iknot campaign create heisenberg_chi_scan --description "Bond-dimension scan, L=64 Heisenberg chain"

# 2. Edit the campaign's physics parameters and Slurm settings.
#    defaults.toml sets the baseline for every run in this campaign.
$EDITOR campaigns/heisenberg_chi_scan/defaults.toml
$EDITOR campaigns/heisenberg_chi_scan/slurm.toml

# 3. Activate the campaign so that subsequent commands target it by default.
iknot campaign activate heisenberg_chi_scan

# 4. Create and submit runs (see iknot run).
iknot run create chi128
iknot run create chi256

# 5. When done, deactivate to avoid accidentally targeting this campaign later.
iknot campaign deactivate
```

## Reference

### `iknot campaign create <CAMPAIGN_ID>`

Creates a new campaign directory under `campaigns/` and populates it with a standard skeleton.

#### Synopsis

```
iknot campaign create [OPTIONS] CAMPAIGN_ID
```

#### Options


| Option                  | Default     | Description                                           |
| ----------------------- | ----------- | ----------------------------------------------------- |
| `--description TEXT`    | `""`        | Human-readable description stored in `campaign.yaml`. |
| `--algorithm TEXT`      | `dmrg`      | Engine whose defaults seed `defaults.toml`.           |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaign subdirectories.         |
| `--machine PATH`        | `./configs` | Path to the `configs/` directory.                     |


#### Files created

```
campaigns/<CAMPAIGN_ID>/
├── campaign.yaml       # metadata: id, description, created timestamp
├── defaults.toml       # baseline physics/algorithm configuration for all runs
├── slurm.toml          # Slurm settings (copied from configs/slurm.toml)
├── runs.csv            # run registry: run_id, scan_id columns
├── notes.md            # free-form notes
├── logs/               # Slurm array job log files
└── algorithm/
    ├── algorithm.lock  # provenance tracking for all scripts in this directory
    ├── run_dmrg.py     # every bundled runner is copied, regardless of --algorithm
    └── run_xtrg.py
```

All bundled runners are installed because each run picks its engine through `[algorithm] engine` in its own `config.toml`; `--algorithm` only decides which engine's parameter block seeds `defaults.toml`. A campaign can therefore hold DMRG and XTRG runs side by side.

`**defaults.toml**` is the campaign's baseline scientific configuration. It is an Alice-compatible TOML file with up to three sections: `[geometry]`, `[model]`, and `[algorithm]`. When a run is created with `iknot run create`, the campaign's `defaults.toml` is merged with any per-run overrides to produce the run's `config.toml`. Edit `defaults.toml` after creating the campaign and before creating any runs to set the shared parameters for the whole parameter study.

`**slurm.toml**` is a verbatim copy of `configs/slurm.toml` at the time the campaign is created. Exec uses the machine file directly. Edit the campaign copy to set main job defaults for new runs (e.g. partition, walltime suited to the expected bond dimension).

---

### `iknot campaign activate <CAMPAIGN_ID>`

Sets `CAMPAIGN_ID` as the active campaign, so that `iknot run` and `iknot resume` commands that do not specify `--campaign` automatically target it.

#### Synopsis

```
iknot campaign activate CAMPAIGN_ID
```

Activation is recorded in `.iknot_state` (TOML file at the project root), which persists across shell sessions and is automatically excluded from git.

The command also prints instructions for setting the `INTRAKNOT_CAMPAIGN` environment variable in the current shell:

```
Active campaign set to: heisenberg_chi_scan

To also set the environment variable in this shell, run:
  export INTRAKNOT_CAMPAIGN=heisenberg_chi_scan
```

Setting the environment variable is optional. It takes precedence over `.iknot_state` when both are present, which is useful when running multiple terminal sessions that target different campaigns simultaneously.

---

### `iknot campaign deactivate`

Clears the active campaign from `.iknot_state`.

#### Synopsis

```
iknot campaign deactivate
```

If you also set the environment variable, clear it manually:

```bash
unset INTRAKNOT_CAMPAIGN
```

---

### `iknot campaign install <SOURCE>`

Fetch a script from a registered algorithm database and add it to the campaign's `algorithm/` directory as a managed entry.

#### Synopsis

```
iknot campaign install [OPTIONS] SOURCE
```

`SOURCE` is a source descriptor of the form `<db-name>:<path>`, e.g.:

```
intraknot-database:observables/spin_corr.py
```

#### Options

| Option | Default | Description |
| --- | --- | --- |
| `--as FILENAME` | (basename of source path) | Destination filename inside `algorithm/`. Only the basename of the source path is used by default; subdirectory structure is not preserved. |
| `--campaign TEXT` | active campaign | Campaign to install into. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaign subdirectories. |
| `--machine PATH` | `./configs` | Path to the `configs/` directory (for `registry.yaml`). |

#### What it does

1. Resolves `SOURCE` — either via `importlib.resources` for `intraknot:` sources or via an HTTP fetch for registered database sources.
2. Writes the file to `algorithm/<dest>`, creating subdirectories as needed.
3. Records the file as a **managed entry** in `algorithm.lock` with its SHA-256 digest and source descriptor.

Once installed, `iknot campaign sync` will track the file and notify you of upstream changes.

---

### `iknot campaign uninstall <FILENAME>`

Remove a script from the campaign's `algorithm/` directory and deregister it from `algorithm.lock`.

#### Synopsis

```
iknot campaign uninstall [OPTIONS] FILENAME
```

`FILENAME` is the script's filename inside `algorithm/`, e.g. `intrcmap_bfg.py`. It must be tracked in `algorithm.lock` (either managed or custom).

#### Options

| Option | Default | Description |
| --- | --- | --- |
| `--keep-file` | off | Deregister from `algorithm.lock` without deleting the file from disk. |
| `--campaign TEXT` | active campaign | Campaign to modify. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaign subdirectories. |

By default, the file is removed from disk and deregistered from `algorithm.lock`. Pass `--keep-file` to only remove the lock entry, leaving the file on disk as an untracked script.

---

### `iknot campaign sync [FILE ...]`

Synchronise managed algorithm scripts from their sources.

#### Synopsis

```
iknot campaign sync [OPTIONS] [FILE ...]
```

Without `FILE` arguments, all managed entries are checked. When one or more `FILE` arguments are given, only those entries are processed.

#### Options

| Option | Default | Description |
| --- | --- | --- |
| `--force` | off | Overwrite locally modified files instead of blocking. |
| `--yes`, `-y` | off | Accept all updates without prompting. |
| `--campaign TEXT` | active campaign | Campaign to sync. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaign subdirectories. |
| `--machine PATH` | `./configs` | Path to the `configs/` directory (for `registry.yaml`). |

#### Conflict policy

For each target file:

1. If the on-disk SHA-256 differs from the lock record, the file is **locally modified**. Without `--force`, sync is blocked for that file with a message explaining how to proceed (promote with `iknot campaign override`, or discard local changes with `--force`).
2. If the file is unmodified, the upstream SHA-256 is checked against the cached registry manifest. When it differs, the updated file is downloaded and you are prompted to confirm (skipped with `--yes`).

Files not listed in `algorithm.lock` are never touched.

---

### `iknot campaign override <FILENAME>`

Promote a managed script to **custom** (user-owned) status.

#### Synopsis

```
iknot campaign override [OPTIONS] FILENAME
```

#### Options

| Option | Default | Description |
| --- | --- | --- |
| `--campaign TEXT` | active campaign | Campaign to modify. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaign subdirectories. |

After promotion:

- The file is moved from `[managed]` to `[custom]` in `algorithm.lock`.
- `iknot campaign sync` will never touch the file automatically again.
- The on-disk file content is **not** modified.

Use this when you want to fork a managed script and apply local modifications without IntraKnot trying to overwrite them on the next sync.

---

### `iknot campaign add-script <FILENAME>`

Register an existing user-authored script as **custom** in `algorithm.lock`.

#### Synopsis

```
iknot campaign add-script [OPTIONS] FILENAME
```

`FILENAME` is a path relative to the campaign's `algorithm/` directory, e.g. `"my_observable.py"` or `"post_process/analyse.py"`. The file must already exist on disk.

#### Options

| Option | Default | Description |
| --- | --- | --- |
| `--campaign TEXT` | active campaign | Campaign to modify. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaign subdirectories. |

The file is added to the `[custom]` list in `algorithm.lock` so that sync commands know to leave it alone. Unlike `install`, this command does not download anything — it merely records pre-existing files that you authored yourself.

---

## Algorithm lock (`algorithm.lock`)

Every campaign's `algorithm/` directory contains an `algorithm.lock` TOML file that tracks the provenance of each script:

```
campaigns/<CAMPAIGN_ID>/
└── algorithm/
    ├── algorithm.lock      # provenance tracking file
    ├── run_dmrg.py         # managed entry (installed from intraknot package)
    ├── run_xtrg.py         # managed entry (installed from intraknot package)
    └── my_obs.py           # custom entry (user-authored)
```

The lock records two kinds of entries:

**Managed** scripts
: Installed from a known source (the `intraknot` package or a registered database). The stored SHA-256 digest lets `iknot campaign sync` detect upstream changes and local modifications without re-downloading the file.

**Custom** scripts
: User-authored scripts that IntraKnot never modifies or removes automatically.

The lock file is included in each run's frozen `algorithm/` snapshot, ensuring full reproducibility — every run carries a record of exactly which version of each script it used.

---

### `iknot campaign status`

Shows which campaign is currently active and where the setting was resolved from.

#### Synopsis

```
iknot campaign status
```

#### Output examples

When the campaign was set via `iknot campaign activate`:

```
Active campaign : heisenberg_chi_scan
Source (file)   : .iknot_state
```

When the campaign was set via the environment variable:

```
Active campaign : heisenberg_chi_scan
Source (env)    : $INTRAKNOT_CAMPAIGN
```

If no campaign is active:

```
No active campaign.
Use `iknot campaign activate <id>` to set one.
```

---

### `iknot campaign resume`

Iterates over every run listed in the campaign's `runs.csv` and resumes each one that is currently resumable (state is `failed` and `restartable` is `true`). Each resumed run gets a fresh Slurm script and, unless `--no-submit` is given, is resubmitted to the scheduler.

The scientific configuration (`config.toml`) of each run is never modified.

#### Synopsis

```
iknot campaign resume [OPTIONS]
```

#### Options

| Option | Default | Description |
|---|---|---|
| `--campaign TEXT` | active campaign | Campaign ID. |
| `--campaigns-root PATH` | `campaigns` | Parent directory for campaigns. |
| `--runs-root PATH` | `runs` | Parent directory for runs. |
| `--machine PATH` | `./configs` | Path to the `configs/` directory. |
| `--no-submit` | off | Create attempt directories without submitting to Slurm. |

#### Output example

```
  resumed: runs/chi256/main/attempts/attempt_02
  resumed: runs/chi512/main/attempts/attempt_03

Resumed 2 run(s).
```

If no resumable runs are found:

```
No resumable runs found.
```

#### Restartability

A run is resumable when **both** of the following are true in `main/status.json`:

- `state` is `failed`
- `restartable` is `true`

The `restartable` flag is set by the algorithm runner script. It is `true` only for failure modes where resubmitting the same configuration is safe:

| `reason` | Retryable | Notes |
|---|---|---|
| `timeout` | yes | The job ran out of walltime; extend it in `slurm.toml` if a longer attempt is warranted. A DMRG or VUMPS attempt killed mid-run leaves `main/dmrg.ckpt` or `main/vumps.ckpt`, which the next launch loads before consulting `init`. XTRG continues from `main/xtrg.ckpt` together with `main/thermal.ckpt`. |
| `out_of_memory` | yes | Job was killed by the OOM killer; increase `mem` in `slurm.toml` if needed. Resuming continues from the last checkpoint, as for `timeout`. |
| `scheduler_failure` | yes | Slurm node failure or preemption; resuming continues from the last checkpoint, as for `timeout`. |
| `checkpoint_missing` | yes | The expected checkpoint was not found. XTRG and VUMPS record the attempt as `invalid` and not restartable when the named file was never written, since resubmitting the same configuration would fail again. |
| `not_converged` | yes | DMRG or VUMPS exhausted its sweep or iteration budget before meeting the convergence tolerance. A clean return leaves `main/artifacts/state.ckpt`, and `init = "resume"` continues from that archive. |
| `not_finished` | yes | XTRG-specific (currently unreachable): cooling schedule ended without completing all `n_steps`; resume to continue cooling from the last checkpoint. |
| `max_sweeps_reached` | no | DMRG-specific: sweep budget exhausted; increase `max_sweeps` in `config.toml`. Does not apply to XTRG. |
| `bad_parameters` | no | Configuration error; fix `config.toml` and create a new run instead. |
| `checkpoint_incompatible` | no | The saved checkpoint cannot be continued: a VUMPS state that is not an iMPS of this cell, or an XTRG `thermal.ckpt` whose `tau_0` or step index disagrees with `config.toml`. Correct the checkpoint or the configuration before submitting again. |
| `nan_detected` | no | Numerical instability during DMRG, VUMPS, or XTRG. The parameters have to be changed before another attempt is worth submitting. |
| `linear_algebra_error` | no | Low-level linear algebra failure; requires investigation. |

---

## Active-campaign resolution order

Commands that accept a `--campaign` option resolve the campaign as follows when the option is omitted:

1. `INTRAKNOT_CAMPAIGN` environment variable.
2. `active_campaign` key in `.iknot_state` at the project root.
3. `None` — the command errors with a message asking you to specify a campaign.
