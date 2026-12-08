# Venmo cash-out queuing model

SYS 3062 (Discrete Event Simulation) queuing lab project: a discrete-event simulation of Venmo cash-outs, written in Python with SimPy.

**Research question.** How does the 1-hour window on standard_arrivals affect **(1) time_to_funds and (2) revenue from upgrades**, in the **regular transfer_regime** compared with the **holiday transfer_regime**?

The metrics that answer it (Q1 i–vii, Q2 i–vi) are defined in [`documentation/research_questions_and_metrics.md`](documentation/research_questions_and_metrics.md).

> **Inputs are not yet researched.** The defaults in `inputs/config.py` are stand-in values. Results are illustrative until they are replaced.

## Specification

This README covers how to run the code. The model itself is specified in `documentation/`:

| File | Contents |
|---|---|
| [`model_assumptions.txt`](documentation/model_assumptions.txt) | The conceptual model: assumptions A01–A41. |
| [`research_questions_and_metrics.md`](documentation/research_questions_and_metrics.md) | The research question and the exact definition of each metric. |
| [`jargon.txt`](documentation/jargon.txt) | The project vocabulary. Code and documents use these names. |
| [`code_architecture.md`](documentation/code_architecture.md) | The full code specification: every file and function, and the TransferTable schema. |
| [`test_conditions.md`](documentation/test_conditions.md) | The six verification tests, with expected values and tolerances. |
| [`venmo_queuing_diagram_simple.png`](documentation/venmo_queuing_diagram_simple.png) | The routing network the model follows. |

## Repository layout

Run every command from the repository root.

```
README.md, CLAUDE.md, environment.yml
documentation/        specification (see above)
inputs/               everything a run reads in
  config.py           Config: the default for every input, tagged with its A-number
  studies/            one JSON file per experiment (smoke, pilot, main, sensitivity_*)
venmo_sim/            the simulation package
tests/                the six verification tests
slurm/main.sbatch     Slurm job-array script
results/              outputs, one folder per study (gitignored)
```

## Software architecture

![Routing network](documentation/venmo_queuing_diagram.png)

One replication simulates one week of one combination (design_regime × transfer_regime):

```
inputs/studies/<name>.json
  └─ experiment ── builds a Config per (variant, combination) from inputs/config.py + overrides
       └─ week.simulate
            ├─ arrivals   NHPP arrivals; draws every per-transfer random value at birth
            ├─ model      SimPy: one process per transfer, walking the diagram
            └─ status_at  sets each transfer's status at t_end
       └─ metrics ── one summary row (Q1 and Q2 metrics)
       └─ io ─────── writes Parquet to results/<name>/
  analysis ── confidence intervals and paired differences across replications
```

| Module | Role |
|---|---|
| `inputs/config.py` | `Config` (frozen dataclass of every input), `build_combination`, `validate`, `config_hash` |
| `calendar.py` | rate_table, banking days, receipt_day, release and settlement times |
| `derived.py` | Quantities computed from inputs: decision rates, upgrade multiplier, staffing c_m |
| `rng.py` | Random streams from one SeedSequence tree |
| `table.py` | `TransferTable`: NumPy arrays, one row per transfer, in t0 order |
| `arrivals.py` | Creates the table and every random draw |
| `routing.py` | Routers R1–R5 and `group_of`, as pure functions |
| `model.py`, `week.py` | The SimPy model (manual_review pool, ach_gate) and one-week runs |
| `eventlog.py` | Optional event log for verification runs |
| `metrics.py`, `io.py` | Metrics from a finished table; reading studies and writing results |
| `experiment.py`, `analysis.py` | Command-line entry points |

Three rules hold throughout:
- Each TransferTable column has exactly one writer.
- Only `arrivals.py` draws random numbers. Replication r therefore uses the same random values in all four combinations (common random numbers), which makes the paired differences meaningful.
- No numbers are hard-coded in model logic. Every input is a field of `Config`.

## Inputs

**Defaults.** `inputs/config.py` gives every input a default, with its A-number and evidence basis. Times are in hours, and clock times are hours past midnight ET. Simulation time is hours since t_start (Friday 17:00 ET), with t_end = 168.

**Studies.** A study file in `inputs/studies/` defines one experiment. It lists only what differs from the defaults:

```json
{
  "name": "main",
  "base_seed": 20261130,
  "replications": 10,
  "combinations": "all",
  "overrides": {},
  "variants": [],
  "horizon_hours": 168,
  "save_tables": false,
  "event_log": false,
  "check_invariants": false
}
```

| Key | Meaning |
|---|---|
| `name` (required) | Results folder: `results/<name>/` |
| `replications` (required) | R, replications per combination |
| `base_seed` | Root of the seed tree. Replication r uses the same seeds in every combination. |
| `combinations` | `"all"`, or a list of `[design_regime, transfer_regime]` pairs |
| `overrides` | `{Config field: value}` applied to every run |
| `variants` | A list of override sets, each run as its own full experiment (used for sensitivity runs). `[]` means one variant. |
| `horizon_hours` | Simulated hours, in (0, 168] |
| `save_tables`, `event_log` | Also write each run's TransferTable or event log (large; for inspection) |
| `check_invariants` | Check the table's consistency after each run (slower) |

`base_seed` and `horizon_hours` go at the top level, not in `overrides`. Override keys must be `Config` field names, and values are validated when the study loads. `day_of_week_factor` may be a `{"Mon": …, "Sun": …}` object.

A study runs variants × combinations × R tasks. Task number = combination_index × R + rep, so a study's R is never changed in place: the pilot is its own study.

| Study | Purpose |
|---|---|
| `smoke.json` | 24 h horizon, R = 2. Checks the pipeline end to end; never a finding. |
| `pilot.json` | Full week, R = 10. Its paired differences determine R for `main`. |
| `main.json` | Full week, R chosen from the pilot (currently a placeholder of 10). |
| `sensitivity_<name>.json` | Not yet written. One study per sensitivity_run, using `variants`. |

## Running

### Environment

```
conda env create -f environment.yml
conda activate venmo_sim
```

`environment.yml` pins every package from conda-forge (Python, numpy, simpy, pandas, pyarrow, scipy, pytest, matplotlib, tqdm). The code needs 64-bit Python.

### Tests

```
python -m pytest
```

There are three files with six tests in total, described in `documentation/test_conditions.md`. The suite takes about 10–11 minutes on a laptop.

### Locally

```
python -m venmo_sim.experiment inputs/studies/smoke.json                # every task, serially
python -m venmo_sim.experiment inputs/studies/main.json --workers 2     # every task, 2 processes
python -m venmo_sim.experiment inputs/studies/main.json --task 5        # one task
python -m venmo_sim.experiment inputs/studies/main.json --count         # print the number of tasks
python -m venmo_sim.analysis   inputs/studies/main.json                 # after every task finishes
```

- `--skip-existing` skips tasks whose summary file already exists.
- `experiment` refuses to run if `results/<name>/study.json` differs from the study. To change a study's inputs, delete that folder or rename the study.
- One full week of the heaviest combination (window/holiday) takes about 18.5 minutes and 1.9 GB of memory. The smoke study takes about 17 minutes serially and 9 minutes with `--workers 2`.

### Choosing R

```
python -m venmo_sim.analysis inputs/studies/pilot.json --target mean_ttf_standard=0.5 --target instant_profit=10000
```

Each `--target metric=half_width` is an absolute 95% half-width for that metric's paired difference. `analysis` prints the smallest R that meets each target.

### On Slurm (Rivanna)

> **⚠ In progress.** The Slurm workflow is being tested on Rivanna and is not yet verified. The commands below are those in `slurm/main.sbatch`.

From the repository root:

```
mkdir -p logs
module load miniforge
sbatch --array=0 slurm/main.sbatch inputs/studies/smoke.json      # one job first
sbatch --array=1-7 slurm/main.sbatch inputs/studies/smoke.json    # then the rest
N=$(conda run -n venmo_sim python -m venmo_sim.experiment inputs/studies/pilot.json --count)
sbatch --array=0-$((N-1))%40 slurm/main.sbatch inputs/studies/pilot.json
# resubmit only missing tasks:
sbatch --array=0-$((N-1))%40 slurm/main.sbatch inputs/studies/pilot.json --skip-existing
# after every task finishes:
conda run -n venmo_sim python -m venmo_sim.analysis inputs/studies/pilot.json
```

Each array task runs one replication with 1 CPU, 4 GB and a 1-hour limit, under the `hsm_sie` allocation. Logs go to `logs/`.

## Outputs

Everything goes to `results/<study name>/`:

| File | Contents |
|---|---|
| `study.json` | The normalized study the results came from |
| `summary_<task>.parquet` | One row: identifiers and every metric for one task |
| `table_<task>.parquet` | The full TransferTable (only with `save_tables`) |
| `event_log_<task>.parquet` | The event log (only with `event_log`) |
| `analysis/confidence_intervals.csv` | One row per (variant, transfer_regime, design_regime, metric) |
| `analysis/paired_differences.csv` | One row per (variant, transfer_regime, metric) |
| `analysis/q1_paired_differences_v<variant>.png`, `q2_…` | Figures of the paired differences |

**Summary rows.** Identifier columns: `task`, `study`, `variant`, `variant_overrides`, `design_regime`, `transfer_regime`, `rep`, `base_seed`, `c_m`, `peak_offered_load_ratio`, `config_hash` (SHA-256 of the exact `Config`) and `runtime_s`. Times are in hours, money in dollars, and counts in transfers.

| Column | Metric |
|---|---|
| `mean_ttf_standard`, `sd_ttf_standard` | Q1 i, v |
| `mean_ttf_instant`, `sd_ttf_instant` | Q1 ii, vi |
| `mean_manual_review_wait_{instant,standard}`, `n_manual_review_wait_{…}` | Q1 iii, with the count it is averaged over |
| `in_system_{instant,standard}` | Q1 iv |
| `in_window_at_t_end` | Q1 vii |
| `n_cancels`, `n_upgrades` | Q2 i, ii |
| `standard_cost`, `instant_cost`, `instant_revenue`, `instant_profit` | Q2 iii–vi |
| `n_completed_{standard,instant}`, `n_standard_arrivals`, `n_native_instant` | Volume counts |
| `utilization`, `mean_/max_{instant,standard}_queue` | manual_review diagnostics |

A mean or SD over no transfers is NaN, and its count shows why. For example, the 24-hour smoke study has no settlements, so `mean_ttf_standard` is NaN.

**Analysis CSVs.** Both files have the columns `n`, `mean`, `sd`, `half_width`, `lower` and `upper`, with 95% t-intervals across replications and no multiple-comparison correction. NaN replications are left out, and `n` counts the rest.
- Paired differences are **window − no_window** within each replication.
- The `holiday_minus_regular` rows are the difference-in-differences.
- `analysis` adds `standard_backlog_at_t_end` = `in_system_standard` + `in_window_at_t_end`, which compares the standard backlog fairly across design_regimes (Q1 vii).

**TransferTable.** The table has one row per transfer, holding its birth draws, timestamps (`t0` … `t_final`; NaN where a stage was not reached) and `int8` category codes. The schema and codes are in `documentation/code_architecture.md`, Section 5, and the writer of each column is in Section 4.3.
