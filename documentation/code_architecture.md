# Code Architecture: Venmo Cash-Out Queuing Simulation

SYS 3062 Queuing Lab Project · Written 2026-11-30 · Terms follow `jargon.txt`; A-numbers refer to `system_assumptions_v3.txt`; metric numbers refer to `research_questions_and_metrics.md`.

This document describes the codebase that implements the system model: every file, what it does, how the files interact, and which assumptions each file and function implements. It is the specification that `CLAUDE.md` points coding tools to.

Phase 0 revision, 2026-12-01: the open decisions in Section 11 are resolved; A15 is now exponential and A17 uses one c_m for both transfer_regimes. The test conditions are written out in `test_conditions.md`.

Phase 4 revision, 2026-12-01: `metrics.py` and `io.py` are specified as built (Section 6); `config_hash` treats ints in float fields as floats; there is no `read_table`, so saved tables are for inspection only.

Phase 5 revision, 2026-12-01: `experiment.py`, `analysis.py`, `slurm/main.sbatch` and the study files are specified as built (Sections 3, 4.2, 6, 8). analysis imports `experiment` for `ID_COLUMNS`.

---

## 1. Design decisions

| Decision | Choice | Why |
|---|---|---|
| Simulation engine | **SimPy, one process per transfer** (Architecture #1 in `software_architecture_options.md`) | Simplest code: one function walks the diagram from arrival to exit. Speed is not a priority. This supersedes the earlier recommendation of the decomposed hybrid (#4). |
| Data structure | **One `TransferTable`**: a set of named NumPy arrays with one row per transfer, in t0 order | A single structure persists from arrival generation to metrics. Each process reads and writes only its own row and holds no record object, which keeps memory low: a full-week replication peaked at 1.9 GB (Phase 3 checkpoint c, window/holiday). |
| Randomness | **Every per-transfer random input is drawn at birth**, as arrays, before the simulation runs | Common random numbers (crn) hold by construction: transfer *k* gets the same draws in every combination (A33). |
| Parameters | Defaults in `config.py`; **studies as `.json` files** listing only overrides | Each default sits next to its A-number; a study file says what to run, not what the model is. |
| Tests | **3 test files, at most 2 tests each**, parametrized | Keeps the codebase small while still covering every item on the course's verification list. |
| Where it runs | Native Windows (Command Prompt) and Slurm (Rivanna) | Same code. Locally `experiment.py` runs every task; on Slurm each array task runs one (combination, replication). |

---

## 2. Conventions

These rules hold in every file.

- **Time.** Simulation time is **hours since t_start** (Friday 17:00 ET), as `float64`. t_end = 168. Wall-clock times are computed by `calendar.py` only. Absolute clock = t + 17 hours past Friday 00:00. Day index 0 = the run's first Friday, 1 = Saturday, 2 = Sunday, 3 = Monday (the_holiday in the holiday transfer_regime), and so on.
- **Names.** Identifiers use `jargon.txt` terms exactly: `design_regime`, `transfer_regime`, `combination`, `t0`, `t_final`, `in_system`, `manual_review`, `ach_gate`, and so on. Retired words (`scenario`, `arrival time`, `ACH batch gate`) never appear in the code.
- **Numbers.** No numeric constant appears in model logic. Every number lives in `config.py` (defaults) or a study `.json` file (overrides).
- **Randomness.** Only `rng.py` creates random generators, and only `arrivals.py` draws from them. No other module calls `np.random`.
- **Missing values.** A timestamp a transfer has not reached is `NaN`. A category not yet assigned is `-1`.
- **Codes.** Categories are stored as `int8` codes defined once in `table.py` (Section 5).
- **Paths.** All file paths are built with `pathlib`, so the same code runs on Windows and Linux.

---

## 3. Repository layout

```
venmo_queuing/              (repository root; run every command from here)
├── README.md
├── CLAUDE.md
├── documentation/      (specification, including test_conditions.md)
├── inputs/             (everything a run reads in)
│   ├── __init__.py
│   ├── config.py       (defaults for every input)
│   └── studies/
│       ├── smoke.json
│       ├── pilot.json
│       ├── main.json
│       └── sensitivity_<name>.json
├── slurm/
│   └── main.sbatch
├── venmo_sim/
│   ├── __init__.py
│   ├── derived.py
│   ├── calendar.py
│   ├── rng.py
│   ├── table.py
│   ├── arrivals.py
│   ├── routing.py
│   ├── model.py
│   ├── week.py
│   ├── eventlog.py
│   ├── metrics.py
│   ├── experiment.py
│   ├── analysis.py
│   └── io.py
├── tests/
│   ├── test_components.py
│   ├── test_model.py
│   └── test_conditions.py
└── results/            (gitignored)
```

---

## 4. How the pieces fit

### 4.1 Data flow for one replication

```
inputs/studies/main.json
      │  io.load_study()
      ▼
config.build_combination(design_regime, transfer_regime, overrides)  ──►  Config (frozen)
      │                                                                     │
      │  derived.compute(cfg)  ◄── calendar.rate_table(cfg)                 │
      ▼                                                                     │
Derived: decision_rates[168], c_m, lognormal params,                        │
         release_times[], settlement_times[]  ◄── calendar.release_calendar(cfg)
      │
      │  rng.make_streams(base_seed, rep)
      ▼
arrivals.generate(cfg, derived, streams)  ──►  TransferTable (birth columns filled)
      │
      │  week.run_model(cfg, derived, table)
      ▼
model.build(env, ...)  ──►  source process ─► transfer(i) for each row
                            ReviewPool (simpy.PriorityResource, c_m)
                            ACHGate (release process)
      │  env.run(until = t_end)
      ▼
week.status_at(table, t_end)  ──►  TransferTable (complete)
      │
      ├──►  metrics.compute(table, cfg, derived)  ──►  summary row (Q1, Q2, supporting)
      │                                          │  io.write_summary()
      │                                          ▼
      │                               results/<study>/summary_<task>.parquet
      │
      └──►  io.write_table()  (only if the study sets "save_tables": true)

After all tasks finish:
results/<study>/summary_*.parquet  ──►  analysis.py  ──►  confidence intervals, paired differences
```

### 4.2 Import graph

Arrows read "imports". There are no cycles: lower layers never import higher ones.

```
Layer 0 (no project imports):   table   rng   eventlog
Layer 1:                        config ─► (nothing)   (inputs/config.py, imported as inputs.config)
Layer 2:                        calendar ─► config
Layer 3:                        derived ─► config, calendar
Layer 4:                        arrivals ─► config, derived, calendar, rng, table
                                routing  ─► config, table (reads a Derived passed in)
Layer 5:                        model ─► routing, table, eventlog, derived, calendar
Layer 6:                        week ─► config, derived, rng, arrivals, model, table, eventlog
                                metrics ─► table, config
Layer 7:                        io ─► config, table
Layer 8:                        experiment ─► config, io, week, metrics
Layer 9:                        analysis ─► config, io, experiment
```

### 4.3 Who writes which columns

Each column of the `TransferTable` has exactly one writer. Everything else only reads it. This is the rule that keeps a single shared structure safe.

| Writer | Columns |
|---|---|
| `arrivals.generate` | `t0`, `original_class`, `E_window`, `U_window`, `screen_time`, `flagged`, `review_time`, `push_time`, `posting_delay` |
| `model.transfer` | `window_outcome`, `t_window_end`, `current_class`, `group`, `t_screen_end`, `t_mr_start`, `t_approved`, `t_final` (instant group only) |
| `model.ACHGate` | `t_release`, `t_settlement`, `t_final` (standard group only; vectorized at each release, Phase 3) |
| `week.status_at` | `status` |

---

## 5. The `TransferTable`

Defined in `table.py`. One row per transfer, in t0 order; row index = transfer id. All arrays have the same length *n* (the number of arrivals in the simulated_week).

### 5.1 Columns

| Column | dtype | Written by | Meaning | Assumptions |
|---|---|---|---|---|
| `t0` | f8 | arrivals | request_time | A01, A02 |
| `original_class` | i1 | arrivals | class at request_time | A01, A03 |
| `E_window` | f8 | arrivals | unit exponential for the window decision time | A07, A08 |
| `U_window` | f8 | arrivals | uniform that splits cancel from upgrade | A07, A08 |
| `screen_time` | f8 | arrivals | automated_screen delay | A13 |
| `flagged` | bool | arrivals | sent to manual_review (R3) | A14 |
| `review_time` | f8 | arrivals | manual_review service time (used only if flagged) | A15 |
| `push_time` | f8 | arrivals | instant_push delay (used only by the instant group) | A27 |
| `posting_delay` | f8 | arrivals | bank posting delay (used only by the standard group) | A24 |
| `window_outcome` | i1 | model | cancel, upgrade or continue; `-1` if not decided by t_end or not applicable | A06–A10 |
| `t_window_end` | f8 | model | when the window ended | A07, A12 |
| `current_class` | i1 | model | class after the window | A10 |
| `group` | i1 | model | instant, standard or cancelled; `-1` while undetermined | jargon "group" |
| `t_screen_end` | f8 | model | automated_screen finished; for flagged transfers, entry to an instant_queue or standard_queue | A12, A13 |
| `t_mr_start` | f8 | model | a reviewer started; manual_review_wait = `t_mr_start − t_screen_end` | A16 |
| `t_approved` | f8 | model | review finished (screen end if not flagged) | A18 |
| `t_release` | f8 | model | release that took the transfer from the ach_gate | A20, A23 |
| `t_settlement` | f8 | model | settlement time | A21, A22 |
| `t_final` | f8 | model | funds_available | A24, A26 |
| `status` | i1 | week | cancelled, completed or in_system at t_end | A32 |

### 5.2 Codes

| Code set | Values |
|---|---|
| class (`original_class`, `current_class`) | `STANDARD = 0`, `INSTANT = 1` |
| `window_outcome` | `NONE = -1`, `CONTINUE = 0`, `CANCEL = 1`, `UPGRADE = 2` |
| `group` | `UNDETERMINED = -1`, `STANDARD = 0`, `INSTANT = 1`, `CANCELLED = 2` |
| `status` | `IN_SYSTEM = 0`, `COMPLETED = 1`, `CANCELLED = 2` |

### 5.3 Functions in `table.py`

- `allocate(n) -> TransferTable`: creates all arrays, filling timestamps with `NaN` and codes with `-1`.
- `check_invariants(table, cfg)`: asserts what must always hold. It is called by the tests and by `week.run_model` when the study sets `"check_invariants": true`.
  - Timestamps never decrease along a row: t0 ≤ t_window_end ≤ t_screen_end ≤ t_mr_start ≤ t_approved ≤ t_release ≤ t_settlement ≤ t_final.
  - Every reached stage has its timestamp. For example, a flagged transfer with `t_approved` set has `t_mr_start` set.
  - In the no_window design_regime, no row has a `window_outcome` other than `NONE`.
  - Every row has exactly one status. The counts satisfy arrivals = cancelled + completed + in_system, per original_class.
- `to_frame(table) -> pandas.DataFrame`: used only for output and inspection.

---

## 6. File reference

### `README.md`

States the research question, how to set up the conda-forge environment (`environment.yml`: numpy, simpy, pandas, pyarrow, scipy, pytest, matplotlib, tqdm), how to run a study locally and on Slurm, and where results are written. It points to `system_assumptions_v3`, `research_questions_and_metrics`, `jargon.txt` and this document as the specification rather than restating them.

**Assumptions:** none.

### `CLAUDE.md`

Instructions for LLM coding tools (project item iii). It summarizes this document's rules:
- the column-ownership table (Section 4.3);
- the conventions in Section 2;
- "only `arrivals.py` draws random numbers";
- "never reduce arrival volume or c_m to make something faster";
- `python -m pytest` must pass before any change counts as done.

**Assumptions:** none directly; it points to this document.

### `inputs/studies/*.json`

A study is one experiment. It lists only what differs from the defaults in `inputs/config.py`.

```json
{
  "name": "main",
  "base_seed": 20261130,
  "replications": 30,
  "combinations": "all",
  "overrides": {},
  "variants": [],
  "horizon_hours": 168,
  "save_tables": false,
  "event_log": false,
  "check_invariants": false
}
```

- **`smoke.json`:** 24 h horizon, R = 2, all four combinations, `check_invariants: true`, `save_tables: true`. It checks that the pipeline runs end to end after any change. Its results are never findings. With no settlement in 24 h, `mean_ttf_standard` is NaN, which exercises the analysis's NaN handling.
- **`pilot.json`:** the four combinations × 10 replications, full week. Its paired differences feed `analysis.replications_needed`.
- **`main.json`:** the four combinations × R replications at the defaults, R chosen from the pilot. Same base_seed, so its replications 0–9 repeat the pilot's.
- **`sensitivity_<name>.json`:** one file per sensitivity_run. `variants` lists override sets, e.g. `[{"q": 0.01}, {"q": 0.04}]`. Each variant is run as its own set of combinations with the same seeds.

**Assumptions:** A32 (horizon), A33 (four combinations, R replications, base seed). Overrides may change any placeholder (Section 10).

### `slurm/main.sbatch`

Submits a study as a Slurm job array: one array task per (variant, combination, replication), 1 CPU. The study path is the script's argument, and the array range is given on the `sbatch` command line, from `experiment.py --count` (array = 0 … count − 1). Extra arguments (e.g. `--skip-existing`) pass through to `experiment.py`. It loads conda with `module load miniforge`; `logs/` must exist before submission and is gitignored. Memory and time limits are set from the Phase 3 checkpoint c measurement (Section 8). Run `analysis.py` after every task has finished.

**Assumptions:** none.

### `inputs/config.py`

**Purpose.** Holds every model input in one frozen dataclass, `Config`. Each field has a comment giving its A-number and evidence_basis, and placeholder fields are marked `# placeholder`. The default values are stand-ins (not researched), to be replaced with researched values. It sits in `inputs/`, outside the `venmo_sim` package, with the study files: everything a run reads in lives there. Modules import it as `inputs.config`, so commands run from the repository root.

**Key contents.**
- `Config` fields, grouped as in the assumptions file:
  - **Experiment:** `design_regime`, `transfer_regime`, `t_start_clock = 17.0`, `horizon_hours = 168` (A32), `base_seed`.
  - **Arrivals:** `lam_standard`, `lam_instant` (base rate per hour), `hour_of_day_factor[24]`, `day_of_week_factor[7]` (A02; a 7-tuple in Mon..Sun order), `m_H` (A02), `holiday_day_index = 3` (A22, A32). The factors are used as given, not normalized.
  - **Window:** `window_length = 1.0` (A06), `base_cancel_share = 0.02`, `base_upgrade_share = 0.03` (A09), `k_U` (A34).
  - **Review:** `screen_mean` (A13), `q` (A14), `review_mean` (A15; exponential, so no CV), `offered_load_ratio = 1.0` (A17; applied to the regular transfer_regime's peak_hour in every combination).
  - **instant_push:** `push_shift = 5 s`, `push_mu = ln(115 s)`, `push_sigma = 1.18` (A27).
  - **ach_gate and settlement:** `release_clock_times` (A20), `receipt_day_start = 3.0`, `settlement_clock = 8.5` (A21).
  - **Posting:** `posting_mean`, `posting_cv` (A24).
  - **Economics:** `instant_cost = 0.20` (A29), `standard_cost = 0.0035` (A31), `instant_revenue = 5.00` (A30, A36).
- Module constants for calendar facts (`HOURS_PER_WEEK`, `START_WEEKDAY`, …) and regime names (`WINDOW`, `NO_WINDOW`, `REGULAR`, `HOLIDAY`).
- `build_combination(design_regime, transfer_regime, overrides) -> Config`: rejects unknown override keys, converts lists to tuples, accepts `day_of_week_factor` as a `{"Mon": …}` dict, and always calls `validate`.
- `config_hash(cfg) -> str`: SHA-256 of the config's fields serialized as sorted JSON (standard library only). Float fields are hashed as floats and tuple fields as float lists, so `168` and `168.0` give the same hash (Phase 4; the `horizon_hours` default is `168.0`). It is stored with every result so any number can be traced to its exact inputs. Moved here from `io.py` in Phase 3 so `week.RunInfo` can hold it without importing a higher layer.
- `validate(cfg)`: rejects impossible inputs before a run. Examples: cancel share + upgrade share ≥ 1 (A09; the per-hour check is in `derived.decision_rates`), negative shares, non-positive means or CVs, a negative `window_length`, `m_H ≤ 1` in the holiday transfer_regime (A02), `k_U < 1` (A34; k_U = 1 is allowed as a no-calendar-effect sensitivity_run), `horizon_hours` outside (0, 168], a non-whole-hour `t_start_clock`, an unknown design_regime. Shares of exactly 0 and `window_length = 0` are allowed (used by `test_extreme_and_trace`).

**Interacts with:** read by every other module; built by `experiment.py` from a study.

**Assumptions:** all A-numbers with parameters (Section 9). The values themselves are the model's inputs.

### `venmo_sim/derived.py`

**Purpose.** Computes the quantities that follow from the inputs. Each is a small function with a docstring citing its assumption, so it can be unit-tested against what it should reproduce. Results are collected in a frozen `Derived` object passed to the model.

**Functions.**
- `upgrade_multiplier(cfg) -> array[168]`: u for each hour_of_week. It equals k_U in the elevated_upgrade_period (Friday 17:00 through Sunday 23:59, extended through Monday 23:59 in the holiday transfer_regime) and 1 otherwise. It is rescaled so that the arrival-weighted average upgrade share over the standard_arrivals of a **regular** week equals the base share. The rescaling is always computed from the regular transfer_regime, so the holiday regime's higher average upgrade share is a result, not an input (A34, A35).
- `decision_rates(cfg) -> (cancel_rate[168], upgrade_rate[168])`: for each hour h, with p_c = 0.02 and p_u(h) = 0.03 · u(h):
  - total rate α_h + υ_h = −ln(1 − p_c − p_u(h));
  - α_h = (α_h + υ_h) · p_c / (p_c + p_u(h)), and υ_h is the remainder.

  This makes the 1-hour shares come out exactly. It raises an error if p_c + p_u(h) ≥ 1. If p_c + p_u(h) = 0, both rates are 0 (the split is not computed) (A07, A09).
- `lognormal_params(mean, cv) -> (mu, sigma)`: σ² = ln(1 + cv²), μ = ln(mean) − σ²/2. Used for posting_delay (A24); review times are exponential (A15).
- `offered_load(cfg, transfer_regime) -> array[168]`: a(h) = (λ_S(h) + λ_I(h)) · q · review_mean for the given transfer_regime, using no_window arrivals (every arrival treated as reaching review) (A17).
- `staffing(cfg) -> int`: c_m = max(1, ⌈max_h a(h) / offered_load_ratio⌉), with a(h) from the **regular** transfer_regime whatever cfg's transfer_regime is, so all four combinations share one c_m. It raises an error if mean_h a(h) / c_m ≥ 1 in either transfer_regime (A17).
- `peak_offered_load_ratio(cfg, c_m) -> float`: max_h a(h) / c_m for cfg's own transfer_regime. It is 1.0 or slightly less for regular (because of the ceiling) and a result for holiday; reported in `RunInfo` and the summary row (A17).
- `compute(cfg) -> Derived`: calls all of the above, plus `calendar.release_calendar`, once per combination.
- `Derived` (frozen; arrays read-only): `cancel_rate[168]`, `upgrade_rate[168]`, `c_m`, `peak_offered_load_ratio`, `posting_mu`, `posting_sigma`, `release_times[]`, `settlement_times[]`. Arrivals read rates from `calendar.rate_table`, not from `Derived`. **Built in Phase 1** (2026-12-01), ahead of its first user in Phase 2, so its fields are fixed before `arrivals`, `model` and the deterministic trace depend on them.

**Interacts with:** reads `config` and `calendar.rate_table`; read by `arrivals`, `routing`, `model` and `week`.

**Assumptions:** A07, A09, A15, A17, A24, A34, A35.

### `venmo_sim/calendar.py`

**Purpose.** Everything about clock time and the banking calendar. All holiday logic lives here and nowhere else.

**Functions.**
- `clock(t, cfg) -> (day_index, hour_of_day)` and `hour_of_week(t, cfg) -> int`: convert simulation hours to the calendar. hour_of_week indexes the 168 hourly rate and decision-rate tables; index 0 is t_start (Friday 17:00) (A02, A07). They take `cfg` because the clock depends on `t_start_clock`.
- `rate_table(cfg) -> (lam_standard[168], lam_instant[168])`: arrival_rate per hour_of_week = base rate × hour-of-day factor × day-of-week factor, with the factors used as given (not normalized). In the holiday transfer_regime:
  - both rates are multiplied by m_H from t_start through Sunday 23:59 (the pre_holiday_surge);
  - the_holiday uses Sunday's day-of-week factor in place of Monday's (A02, A35).
- `is_banking_day(day_index, cfg) -> bool`: a weekday that is not the_holiday (A22).
- `receipt_day(t, cfg) -> day_index`: the 03:00–02:59 ET period that time t belongs to (A21). Takes `cfg` for `t_start_clock` and `receipt_day_start`.
- `release_calendar(cfg) -> (release_times[], settlement_times[])`: every release time in [0, horizon_hours) from `release_clock_times`, excluding any release whose receipt_day is the_holiday. For each release it computes settlement = 08:30 on the next banking_day after its receipt_day, which may fall after t_end (A20–A22).
- `settlement_time(t_release, cfg) -> float`: the scalar version of the same rule, used by the tests.

**Interacts with:** reads `config`; read by `derived`, `arrivals` (rate_table) and `week`. The model receives the release arrays through `Derived`.

**Assumptions:** A02, A07 (hour_of_week), A20, A21, A22, A35.

### `venmo_sim/rng.py`

**Purpose.** Builds the random-number tree that makes crn work.

**Functions.**
- `STREAMS = ("arrivals_standard", "arrivals_instant", "window", "screen", "flag", "review", "push", "posting")`: one stream per random input, matching the list in A33. The order is fixed: a stream's seed depends on its position.
- `make_streams(base_seed, rep) -> dict[str, np.random.Generator]`: `SeedSequence(base_seed)` → spawned child for replication `rep` → one grandchild per stream. Replication r receives identical generators in every combination.

**Interacts with:** called by `week.simulate`; the generators go only to `arrivals.generate`.

**Assumptions:** A33 (crn, separate streams).

### `venmo_sim/table.py`

**Purpose.** Defines the `TransferTable`, its codes, `allocate`, `check_invariants` and `to_frame` (Section 5).

**Interacts with:** imported by almost every module; it imports nothing from the project.

**Assumptions:** A32, through the status definitions and the conservation invariant.

### `venmo_sim/arrivals.py`

**Purpose.** Creates the week's transfers and draws all of their randomness up front. It is the only module that consumes random numbers.

**Functions.**
- `nhpp(rng, rates_per_hour, horizon) -> times[]`: an exact piecewise-constant non-homogeneous Poisson process on [0, horizon). It draws N_h ~ Poisson(λ_h × 1 h) for all 168 hours first, then N_h uniform times within each hour, in hour order, only for hours before the horizon, sorted (A01, A02).
- `generate(cfg, derived, streams) -> TransferTable`:
  1. Generates standard_arrivals and native_instant arrivals from their own streams, so the two processes are independent (A01).
  2. Merges them in t0 order.
  3. Sets `original_class`. Class does not depend on any wait (A03).
  4. Draws every per-transfer input as one array per stream, in t0 order:
     - `E_window ~ Exp(1)` and `U_window ~ U(0, 1)`, drawn from the `window` stream as one uniform pair per transfer, with E = −ln(1 − u) (A08);
     - `screen_time ~ Exponential(mean = screen_mean)` (A13);
     - `flagged = U < q` with one U(0, 1) per transfer from the `flag` stream, so raising q in a sensitivity_run flags a superset of the same transfers (A14);
     - `review_time ~ Exponential(mean = review_mean)` (A15);
     - `push_time = shift + lognormal` (A27);
     - `posting_delay ~ lognormal` (A24).

  Inputs are drawn for every transfer even if they will go unused (for example `review_time` for an unflagged transfer). That way transfer *k* receives the same values in every combination (A33). Because every stream is consumed in t0 order, one value or pair per transfer, a run with a shorter horizon receives exactly the first rows of the full week's table (checked in Phase 2).

**Interacts with:** reads `config`, `derived` and `calendar.rate_table`; receives generators from `rng`; returns the table to `week`.

**Assumptions:** A01, A02, A03, A08, A13, A14, A15, A24, A27, A33, A35.

### `venmo_sim/routing.py`

**Purpose.** The diagram's routers R1–R5 as small pure functions on one transfer's values. They read inputs and return decisions, and they never modify the table, so each can be tested with hand-picked values.

**Functions.**
- `r1_enters_window(original_class, design_regime) -> bool`: true only for a standard_arrival in the window design_regime. This is the only place design_regime enters the model's logic (A06, A11).
- `r2_window_outcome(E, U, h, derived, window_length) -> (delay, outcome)`:
  - T = E / (α_h + υ_h), with h = hour_of_week(t0), so the rates stay fixed for the whole window (A07, A08);
  - if α_h + υ_h = 0, T is infinite: the outcome is continue (the split is never computed);
  - if T < window_length, the outcome is cancel when U < α_h / (α_h + υ_h), otherwise upgrade, and the delay is T;
  - otherwise the outcome is continue and the delay is window_length (A06, A09, A34).
- `r3_flagged(flagged) -> bool`: returns the birth draw. Same q for both classes (A14).
- `r4_priority(current_class) -> int`: 0 for instant (including upgrades), 1 for standard (A10, A16).
- `r5_is_instant(current_class) -> bool`: instant goes to instant_push, standard to the ach_gate (A10, A12).
- `group_of(original_class, window_outcome) -> group`: instant if native_instant or upgraded; standard if continued or never in the window; cancelled if cancelled.

**Interacts with:** called by `model.transfer`; reads `table` codes and `Derived` rates.

**Assumptions:** A06–A12, A14, A16, A34.

### `venmo_sim/model.py`

**Purpose.** The discrete-event model: SimPy processes that move each transfer through the diagram and write its timestamps into its row of the table.

**Components.**
- `build(env, cfg, derived, table, log=None)`: creates the components below and starts the source and gate processes.
- **`ReviewPool`**: `simpy.PriorityResource(env, capacity=c_m)`.
  - A request with priority 0 (instant) is always served before priority 1 (standard). Within a priority, SimPy serves in request order, so each queue is FIFO.
  - Service is never interrupted (non-preemptive).
  - The two queues of the diagram, instant_queue and standard_queue, are the two priority levels of this one resource.
  - The queue has no size limit, and no transfer leaves it early (A16, A17, A19, A05).
- **`ACHGate`** (vectorized, Phase 3): a process that steps through `derived.release_times`.
  - An approved standard-group transfer calls `gate.join(i)`, which adds its row to a waiting list; its process then ends.
  - At each release the gate writes, for every waiting row at once: `t_release` = the release time; `t_settlement` = the release's settlement time (recorded at the release even if it falls after t_end, since it is fixed then); `t_final` = settlement + `posting_delay`, **only where that is before t_end** (otherwise NaN, "not reached"; strict `<` matches decision 4). Everyone waiting leaves at once, with no cap (A20, A23, A24).
  - Why vectorized: it frees the millions of processes that would otherwise sleep over the weekend until settlement, saving memory and events. Cost: when the event log is on, a standard transfer's `final` row is recorded at the release with its future time, so the log is out of time order until sorted, and that row's queue counts are a snapshot from the release.
  - **Tie rule:** the gate takes one zero-delay step at each release time before releasing. A transfer approved at exactly the release time therefore joins that release (approval at t ≤ t_rel catches it).
- **`source(env, table)`**: for each row i in t0 order, waits until `t0[i]` and starts `transfer(i)`.
- **`transfer(i)`**: the route of one transfer, in the diagram's order. It reads inputs from row i and writes each timestamp to row i as it is reached.
  1. **R1:** `routing.r1_enters_window` decides whether the transfer enters the window (A06, A11).
  2. **Window:** if it does, `routing.r2_window_outcome` returns the delay and outcome from `E_window`, `U_window` and the hour_of_week of t0 (A07–A09, A34). The process waits that long, then records `t_window_end` and `window_outcome`. A cancel sets group to cancelled and ends the process. An upgrade switches current_class to instant and keeps t0 (A10).
  3. **Group:** sets `current_class` and `group`.
  4. **automated_screen:** waits `screen_time` and records `t_screen_end` (A12, A13).
  5. **R3 and manual_review:** if flagged (A14), the transfer requests a reviewer from `ReviewPool` with priority from `routing.r4_priority` (A16). When a reviewer is free it records `t_mr_start`, then waits `review_time` (A15).
  6. **Approval:** records `t_approved`. Every review approves (A18).
  7. **R5, instant:** waits `push_time` and records `t_final` (A26–A28).
  8. **R5, standard:** calls `gate.join(i)` and ends. The `ACHGate` writes `t_release`, `t_settlement` and `t_final` at the release (A20–A24).

- **Event log (optional).** If a log is passed, `transfer` also calls `log.record(...)` at each step. With no log, nothing is recorded.

**What the model deliberately has no code for**, because an assumption rules it out:
- dollar amounts (A04);
- abandonment outside the window (A05);
- review rejections (A18);
- queue caps (A19);
- release caps (A23);
- ACH returns (A25);
- push failures (A28).

The automated_screen has no resource because it never queues (A13). instant_push and posting have no resource because their capacity is unlimited (A24, A26).

**Interacts with:** built and run by `week`; calls `routing`; reads `Derived` and the table's birth columns; writes the model columns.

**Assumptions:** A04–A28, as listed in the steps above.

### `venmo_sim/week.py`

**Purpose.** Runs one replication of one combination from start to finish.

**Functions.**
- `simulate(cfg, rep, event_log=False, check=False) -> (TransferTable, RunInfo, EventLog | None)`:
  1. `derived.compute(cfg)`;
  2. `rng.make_streams(cfg.base_seed, rep)`;
  3. `arrivals.generate(...)`;
  4. `run_model(...)`.

  `RunInfo` holds the seed, the replication, c_m, the peak offered_load_ratio of this run's transfer_regime, and the config hash (`config.config_hash`). The third value is the event log, or `None` unless `event_log=True`.
- `run_model(cfg, derived, table, log=None, check=False) -> TransferTable`:
  1. creates a SimPy `Environment`;
  2. calls `model.build`;
  3. runs `env.run(until=t_end)`;
  4. calls `status_at`;
  5. optionally `table.check_invariants`.

  It is separate from `simulate` so the deterministic-trace test can pass in a hand-built table.
  Both take an optional `progress` bar factory (the tests pass `tqdm`). When given, the clock is advanced one simulated hour at a time so the bar can tick; results are identical, because `run(until=t)` stops before any event at exactly t and the next call processes them in the same order. The package itself does not import tqdm.
- `status_at(table, t_end)`:
  - cancelled where `group == CANCELLED`, which the model can only set if the cancel happened before t_end;
  - completed where `t_final ≤ t_end`;
  - in_system for everything else, including transfers still in the window at t_end (A32).

**Interacts with:** called by `experiment` and the tests; calls `derived`, `rng`, `arrivals`, `model` and `table`.

**Assumptions:** A32 (one-week terminating run from an empty system; t_end; in_system).

### `venmo_sim/eventlog.py`

**Purpose.** An optional log recorded as the simulation runs, for verification runs only (deterministic traces, following individual transfers, plotting queue lengths). Production studies leave it off.

**Contents.**
- `EventLog.record(t, transfer_id, event, station, current_class, n_instant_queue, n_standard_queue, n_busy)`: appends to plain lists. Queue counts are taken just after the event.
- Events, each matching one timestamp column: `arrive` (t0), `window_end` (window closed by continue or upgrade; current_class says which), `cancel` (window closed by cancel; exit), `screen_end` (automated_screen done; flagged transfers join a queue), `mr_start` (a reviewer starts), `approved` (review complete), `release` (left the ach_gate; settlement fixed), `final` (funds_available; exit).
- Stations: `arrival`, `window`, `automated_screen`, `manual_review`, `instant_push`, `ach_gate`, `posting`.
- `EventLog.to_frame()`.

**Interacts with:** created by `week` when `event_log=True`; written by `model.transfer`; saved by `io`.

**Assumptions:** none.

### `venmo_sim/metrics.py`

**Purpose.** Turns a finished table into the metrics in `research_questions_and_metrics.md`. There is one function per metric, each with a docstring stating its definition and a comment naming the question it answers. A mean or standard deviation over an empty population is `NaN` (undefined); the summary row carries the matching count beside it.

**Functions.**

| Function | Definition (from the completed table) | Metric |
|---|---|---|
| `n_completed(table, group)` | count of `status == COMPLETED` in the group | supporting (behind Q1(i), (ii), Q2(iii)–(v)) |
| `mean_ttf(table, group)` | mean of `t_final − t0` over `status == COMPLETED`, filtered to the given group (upgrades are in the instant group and are timed from their original t0); `NaN` if none | Q1(i), Q1(ii); A10 |
| `sd_ttf(table, group)` | sample standard deviation (ddof = 1) over the same rows; `NaN` if fewer than 2 | Q1(v), Q1(vi) |
| `mean_manual_review_wait(table, group, t_end) -> (mean, n)` | mean of `t_mr_start − t_screen_end` over flagged rows in the group with `t_approved ≤ t_end` (review finished), completed or not; `(NaN, 0)` when the population is empty (undefined) | Q1(iii) |
| `in_system_count(table, group)` | count of `status == IN_SYSTEM` in the instant or standard group (rows with group `-1` excluded) | Q1(iv); A32 |
| `in_window_at_t_end(table)` | count of `status == IN_SYSTEM` with `group == -1` | Q1(vii); A32 |
| `n_cancels(table)` | count of `group == CANCELLED` | Q2(i) |
| `n_upgrades(table)` | count of `window_outcome == UPGRADE` | Q2(ii) |
| `standard_cost(table, cfg)` | completed standard-group rows × $0.0035 | Q2(iii); A31 |
| `instant_cost(table, cfg)` | completed instant-group rows × $0.20 | Q2(iv); A29 |
| `instant_revenue(table, cfg)` | completed instant-group rows × $5.00 | Q2(v); A30, A36 |
| `instant_profit(table, cfg)` | revenue − instant cost | Q2(vi) |
| `utilization(table, c_m, t_end)` | total reviewer-busy time (intervals `[t_mr_start, min(t_approved, t_end))`) ÷ (c_m × t_end) | supporting (course Step 5) |
| `queue_length_series(table, t_end) -> (times, n_instant_queue, n_standard_queue)` | queue lengths as a step function: each flagged transfer is queued over `[t_screen_end, t_mr_start)`, closed at t_end if still waiting; lengths hold from `times[k]` to `times[k+1]`, `times[0] = 0`; the queue is chosen by `group` (an upgrade is in instant_queue) | supporting (course Step 5; Little's law test) |
| `time_average_queue_length(series, start, end) -> (instant, standard)` | time average of a `queue_length_series` over `[start, end)` | supporting (course Step 5; Little's law test) |
| `compute(table, cfg, derived) -> dict` | all of the above as one summary row; c_m comes from `derived`, t_end is `cfg.horizon_hours`. Identifiers (study, rep, seed, c_m, config hash) are added by `experiment` | |

Summary-row columns: `mean_ttf_standard` (Q1 i), `mean_ttf_instant` (Q1 ii), `mean_manual_review_wait_instant`, `mean_manual_review_wait_standard`, `n_manual_review_wait_instant`, `n_manual_review_wait_standard` (Q1 iii), `in_system_instant`, `in_system_standard` (Q1 iv), `sd_ttf_standard` (Q1 v), `sd_ttf_instant` (Q1 vi), `in_window_at_t_end` (Q1 vii), `n_cancels`, `n_upgrades`, `standard_cost`, `instant_cost`, `instant_revenue`, `instant_profit` (Q2 i–vi), and supporting `n_completed_standard`, `n_completed_instant`, `n_standard_arrivals`, `n_native_instant`, `utilization`, `mean_instant_queue`, `mean_standard_queue`, `max_instant_queue`, `max_standard_queue`.

Cost and revenue count completed transfers only, and the cancelled group books neither (booked_at_completion).

**Interacts with:** called by `experiment` and the tests; reads the table.

**Assumptions:** A10, A29–A31, A32, A36; booked_at_completion.

### `venmo_sim/io.py`

**Purpose.** All reading and writing, so file formats and paths stay out of the model.

**Functions.**
- `load_study(path) -> dict`: reads a study `.json` with the standard-library `json` module, fills the defaults shown under `inputs/studies/*.json` (`name` and `replications` are required) and rejects unknown keys. It returns a normalized dict: `combinations` becomes a list of `(design_regime, transfer_regime)` pairs (`"all"` expands to the four in task order), and `variants` becomes each variant's full override dict (`overrides` + the variant + the top-level `base_seed` and `horizon_hours`; an empty list means one variant with no extra overrides). `base_seed` and `horizon_hours` must not appear inside `overrides` or `variants`. It builds every (variant, combination) `Config`, so a bad override fails at load time, not inside a Slurm task.
- `config_hash` lives in `config.py` (moved in Phase 3); `io` does not define it.
- `write_summary(row, study, task, root=None)`: writes one row to `results/<study>/summary_<task>.parquet`. Each task writes its own file, so parallel Slurm tasks never write to the same file.
- `write_table(table, study, task, root=None)` and `write_event_log(log, study, task, root=None)`: `table_<task>.parquet` and `event_log_<task>.parquet`, for inspection. There is no `read_table`: no later module reads tables back.
- `read_summaries(study, root=None) -> pandas.DataFrame`: every summary file of the study, in task order.
- `results_dir(study, root=None)`: `<repo root>/results/<name>/` (found from the package location, so the working directory does not matter), or `<root>/<name>/` when the tests pass a temporary root. It writes the normalized study as `study.json` if that file is missing.
- Every file is written to a temporary name and renamed, so parallel tasks and readers never see a half-written file.

**Interacts with:** used by `experiment` and `analysis`.

**Assumptions:** none.

### `venmo_sim/experiment.py`

**Purpose.** The command-line entry point that runs a study.

**Behavior.**
- **Task enumeration.** Combinations are ordered (window, regular), (no_window, regular), (window, holiday), (no_window, holiday), then repeated for each variant. Task number = combination_index × R + rep (`task_spec`). Because the numbering depends on R, a study's R is never changed in place: the pilot is its own study (`inputs/studies/pilot.json`).
- **`run_task(study, task, root=None)`:**
  1. builds the Config;
  2. calls `week.simulate`;
  3. calls `metrics.compute`;
  4. adds the identifiers `ID_COLUMNS`: task, study, variant (index), variant_overrides (JSON of the variant's own keys, beyond the study-wide overrides), design_regime, transfer_regime, rep, base_seed, c_m, peak_offered_load_ratio (A17), config_hash, runtime_s (wall time of simulate + metrics);
  5. calls `io.write_summary`, and saves the table or event log if the study asks for them.
- **Stale-results guard.** Before running, `check_results_folder` stops if `results/<name>/study.json` exists and differs from the normalized study (delete the folder or rename the study). Each task overwrites its own summary.
- **`python -m venmo_sim.experiment inputs/studies/main.json --task N`** runs one task, as on Slurm.
- **Without `--task`**, it runs every task locally, optionally in parallel with `--workers K` through a `multiprocessing` Pool with `maxtasksperchild=1`, so each worker returns its memory after one replication. Each worker peaks at about 1.9 GB (checkpoint c), so memory allows K ≈ 4 on a 16 GB machine; CPU cores are the real limit. It prints one line per finished task; a failed task's traceback is printed, the rest keep running, and the command exits non-zero with the list of failed tasks.
- **`--skip-existing`** skips tasks whose summary file exists (to fill in failed Slurm tasks). **`--count`** prints the number of tasks (for the sbatch array size).
- **The entry code sits under `if __name__ == "__main__":`.** This is required on Windows, where each worker re-imports the module.

**Interacts with:** calls `io`, `config`, `week` and `metrics`.

**Assumptions:** A33 (four combinations, R replications, the same seeds across combinations).

### `venmo_sim/analysis.py`

**Purpose.** Turns summary rows into reported results once every task has finished.

**Functions.**
- `add_derived_metrics(df)`: adds `standard_backlog_at_t_end` = in_system_standard + in_window_at_t_end, the quantity research_questions Q1(vii) says to compare across design_regimes.
- `confidence_intervals(df)`: for each metric and combination, Ȳ ± t_{n−1, 0.975} · S / √n across replications. Every interval is 95%, with no multiple-comparison correction. Replications where a metric is NaN are left out, and n is reported.
- `paired_differences(df)`: D_r = Y_r(window) − Y_r(no_window) for each replication r within each transfer_regime, with the same interval applied to D̄, plus the difference-in-differences D_r(holiday) − D_r(regular) (`transfer_regime = holiday_minus_regular`), which answers "regular compared with holiday". A replication counts only where both sides are defined. Pairing by replication is what turns crn into narrower intervals. c_m is the same in every combination (A17), so comparisons across transfer_regimes reflect demand and the calendar only.
- `replications_needed(pilot_df, targets)`: `targets` maps metrics to absolute half-widths of their paired differences. For each target and transfer_regime it returns the smallest R with t_{R−1} · S / √R ≤ h, S from the pilot (≈ ⌈R₀ (h₀ / h)²⌉). main.json's R is the maximum.
- `main`: `python -m venmo_sim.analysis inputs/studies/<name>.json [--target metric=half_width ...]` writes `confidence_intervals.csv`, `paired_differences.csv` and `q1_/q2_paired_differences_v<variant>.png` to `results/<study>/analysis/`, and prints `replications_needed` for any targets.

**Interacts with:** reads results through `io`; imports `experiment.ID_COLUMNS` to tell identifiers from metrics.

**Assumptions:** A33; A17 (one c_m for all combinations).

---

## 7. Tests

There are three files, each with at most two tests. Each test is parametrized, so pytest reports every case separately. These six tests are also the project's test conditions (item ii). **`test_conditions.md` states each one in full, with its inputs, expected values and tolerances; where the two differ, `test_conditions.md` is authoritative.**

### `tests/test_components.py`

**`test_calendar_and_parameters`** checks `calendar.py` and `derived.py` against hand-worked values:
- A22 examples in the holiday transfer_regime:
  - a Friday-evening approval settles Tuesday;
  - an approval after the Sunday 20:00 release waits for Tuesday's first release and settles Wednesday;
  - no release falls in the_holiday's receipt_day.
- receipt_day boundary at 02:59 versus 03:00 (A21).
- The decision rates reproduce a 2% cancel share in every hour and a 3% upgrade share averaged over a regular week (A09, A34).
- `lognormal_params` recovers the target mean and CV (A24).
- `staffing` matches the A17 formula, gives the same c_m for both transfer_regimes, returns 1 when q = 0, and an invalid configuration raises an error (A17).

**`test_routers`** feeds R1–R5 and `group_of` hand-picked values:
- R1 sends no transfer into the window under no_window;
- R2 gives continue with delay window_length when T ≥ window_length or the total decision_rate is 0, and cancel or upgrade according to U;
- an upgrade gets priority 0 and goes to instant_push;
- a native_instant never enters the window.

### `tests/test_model.py`

**`test_conservation`** runs a short horizon in all four combinations with `check_invariants=True`. It asserts:
- every arrival ends in exactly one status;
- cancelled + completed + in_system = arrivals, per original_class;
- timestamps never decrease;
- the no_window combinations have no cancelled transfers.

**`test_review_benchmark`** isolates manual_review inside the full model: no_window, q = 1, constant arrival rates, near-zero screen time, an `offered_load_ratio` override below 1 (so a steady state exists), a short horizon with a warm-up period skipped. Review times are exponential in production (A15), so no test-only distribution is needed. It asserts:
- the mean manual_review_wait across both classes matches Erlang C for M/M/c within tolerance (with identical exponential service, priority changes who waits but not the total backlog);
- time-average queue length ≈ arrival rate × mean wait (Little's law);
- the instant group's mean wait ≤ the standard group's.

### `tests/test_conditions.py`

**`test_extreme_and_trace`** covers degenerate, extreme and hand-traced cases:
- q = 0 gives no manual_review waits (and c_m = 1, from the staffing floor);
- a very large c_m, obtained by overriding `offered_load_ratio` with a tiny value, gives waits of 0;
- cancel and upgrade shares of 0 with window_length 0 give the same t_final for every transfer as no_window under the same seed;
- a **deterministic trace**: a hand-built table of nine transfers run through `week.run_model` (regular transfer_regime, window design_regime, a hand-built `Derived` with c_m = 1 and one release a day at 20:00), whose every timestamp is compared with hand-computed values. The transfers include a native_instant, a continue, a cancel, an upgrade, a flagged standard transfer waiting behind an instant one, an approval exactly at a release time (the tie rule), a weekend approval that settles Monday, a transfer left at the ach_gate at t_end, and one still in its window at t_end.

**`test_reproducibility`**:
- the same (config, seed) twice gives identical tables;
- different replications give different t0;
- changing any parameter changes the config hash;
- within a replication, all birth columns are identical across the two design_regimes (the crn check).

---

## 8. Running

**Locally (Windows, Command Prompt):**
```
conda activate venmo_sim
python -m pytest
python -m venmo_sim.experiment inputs\studies\smoke.json
python -m venmo_sim.experiment inputs\studies\main.json --workers 2
python -m venmo_sim.analysis inputs\studies\main.json
```
Requires 64-bit Python. Measured at Phase 3 checkpoint c (2026-12-01, one full week of window/holiday, the heaviest combination): about 18.5 minutes and a 1.9 GB peak working set on the laptop. The 24 h smoke study takes 17 minutes serially and 9 minutes with `--workers 2`.

**On Slurm (Rivanna),** from the repository root:
```
mkdir -p logs
module load miniforge
sbatch --array=0 slurm/main.sbatch inputs/studies/smoke.json        # one job first
sbatch --array=1-7 slurm/main.sbatch inputs/studies/smoke.json      # then a small array
N=$(conda run -n venmo_sim python -m venmo_sim.experiment inputs/studies/pilot.json --count)
sbatch --array=0-$((N-1))%40 slurm/main.sbatch inputs/studies/pilot.json
# after all array tasks finish (add --skip-existing to resubmit only failed tasks):
conda run -n venmo_sim python -m venmo_sim.analysis inputs/studies/pilot.json --target <metric>=<half_width>
```
Submit `smoke.json` as a single job first, to confirm the environment and output paths. Set R in `main.json` to the printed maximum, then submit it the same way.

---

## 9. Assumption traceability

Every assumption and the place it takes effect. "No code" means the assumption removes a feature, and the absence of that code is how it is implemented.

| A# | Assumption | Implemented in |
|---|---|---|
| A01 | Independent Poisson arrivals | `arrivals.nhpp`, `arrivals.generate` (separate streams) |
| A02 | Weekly rate pattern; holiday surge m_H | `calendar.rate_table`; `config` (rates, factors, m_H) |
| A03 | Class independent of wait | `arrivals.generate` (class fixed at birth) |
| A04 | No dollar amounts | No code; `metrics` uses flat per-transfer fees |
| A05 | No abandonment outside the window | No code; `ReviewPool` has no reneging |
| A06 | Window only for standard_arrivals, only in the window design_regime | `routing.r1_enters_window`; `config.window_length` |
| A07 | Constant decision_rates fixed at the request hour | `routing.r2_window_outcome` (h = hour_of_week(t0)); `derived.decision_rates` |
| A08 | Decisions independent of state; drawn at birth | `arrivals.generate` (E, U); `routing.r2_window_outcome` |
| A09 | 2% cancel and 3% upgrade calibration | `derived.decision_rates`; `config` base shares |
| A10 | Upgrade immediate, keeps t0 | `model.transfer` (`cls = INSTANT`; t0 untouched); `metrics.mean_ttf` |
| A11 | Removing the window doesn't change class | `routing.r1_enters_window` (no_window: straight to review as standard) |
| A12 | Everything reviewed, after the window | `model.transfer` (screen follows the window for every non-cancelled transfer) |
| A13 | automated_screen is a pure_delay | `model.transfer` (timeout, no resource); `config.screen_mean` |
| A14 | Same q for both classes | `arrivals.generate` (`flagged`); `routing.r3_flagged` |
| A15 | Exponential review times | `arrivals.generate` (`review_time`); `config.review_mean` |
| A16 | Instant first, non-preemptive, FIFO within class | `model.ReviewPool`; `routing.r4_priority` |
| A17 | One c_m for all combinations, from the regular peak at offered_load_ratio 1.0 | `derived.offered_load`, `derived.staffing`, `derived.peak_offered_load_ratio`; `week.RunInfo` |
| A18 | Every review approves | No code; `model.transfer` always proceeds to `t_approved` |
| A19 | No queue size limit | `model.ReviewPool` (unbounded) |
| A20 | Releases from the release_calendar | `calendar.release_calendar`; `model.ACHGate` |
| A21 | Next-day settlement at 08:30 | `calendar.receipt_day`, `calendar.release_calendar`, `calendar.settlement_time` |
| A22 | No settlement on weekends or the_holiday | `calendar.is_banking_day`, `calendar.release_calendar` |
| A23 | Releases have no size limit | `model.ACHGate` (each release takes the whole waiting list) |
| A24 | Random posting_delay | `arrivals.generate` (`posting_delay`); `derived.lognormal_params`; `model.ACHGate` |
| A25 | No ACH returns | No code |
| A26 | instant_push is a pure_delay | `model.transfer` (timeout, no resource) |
| A27 | Shifted lognormal push time | `arrivals.generate` (`push_time`); `config` push parameters |
| A28 | instant_push always succeeds | No code |
| A29 | $0.20 per instant-group transfer | `metrics.instant_cost`; `config.instant_cost` |
| A30 | One average fee | `metrics.instant_revenue` |
| A31 | $0.0035 per standard-group transfer | `metrics.standard_cost`; `config.standard_cost` |
| A32 | One-week terminating run from empty | `config.horizon_hours`; `week.run_model` (`until = t_end`); `week.status_at`; `metrics` (completed only) |
| A33 | Four combinations with crn | `rng.make_streams`; `arrivals.generate` (draw at birth); `experiment` (task enumeration); `analysis.paired_differences` |
| A34 | Upgrade multiplier by hour_of_week | `derived.upgrade_multiplier`; `derived.decision_rates` |
| A35 | the_holiday treated as a weekend day | `calendar.rate_table` (Sunday factor); `derived.upgrade_multiplier` (Sunday row) |
| A36 | $5.00 revenue per instant-group transfer | `metrics.instant_revenue`, `metrics.instant_profit`; `config.instant_revenue` |

---

## 10. Placeholders

These inputs have evidence_basis Unknown, or a form the assumptions leave open. Each has a default in `config.py` and is a candidate for a sensitivity_run.

| Input | Where | Note |
|---|---|---|
| Average arrival rates, hour-of-day and day-of-week factors | `config` | A02 gives total volume of about 1–2 million per day |
| m_H | `config` | A02; must be > 1 |
| Base cancel and upgrade shares | `config` | A09 |
| k_U | `config` | A34; must be > 1 |
| Screen time distribution and mean | `config`, `arrivals` | A13 says about 1 s; the distribution is not stated (default: exponential, mean 1 s) |
| q | `config` | A14 |
| Review mean | `config` | A15 (exponential, so the CV is fixed at 1) |
| release_clock_times | `config` | A20; FedACH deadlines are the candidates |
| Posting delay distribution, mean and CV | `config`, `arrivals` | A24 says "short random"; default lognormal |
| Push median and 99th percentile | `config` | A27 |
| Average fee | `config` | A30, A36 ($5.00) |

---

## 11. Decisions (resolved in Phase 0, 2026-12-01)

These were open before coding. They are recorded here and in `research_questions_and_metrics.md`.

1. **Q1(iii) population.** The average covers every flagged instant- or standard-group transfer whose manual_review **finished** by t_end (`t_approved ≤ t_end`), whether it is completed, at the ach_gate or in instant_push. Transfers still queued or still under review at t_end are excluded (at most c_m are excluded for being under review; the queued ones show in Q1(iv)).
2. **Q1(iv) and undetermined groups.** A standard_arrival still in its window at t_end (`group = -1`) is not counted under any group. It is reported as its own count, `in_window_at_t_end` (Q1(vii)). To compare design_regimes fairly, compare window standard in_system + in_window_at_t_end against no_window standard in_system.
3. **The ach_gate tie rule.** Approval at t ≤ t_rel catches the release, as `model.ACHGate` implements it. The deterministic trace tests it.
4. **Events at exactly t_end.** `env.run(until=t_end)` does not process events scheduled at exactly t_end, so a `t_final` equal to t_end would not be recorded. This has probability zero in a real run and is accepted; the deterministic trace keeps every event away from t_end. The vectorized `ACHGate` follows the same rule: it writes a standard transfer's `t_final` only if it is strictly before t_end.
5. **Staffing floor.** c_m = max(1, …), so q = 0 is a valid configuration (A17).
6. **Large c_m in tests.** Obtained by overriding `offered_load_ratio`; there is no c_m override.
7. **Review times (A15).** Exponential in every run; `review_cv` is removed.
8. **Staffing across combinations (A17).** One c_m for all four combinations, set from the regular transfer_regime's peak_hour at offered_load_ratio 1.0. The holiday peak ratio is a result.
9. **window_length = 0 check.** Kept. R2 uses `window_length`, not a hard-coded 1 h, and a zero total decision_rate means continue.

---

## 12. Rules for changing the code

- A new input goes in `config.py` with its A-number. A new derived quantity goes in `derived.py` with a test case in `test_calendar_and_parameters`.
- A new random input gets its own stream in `rng.STREAMS` and is drawn in `arrivals.generate`, never inside a process.
- A new column gets exactly one writer, added to the table in Section 4.3.
- A new assumption that adds state dependence (a release cap, staffing schedules, abandonment while queued) goes into `model.py` as process logic. Update Section 9.
- A change to a metric definition goes in `metrics.py` only. Saved tables (`save_tables`) are for inspection; re-scoring old results means rerunning the replications.
- Never reduce arrival volume or c_m to make a run faster; a smaller reviewer pool behaves differently at the same load.
- `python -m pytest` must pass before any change counts as done.
