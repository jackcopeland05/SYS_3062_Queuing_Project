# Research Questions and Metrics

Revised 2026-11-30. Terms follow `jargon.txt`. Supersedes the research question in `code/README.md`.

## Central question

How does the 1-hour window on standard_arrivals affect **(1) time_to_funds and (2) revenue from upgrades**, in the **regular transfer_regime** compared with the **holiday transfer_regime**?

Every metric is computed once per replication for each of the four combinations.

**Groups.** Metrics reported by group use the three groups in `jargon.txt`: **instant** (native_instant transfers plus upgrades), **standard** (standard_arrivals neither cancelled nor upgraded), and **cancelled** (standard_arrivals cancelled in the window). **Completed** means funds_available before t_end (t_final ≤ t_end).


## Q1: Does the window speed up or slow down funds delivery?

| # | Metric | Definition |
|---|---|---|
| i | Mean standard time_to_funds | Completed standard-group transfers only: excludes the cancelled group, upgrades, and transfers in_system at t_end; t_final − t0 (h) |
| ii | Mean instant time_to_funds | All completed instant-group transfers: native_instant transfers and upgrades; upgrades timed from their original request_time (A10) (h) |
| iii | Mean manual_review_wait, by group | Flagged transfers in the instant and standard groups whose manual_review **finished** by t_end (t_approved ≤ t_end), whether or not they are completed; wait = start of review − end of automated_screen (h). Transfers still queued or still under review at t_end are excluded. The cancelled group never reaches review. Shows whether upgrades slow the instant group and how far the standard group is pushed back |
| iv | Transfers in_system at t_end, by group | Count for the instant and standard groups (the cancelled group is never in_system); shows the truncation_bias in (i) and (ii). Transfers still in their window at t_end have no group and are counted in (vii) instead |
| v | Spread of standard time_to_funds | Standard deviation over the same transfers as (i) (h) |
| vi | Spread of instant time_to_funds | Standard deviation over the same transfers as (ii) (h) |
| vii | in_window_at_t_end | Count of standard_arrivals still in their window at t_end (always 0 under no_window). Under no_window these transfers would already be in the standard group, so compare window (iv, standard) + (vii) against no_window (iv, standard) |

Decisions recorded 2026-12-01 (Phase 0): the population of (iii) and the separate count (vii).

Spread, metrics (v) and (vi), measures variation across transfers within one replication. It is separate from the confidence intervals, which measure how each metric varies across replications.


## Q2: How much revenue does the window generate through upgrades?

| # | Metric | Definition |
|---|---|---|
| i | Number of cancels | Size of the cancelled group |
| ii | Number of upgrades | Number of standard_arrivals upgraded to instant |
| iii | Standard cost | Completed standard-group transfers x $0.0035 (A31) |
| iv | Instant cost | Completed instant-group transfers x $0.20 (A29) |
| v | Instant revenue | Completed instant-group transfers x $5.00 (A36) |
| vi | Instant profit | (v) − (iv) |

Cost and revenue are booked_at_completion. The cancelled group books neither.

## Remark on Number of Reviewers

- c_m is the same in all four combinations. It is set so the regular transfer_regime's peak_hour has an offered_load_ratio of 1.0 (A17). The holiday transfer_regime's peak ratio is a result, reported with each run. All findings hold at this staffing. No uncongested control is run; at a ratio of 1.0, queues still form at peak hours.
