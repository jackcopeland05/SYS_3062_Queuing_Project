# Test Conditions

SYS 3062 Queuing Lab Project, item (ii) · Written 2026-12-01 (Phase 0) · Terms follow `jargon.txt`; A-numbers refer to `system_assumptions_v3.txt`; section numbers refer to `code_architecture.md`.

This document states, in prose, the six verification tests that the code must pass. For each test it gives what is checked, the inputs, the expected result and the tolerance. `code_architecture.md` Section 7 lists the same tests in brief; where the two differ, this document is authoritative.

## General rules

- **Volume.** Every test that runs the full model uses the default arrival rates. Tests shorten the horizon; they never reduce arrival volume or c_m to save time. The one exception is the deterministic trace, which tests the order of events with a hand-built table and a hand-built `Derived` (c_m = 1). It does not stand in for a production run.
- **Seeds.** Every random test uses a fixed `base_seed` and replication, so a failure can be reproduced exactly.
- **Exact versus statistical checks.** Checks of formulas and event order are exact (equal, or within 1e-9 h where floating-point rounding can occur). Only `test_review_benchmark` is statistical, and its tolerance comes from the data (batch means), not from a hand-picked percentage.
- **Failures are reported, not worked around.** A tolerance is never loosened and a case is never removed to make a test pass.
- **Runtime: the whole suite runs on a laptop in 20 minutes or less.** `python -m pytest` is the development check and must never need Slurm or Rivanna. See the budget below.
- **Clock reference.** t = 0 is Friday 17:00 ET. Useful times: Fri 20:00 = 3; Sat 03:00 = 10; Sat 20:00 = 27; Sun 00:00 = 31; Sun 20:00 = 51; Mon 00:00 = 55; Mon 03:00 = 58; Mon 08:30 = 63.5; Mon 20:00 = 75; Tue 00:00 = 79; Tue 03:00 = 82; Tue 08:30 = 87.5; Wed 08:30 = 111.5; t_end = 168.

## Runtime budget

**Target:** `python -m pytest` finishes in **20 minutes or less** on the development laptop (Windows, one process, 16 GB). Full-week production runs are for Slurm. The tests never run a full week at full volume, except the trace, which has only nine transfers.

**How it is met.** Every model run in the tests uses a **6-hour horizon** (Friday 17:00 to 23:00) at full arrival volume. The benchmark's horizon is set by review_mean, as described below. The estimates assume the throughput in `code_architecture.md` Section 8: about 10 minutes per full-week replication, i.e. about 3.6 s per simulated hour. The budget assumes the laptop may be up to 3 times slower than that. Measured at Phase 3 checkpoint c (run in Phase 5): about 18.5 minutes for a full week of window/holiday (about 6.6 s per simulated hour), and the whole suite took 10.5 minutes, within budget.

| Test | Model runs | Simulated hours | Estimate | Budget |
|---|---|---|---|---|
| 1 `test_calendar_and_parameters` | none | – | seconds | 0.5 min |
| 2 `test_routers` | none | – | seconds | 0.5 min |
| 3 `test_conservation` | 4 × 6 h | 24 | ~1.5 min | 4 min |
| 4 `test_review_benchmark` | 1 × (65 × review_mean); q = 1 | ≤ 6 | ~1 min | 4 min |
| 5 `test_extreme_and_trace` | 5 × 6 h, plus the 9-transfer trace | 30 | ~2 min | 6 min |
| 6 `test_reproducibility` | 2 × 6 h; the crn and replication checks use `arrivals.generate` only | 12 | ~1 min | 3 min |
| **Total** | | | **~6 min** | **18 min** |

**Rules that keep it within budget.**
- Shorten the horizon, never the volume or c_m. A 6-hour horizon still covers the window, both review stages, instant_push and the first ach_gate release (Friday 20:00, t = 3). The deterministic trace covers settlement and posting.
- The benchmark requires `review_mean ≤ 5.5 min`, so that 65 × review_mean ≤ 6 h. If the Phase 1 default is larger, the benchmark must be revisited before the code is written, not shortened silently.
- **Checking the budget.** At Phase 3 checkpoint c (`implementation_plan.txt`), time one full-week run and run `python -m pytest --durations=0` (built into pytest). If the suite exceeds 20 minutes, shorten horizons within the limits above. If that is not enough, raise it as a problem rather than dropping cases.

---

## File `tests/test_components.py`

### Test 1: `test_calendar_and_parameters`

**Purpose.** Check the calendar and every derived quantity against hand-worked values before any simulation is built on them. Everything here is exact.

**Settlement and the_holiday (A20–A22).** These cases use the holiday transfer_regime with `release_clock_times = [20:00]`, so there is one release a day at t = 3, 27, 51, 75, 99, 123, 147.
- A transfer approved Friday evening before the Friday 20:00 release (e.g. t = 2) is released at t = 3, and settlement is **Tuesday 08:30 (t = 87.5)**. In the regular transfer_regime the same release settles Monday 08:30 (t = 63.5).
- A transfer approved after the Sunday 20:00 release (e.g. t = 52) finds no Monday release: the Monday 20:00 release (t = 75) falls in the_holiday's receipt_day and is excluded. It waits for Tuesday's release (t = 99) and settles **Wednesday 08:30 (t = 111.5)**.
- The Sunday 20:00 release (t = 51) settles Tuesday 08:30 (t = 87.5).
- No release in the holiday calendar falls in [58, 82), the_holiday's receipt_day (Monday 03:00 to Tuesday 02:59). With `release_clock_times = [02:30, 20:00]`, the Tuesday 02:30 release (t = 81.5) belongs to Monday's receipt_day and is also excluded.
- `settlement_time` (scalar) agrees with `release_calendar` (arrays) for every release.

**receipt_day boundary (A21).** Saturday 02:59 (t = 9 + 59/60) belongs to Friday's receipt_day (day 0), and Saturday 03:00 (t = 10) to Saturday's (day 1).

**rate_table (A02, A35).** In the holiday transfer_regime:
- for t in [0, 55) (Friday 17:00 through Sunday 23:59), both arrival_rates equal the regular rates × m_H;
- for t in [55, 79) (the_holiday), they use Sunday's day-of-week factor;
- for t ≥ 79, they equal the regular rates exactly.

**upgrade_multiplier (A34, A35).** u equals k_U × s in the elevated_upgrade_period and s elsewhere. The period is hours [0, 55) in the regular transfer_regime and [0, 79) in the holiday one. The scale s is the same in both and makes the regular week's standard_arrival-weighted average of u equal 1 (to 1e-12).

**decision_rates (A07, A09).** For every hour_of_week h, with α = cancel rate and υ = upgrade rate:
- cancel share α/(α+υ) · (1 − e^−(α+υ)) = 0.02 (to 1e-12);
- upgrade share υ/(α+υ) · (1 − e^−(α+υ)) = 0.03 · u(h) (to 1e-12);
- averaged over the regular week's standard_arrivals, the upgrade share is 0.03 (to 1e-12); in the holiday week it is **greater** than 0.03 (a result, A35);
- with both base shares set to 0, every rate is 0 and no error is raised;
- shares whose sum is ≥ 1 in some hour raise an error.

**lognormal_params (A24).** The returned (μ, σ) give back the target mean, exp(μ + σ²/2), and CV, √(e^σ² − 1), to 1e-12.

**staffing (A17).**
- c_m equals max(1, ⌈max_h a(h) / 1.0⌉), computed independently in the test from the regular rate_table.
- The holiday configuration gives the **same** c_m as the regular one.
- `peak_offered_load_ratio` is in (1 − 1/c_m, 1.0] for regular and equals max_h holiday a(h) / c_m for holiday.
- q = 0 gives c_m = 1.
- A configuration whose weekly mean a(h)/c_m is ≥ 1 raises an error. Example: every hour-of-day and day-of-week factor set to 1, with `offered_load_ratio = 1.5`.

**Config defaults match the stand-ins.** Every key in `standin_inputs.json` equals the `Config` default of the same name, exactly (`day_of_week_factor` compared in Mon..Sun order). This catches drift between the two files, since `config.py` copies the values as literals.

### Test 2: `test_routers`

**Purpose.** Check R1–R5 and `group_of` with hand-picked values, independently of SimPy. Exact.

- **R1 (A06, A11):** in no_window, no transfer enters the window. In window, standard_arrivals enter and native_instant transfers never do.
- **R2 (A07–A09):** with α = υ = 0.5 per hour and window_length = 1:
  - E = 0.5, U = 0.25 gives cancel after 0.5 h;
  - E = 0.5, U = 0.75 gives upgrade after 0.5 h;
  - E = 1.0 (T exactly equal to window_length) gives continue after 1 h;
  - E = 3.0 gives continue after 1 h;
  - with α = υ = 0, any E gives continue after window_length (here also window_length = 0, giving a delay of 0).
- **R3 (A14):** returns the birth draw unchanged.
- **R4 (A10, A16):** priority 0 for current_class instant, including an upgrade; priority 1 for standard.
- **R5 (A10, A12):** instant, including an upgrade, goes to instant_push; standard goes to the ach_gate.
- **group_of:** native_instant gives instant; upgrade gives instant; continue gives standard; a standard_arrival in no_window gives standard; cancel gives cancelled.

---

## File `tests/test_model.py`

### Test 3: `test_conservation`

**Purpose.** Check that no transfer is lost, duplicated or sent backwards in time, in all four combinations.

**Inputs.** Default configuration, replication 0, horizon 6 h (Friday 17:00 to 23:00), `check_invariants = true`. This horizon covers the window, both review stages, instant_push and the first ach_gate release (t = 3). Settlement and posting first happen on Monday, so standard-group completion is checked by the deterministic trace (Test 5) instead.

**Expected.**
- Every row has exactly one status: cancelled, completed or in_system.
- For each original_class: arrivals = cancelled + completed + in_system.
- Along every row, the timestamps that are set never decrease (t0 ≤ t_window_end ≤ t_screen_end ≤ t_mr_start ≤ t_approved ≤ t_release ≤ t_settlement ≤ t_final), and every stage reached has its timestamp.
- In both no_window combinations: no cancelled transfers, no window_outcome other than NONE, and `in_window_at_t_end = 0`.
- In both window combinations: every row with group −1 is a standard_arrival with t0 > t_end − window_length, and their number equals `in_window_at_t_end`.

### Test 4: `test_review_benchmark`

**Purpose.** Check the ReviewPool (c_m reviewers, instant-first priority, FIFO within each class) against queueing theory under real load. Review times are exponential in production (A15), so with Poisson arrivals and constant rates, manual_review is exactly an M/M/c queue.

**Inputs.**
- regular transfer_regime, no_window, q = 1, every hour-of-day and day-of-week factor set to 1. The arrival rate is then constant at λ = lam_standard + lam_instant, at full default volume.
- `m_H` = 1.0 (added in Phase 3, 2026-12-01). `staffing` also checks the holiday transfer_regime's weekly mean load against c_m. With flat factors and the default m_H = 1.3, that mean is about 1.098 a, which exceeds c_m ≈ a + √a, so the configuration would be rejected before the run. m_H has no effect on this regular-regime run itself; `validate` requires m_H > 1 only in the holiday transfer_regime.
- `screen_mean` = 1e-6 h, so arrivals to manual_review are still Poisson.
- Offered load a = λ · review_mean. `offered_load_ratio` is set to a / (a + √a). This gives c_m ≈ a + √a and a probability of waiting of about 0.2, so the test checks real queueing rather than an almost-empty queue. In this staffing regime the queue settles within a few review times, which keeps the run short.
- Warm-up W = 10 × review_mean, measurement window M = 50 × review_mean, horizon W + M + 5 × review_mean = 65 × review_mean (≤ 6 h; see the runtime budget). The tail ensures every measured transfer has started review.
- The measured population is every transfer with t_screen_end in [W, W + M).

**Expected.**
- Every measured transfer has a `t_mr_start`.
- **Erlang C, mean wait:** the exact M/M/c mean wait W_q = C(c_m, a) / (c_m μ − λ), with μ = 1/review_mean, lies inside the 99% confidence interval of the simulated mean manual_review_wait. The interval comes from 10 consecutive batches of the measurement window, each 5 × review_mean long (batch means).
- **Erlang C, probability of waiting:** C(c_m, a) lies inside the 99% batch-means interval of the fraction of measured transfers with a positive wait.
- **Little's law:** the time-average number in both queues over [W, W + M), from `metrics.queue_length_series` and `metrics.time_average_queue_length` (intervals [t_screen_end, t_mr_start)), equals λ × the measured mean wait within 2%.
- **Priority:** the instant group's mean wait is strictly less than the standard group's.

---

## File `tests/test_conditions.py`

### Test 5: `test_extreme_and_trace`

**Purpose.** Check degenerate and extreme settings where the right answer is known, and follow a handful of transfers step by step.

**Case 5a, q = 0.** Default configuration with q = 0, window regular combination, horizon 6 h. No transfer is flagged, no `t_mr_start` is set, c_m = 1, and Q1(iii) is reported as undefined with a count of 0: `metrics.mean_manual_review_wait` returns `(NaN, 0)` for both the instant and standard groups.

**Case 5b, very large c_m.** `offered_load_ratio = 0.01` (c_m about 100 times the regular peak load), both regular combinations, horizon 6 h. Every flagged transfer whose review started has a manual_review_wait of exactly 0.

**Case 5c, a zero-length window equals no window (A11, A33).** Regular transfer_regime, base cancel and upgrade shares 0, `window_length = 0`, horizon 6 h, the same seed for both design_regimes. Compared row by row, window and no_window give **identical** values (NaN equal to NaN) for t_screen_end, t_mr_start, t_approved, t_release, t_settlement, t_final, group and status. In the window run every standard_arrival has window_outcome continue and t_window_end = t0. This checks that the window design_regime differs from no_window only through the window.

**Case 5d, deterministic trace.** A hand-built table run through `week.run_model`, with every timestamp compared to the values below (to 1e-9 h). Every input is a power-of-two fraction, so the expected times are exact in floating point. No event falls at exactly t_end (decision 4 in `code_architecture.md` Section 11).

Setup:
- window design_regime, regular transfer_regime, horizon 168 h;
- a hand-built `Derived`: c_m = 1; α = υ = 0.5 per hour in every hour (so T = E hours, and U < 0.5 means cancel); one release a day at 20:00, at t = 3, 27, 51, 75, 99, 123, 147, settling at t = 63.5, 63.5, 63.5, 87.5, 111.5, 135.5, 159.5. The test also checks that `calendar.release_calendar` with `release_clock_times = [20:00]` produces these same arrays;
- constant delays for every row: screen_time = 0.125, review_time = 0.5, push_time = 0.0625, posting_delay = 0.25.

Inputs (one row per transfer, in t0 order):

| Row | Purpose | original_class | t0 | E_window | U_window | flagged |
|---|---|---|---|---|---|---|
| 0 | flagged continue, waits behind an instant transfer | standard | 0.0 | 2.0 | 0.5 | yes |
| 1 | upgrade, flagged, jumps the standard_queue | standard | 0.5 | 0.75 | 0.75 | yes |
| 2 | native_instant, flagged, occupies the only reviewer | instant | 0.875 | 0.25 | 0.25 | yes |
| 3 | cancel | standard | 5.0 | 0.5 | 0.25 | yes |
| 4 | native_instant, not flagged | instant | 10.0 | 0.25 | 0.25 | no |
| 5 | weekend approval that settles Monday; T exactly equal to window_length | standard | 30.0 | 1.0 | 0.25 | no |
| 6 | tie: approved exactly at the Monday 20:00 release | standard | 73.875 | 3.0 | 0.5 | no |
| 7 | left at the ach_gate at t_end (no release after Thursday 20:00) | standard | 150.0 | 4.0 | 0.5 | no |
| 8 | still in its window at t_end | standard | 167.5 | 2.0 | 0.5 | no |

Rows 2 and 4 have window draws that would cause a cancel if they were used. This checks that native_instant transfers skip the window.

Expected timestamps ("–" means NaN):

| Row | outcome | group | t_window_end | t_screen_end | t_mr_start | t_approved | t_release | t_settlement | t_final | status |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | continue | standard | 1.0 | 1.125 | 2.0 | 2.5 | 3.0 | 63.5 | 63.75 | completed |
| 1 | upgrade | instant | 1.25 | 1.375 | 1.5 | 2.0 | – | – | 2.0625 | completed |
| 2 | none | instant | – | 1.0 | 1.0 | 1.5 | – | – | 1.5625 | completed |
| 3 | cancel | cancelled | 5.5 | – | – | – | – | – | – | cancelled |
| 4 | none | instant | – | 10.125 | – | 10.125 | – | – | 10.1875 | completed |
| 5 | continue | standard | 31.0 | 31.125 | – | 31.125 | 51.0 | 63.5 | 63.75 | completed |
| 6 | continue | standard | 74.875 | 75.0 | – | 75.0 | 75.0 | 87.5 | 87.75 | completed |
| 7 | continue | standard | 151.0 | 151.125 | – | 151.125 | – | – | – | in_system |
| 8 | none | −1 | – | – | – | – | – | – | – | in_system |

What the trace shows:
- **Priority (A16):** at t = 1.5, when row 2 finishes, the only reviewer has two transfers waiting. Row 0 (standard) has waited since 1.125 and row 1 (upgrade, instant) since 1.375. Row 1 is served first; row 0 starts at 2.0. Its manual_review_wait is 0.875 h.
- **Tie rule (decision 3):** row 6 is approved at t = 75.0, exactly the release time, and leaves on that release. Under a strict "<" rule it would leave at t = 99 and settle at t = 111.5.
- **Weekend settlement (A21, A22):** row 0 is approved Friday at 19:30 and row 5 just after midnight on Sunday (00:07:30). Both settle Monday 08:30.
- **t_end (A32):** row 7 has no release left in the simulated_week. Row 8's window would end at 168.5, after t_end, so its window_outcome, current_class and group stay undetermined.

Expected metrics from the trace. Case 5d checks every value below against `metrics.compute` on the trace table (to 1e-9; Phase 4):
- completed 6, cancelled 1, in_system 2; standard_arrivals: 4 completed, 1 cancelled, 2 in_system; native_instant: 2 completed.
- Q1(i) mean standard time_to_funds = (63.75 + 33.75 + 13.875) / 3 = 37.125 h.
- Q1(ii) mean instant time_to_funds = (0.6875 + 1.5625 + 0.1875) / 3 = 0.8125 h.
- Q1(iii) mean manual_review_wait: instant (0 + 0.125) / 2 = 0.0625 h; standard 0.875 h.
- Q1(iv) in_system: instant 0, standard 1. Q1(vii) in_window_at_t_end = 1.
- Q2: cancels 1, upgrades 1, standard cost 3 × $0.0035 = $0.0105, instant cost 3 × $0.20 = $0.60, instant revenue 3 × $5.00 = $15.00, instant profit $14.40.
- utilization: 1.5 reviewer-hours busy / (1 × 168) ≈ 0.00893.
- Queues: row 1 waits in instant_queue over [1.375, 1.5) and row 0 in standard_queue over [1.125, 2.0), so the time-average lengths over [0, 168) are 0.125 / 168 and 0.875 / 168, and each queue's maximum is 1.
- Supporting counts: 7 standard_arrivals, 2 native_instant; completed standard 3, completed instant 3; Q1(iii) counts instant 2, standard 1.

### Test 6: `test_reproducibility`

**Purpose.** Check that results can be reproduced and traced to their inputs, and that crn holds (A33).

**Inputs.** Default configuration, horizon 6 h. Only the "same inputs, same output" check runs the model (twice). The replication and crn checks compare birth columns, so they call `arrivals.generate` alone, which takes seconds.

**Expected.**
- **Same inputs, same output:** the same (configuration, base_seed, replication) run twice gives identical tables in every column (bitwise, NaN equal to NaN).
- **Different replications differ:** replications 0 and 1 give different t0 arrays.
- **config_hash:** changing any single Config field (parametrized over every field) changes `config_hash`; the unchanged configuration gives the same hash twice, and `horizon_hours = 168` hashes the same as `168.0`.
- **crn:** within a replication and transfer_regime, every birth column (t0, original_class, E_window, U_window, screen_time, flagged, review_time, push_time, posting_delay) is identical between the window and no_window design_regimes.
