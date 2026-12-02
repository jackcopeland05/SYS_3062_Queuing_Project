"""Turns a finished TransferTable into the metrics of research_questions_and_metrics.md.

One function per metric (code_architecture.md Section 6). A mean or standard
deviation over an empty population is NaN (undefined); the summary row carries
the count beside it. Cost and revenue are booked_at_completion: completed
transfers only, and the cancelled group books neither (A29-A31, A36).
"""

import numpy as np

from venmo_sim.table import Class, Group, Outcome, Status


def _completed(table, group):
    return (table.status == Status.COMPLETED) & (table.group == group)


def _ttf(table, group):
    rows = _completed(table, group)
    return table.t_final[rows] - table.t0[rows]


def n_completed(table, group):  # supporting: count behind Q1(i)/(ii) and Q2(iii)-(v)
    """Number of transfers in group with status completed (t_final <= t_end)."""
    return int(np.count_nonzero(_completed(table, group)))


def mean_ttf(table, group):  # Q1(i) for the standard group, Q1(ii) for the instant group
    """Mean time_to_funds, t_final - t0 (h), over completed transfers of group.

    Upgrades are in the instant group and timed from their original t0 (A10). NaN if none.
    """
    x = _ttf(table, group)
    return float(x.mean()) if x.size else np.nan


def sd_ttf(table, group):  # Q1(v) for the standard group, Q1(vi) for the instant group
    """Sample standard deviation (ddof=1) of time_to_funds over the rows of mean_ttf. NaN if fewer than 2."""
    x = _ttf(table, group)
    return float(x.std(ddof=1)) if x.size >= 2 else np.nan


def mean_manual_review_wait(table, group, t_end):  # Q1(iii), by group
    """Return (mean, n): manual_review_wait = t_mr_start - t_screen_end (h).

    Over flagged transfers of group whose review finished by t_end (t_approved <= t_end),
    completed or not. mean is NaN when n = 0 (undefined).
    """
    rows = (table.flagged & (table.group == group)
            & ~np.isnan(table.t_approved) & (table.t_approved <= t_end))
    waits = table.t_mr_start[rows] - table.t_screen_end[rows]
    return (float(waits.mean()) if waits.size else np.nan), int(waits.size)


def in_system_count(table, group):  # Q1(iv), for the instant and standard groups
    """Number of transfers in group still in_system at t_end (A32). Rows with group -1 are excluded."""
    return int(np.count_nonzero((table.status == Status.IN_SYSTEM) & (table.group == group)))


def in_window_at_t_end(table):  # Q1(vii)
    """Number of standard_arrivals still in their window at t_end (in_system with group -1)."""
    return int(np.count_nonzero((table.status == Status.IN_SYSTEM)
                                & (table.group == Group.UNDETERMINED)))


def n_cancels(table):  # Q2(i)
    """Size of the cancelled group."""
    return int(np.count_nonzero(table.group == Group.CANCELLED))


def n_upgrades(table):  # Q2(ii)
    """Number of standard_arrivals upgraded to instant in the window."""
    return int(np.count_nonzero(table.window_outcome == Outcome.UPGRADE))


def standard_cost(table, cfg):  # Q2(iii)
    """Completed standard-group transfers x cfg.standard_cost (A31)."""
    return n_completed(table, Group.STANDARD) * cfg.standard_cost


def instant_cost(table, cfg):  # Q2(iv)
    """Completed instant-group transfers x cfg.instant_cost (A29)."""
    return n_completed(table, Group.INSTANT) * cfg.instant_cost


def instant_revenue(table, cfg):  # Q2(v)
    """Completed instant-group transfers x cfg.instant_revenue (A30, A36)."""
    return n_completed(table, Group.INSTANT) * cfg.instant_revenue


def instant_profit(table, cfg):  # Q2(vi)
    """Instant revenue minus instant cost."""
    return instant_revenue(table, cfg) - instant_cost(table, cfg)


def utilization(table, c_m, t_end):  # supporting (course Step 5)
    """Reviewer-busy time, intervals [t_mr_start, min(t_approved, t_end)), divided by c_m x t_end."""
    started = ~np.isnan(table.t_mr_start)
    busy_end = np.fmin(table.t_approved[started], t_end)    # NaN (still in review) -> t_end
    return float((busy_end - table.t_mr_start[started]).sum()) / (c_m * t_end)


def queue_length_series(table, t_end):  # supporting (course Step 5; Little's law test)
    """Return (times, n_instant_queue, n_standard_queue): queue lengths as a step function.

    Each transfer is queued over [t_screen_end, t_mr_start), closed at t_end if still waiting.
    Lengths hold from times[k] to times[k+1]; times[0] = 0. Queue is chosen by group.
    """
    queued = table.flagged & ~np.isnan(table.t_screen_end)
    start = table.t_screen_end[queued]
    end = np.fmin(table.t_mr_start[queued], t_end)          # NaN (still waiting) -> t_end
    instant = (table.group[queued] == Group.INSTANT).astype(float)
    standard = 1.0 - instant

    times, idx = np.unique(np.concatenate(([0.0], start, end)), return_inverse=True)
    lengths = []
    for in_queue in (instant, standard):
        delta = np.concatenate(([0.0], in_queue, -in_queue))
        change = np.bincount(idx, weights=delta, minlength=times.size)
        lengths.append(np.rint(np.cumsum(change)).astype(np.int64))
    return times, lengths[0], lengths[1]


def time_average_queue_length(series, start, end):  # supporting (course Step 5; Little's law test)
    """Return (instant, standard) time-average queue lengths of a queue_length_series over [start, end)."""
    times, n_instant, n_standard = series
    step_end = np.append(times[1:], np.inf)
    duration = np.clip(np.minimum(step_end, end) - np.maximum(times, start), 0, None)
    span = end - start
    return float(duration @ n_instant) / span, float(duration @ n_standard) / span


def compute(table, cfg, derived):
    """Return every metric as one summary row (dict). c_m comes from derived; t_end is cfg.horizon_hours.

    Identifiers (study, rep, seed, c_m, config hash) are added by experiment.
    """
    t_end = cfg.horizon_hours
    wait_instant, n_wait_instant = mean_manual_review_wait(table, Group.INSTANT, t_end)
    wait_standard, n_wait_standard = mean_manual_review_wait(table, Group.STANDARD, t_end)
    series = queue_length_series(table, t_end)
    mean_iq, mean_sq = time_average_queue_length(series, 0.0, t_end)
    return {
        # Q1
        "mean_ttf_standard": mean_ttf(table, Group.STANDARD),                 # Q1(i)
        "mean_ttf_instant": mean_ttf(table, Group.INSTANT),                   # Q1(ii)
        "mean_manual_review_wait_instant": wait_instant,                      # Q1(iii)
        "mean_manual_review_wait_standard": wait_standard,                    # Q1(iii)
        "n_manual_review_wait_instant": n_wait_instant,                       # Q1(iii) count
        "n_manual_review_wait_standard": n_wait_standard,                     # Q1(iii) count
        "in_system_instant": in_system_count(table, Group.INSTANT),           # Q1(iv)
        "in_system_standard": in_system_count(table, Group.STANDARD),         # Q1(iv)
        "sd_ttf_standard": sd_ttf(table, Group.STANDARD),                     # Q1(v)
        "sd_ttf_instant": sd_ttf(table, Group.INSTANT),                       # Q1(vi)
        "in_window_at_t_end": in_window_at_t_end(table),                      # Q1(vii)
        # Q2
        "n_cancels": n_cancels(table),                                        # Q2(i)
        "n_upgrades": n_upgrades(table),                                      # Q2(ii)
        "standard_cost": standard_cost(table, cfg),                           # Q2(iii)
        "instant_cost": instant_cost(table, cfg),                             # Q2(iv)
        "instant_revenue": instant_revenue(table, cfg),                       # Q2(v)
        "instant_profit": instant_profit(table, cfg),                         # Q2(vi)
        # Supporting
        "n_completed_standard": n_completed(table, Group.STANDARD),           # count behind Q1(i), Q2(iii)
        "n_completed_instant": n_completed(table, Group.INSTANT),             # count behind Q1(ii), Q2(iv)-(vi)
        "n_standard_arrivals": int(np.count_nonzero(table.original_class == Class.STANDARD)),
        "n_native_instant": int(np.count_nonzero(table.original_class == Class.INSTANT)),
        "utilization": utilization(table, derived.c_m, t_end),                # course Step 5
        "mean_instant_queue": mean_iq,                                        # course Step 5
        "mean_standard_queue": mean_sq,                                       # course Step 5
        "max_instant_queue": int(series[1].max()),                            # course Step 5
        "max_standard_queue": int(series[2].max()),                           # course Step 5
    }
