"""Clock time and the banking calendar. All holiday logic lives here.

Simulation time t is hours since t_start (Friday, cfg.t_start_clock ET).
Day index 0 is the run's first Friday; the weekday of day d is
(START_WEEKDAY + d) mod 7, Mon = 0.
"""

import math
import numpy as np

from venmo_sim.config import (DAYS_PER_WEEK, FIRST_WEEKEND_DAY, HOLIDAY,
                              HOURS_PER_DAY, HOURS_PER_WEEK, START_WEEKDAY,
                              SUNDAY)


def clock(t, cfg):
    """Return (day_index, hour_of_day) for simulation time t (A32)."""
    absolute = t + cfg.t_start_clock
    day = math.floor(absolute / HOURS_PER_DAY)
    return day, absolute - day * HOURS_PER_DAY


def hour_of_week(t, cfg):
    """Index of the 168 hourly tables: whole hours since t_start (A02, A07). Accepts arrays."""
    return np.floor(t).astype(np.int64)


def weekday(day_index):
    """Weekday of a day_index, Mon = 0 ... Sun = 6."""
    return (START_WEEKDAY + day_index) % DAYS_PER_WEEK


def is_holiday_day(day_index, cfg):
    """True if day_index is the_holiday (holiday transfer_regime only) (A22)."""
    return cfg.transfer_regime == HOLIDAY and day_index == cfg.holiday_day_index


def holiday_start(cfg):
    """Simulation time at which the_holiday's day starts (end of the pre_holiday_surge)."""
    return cfg.holiday_day_index * HOURS_PER_DAY - cfg.t_start_clock


def rate_table(cfg):
    """Return (lam_standard[168], lam_instant[168]) for cfg's transfer_regime (A02, A35).

    Rate = base rate x hour-of-day factor x day-of-week factor, factors used as given.
    Holiday: x m_H before the_holiday; the_holiday uses Sunday's factor.
    """
    shape = np.empty(HOURS_PER_WEEK)
    for h in range(HOURS_PER_WEEK):
        day, hour = clock(h, cfg)
        dow = SUNDAY if is_holiday_day(day, cfg) else weekday(day)
        shape[h] = cfg.hour_of_day_factor[int(hour)] * cfg.day_of_week_factor[dow]
    if cfg.transfer_regime == HOLIDAY:
        surge = np.arange(HOURS_PER_WEEK) < holiday_start(cfg)
        shape[surge] *= cfg.m_H
    return cfg.lam_standard * shape, cfg.lam_instant * shape


def is_banking_day(day_index, cfg):
    """A weekday that is not the_holiday (A22)."""
    return weekday(day_index) < FIRST_WEEKEND_DAY and not is_holiday_day(day_index, cfg)


def receipt_day(t, cfg):
    """day_index of the receipt_day (receipt_day_start to the next, e.g. 03:00-02:59) holding t (A21)."""
    return math.floor((t + cfg.t_start_clock - cfg.receipt_day_start) / HOURS_PER_DAY)


def settlement_time(t_release, cfg):
    """settlement of a release: settlement_clock on the next banking_day after its receipt_day (A21, A22)."""
    day = receipt_day(t_release, cfg) + 1
    while not is_banking_day(day, cfg):
        day += 1
    return day * HOURS_PER_DAY + cfg.settlement_clock - cfg.t_start_clock


def release_calendar(cfg):
    """Return (release_times[], settlement_times[]) for releases in [0, horizon_hours) (A20-A22).

    Releases whose receipt_day is the_holiday are excluded.
    """
    last_day = math.ceil((cfg.horizon_hours + cfg.t_start_clock) / HOURS_PER_DAY)
    releases = []
    for day in range(last_day + 1):
        for c in cfg.release_clock_times:
            t = day * HOURS_PER_DAY + c - cfg.t_start_clock
            if 0 <= t < cfg.horizon_hours and not is_holiday_day(receipt_day(t, cfg), cfg):
                releases.append(t)
    releases = np.array(sorted(releases), dtype=float)
    settlements = np.array([settlement_time(t, cfg) for t in releases], dtype=float)
    return releases, settlements
