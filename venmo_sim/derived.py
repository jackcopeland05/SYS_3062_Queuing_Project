"""Quantities that follow from the inputs, collected in a frozen Derived (code_architecture.md Section 6).

Built in Phase 1. compute(cfg) is called once per combination.
"""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from venmo_sim import calendar
from venmo_sim.config import (HOLIDAY, HOURS_PER_DAY, HOURS_PER_WEEK, MONDAY,
                              REGULAR, SHARE_HORIZON_HOURS, START_WEEKDAY,
                              DAYS_PER_WEEK, TRANSFER_REGIMES)


def _with_regime(cfg, transfer_regime):
    return dataclasses.replace(cfg, transfer_regime=transfer_regime)


def elevated_period_end(cfg):
    """End (simulation hours) of the elevated_upgrade_period: through Sunday 23:59, or the_holiday 23:59 (A34, A35)."""
    first_monday = (MONDAY - START_WEEKDAY) % DAYS_PER_WEEK
    end = first_monday * HOURS_PER_DAY - cfg.t_start_clock
    if cfg.transfer_regime == HOLIDAY:
        end = max(end, (cfg.holiday_day_index + 1) * HOURS_PER_DAY - cfg.t_start_clock)
    return end


def _upgrade_shape(cfg):
    hours = np.arange(HOURS_PER_WEEK)
    return np.where(hours < elevated_period_end(cfg), cfg.k_U, 1.0)


def upgrade_multiplier(cfg):
    """u[168]: k_U x s in the elevated_upgrade_period, s elsewhere (A34, A35).

    s makes the regular week's standard_arrival-weighted mean of u equal 1, always
    computed from the regular transfer_regime.
    """
    regular = _with_regime(cfg, REGULAR)
    lam_s, _ = calendar.rate_table(regular)
    scale = lam_s.sum() / (lam_s * _upgrade_shape(regular)).sum()
    return scale * _upgrade_shape(cfg)


def decision_rates(cfg):
    """(cancel_rate[168], upgrade_rate[168]) per hour reproducing the 1-hour shares exactly (A07, A09).

    Raises if cancel + upgrade share >= 1 in any hour; zero shares give zero rates.
    """
    p_c = np.full(HOURS_PER_WEEK, cfg.base_cancel_share)
    p_u = cfg.base_upgrade_share * upgrade_multiplier(cfg)
    total_share = p_c + p_u
    if np.any(total_share >= 1):
        raise ValueError("cancel share + upgrade share >= 1 in some hour_of_week (A09)")
    total_rate = -np.log1p(-total_share) / SHARE_HORIZON_HOURS
    with np.errstate(invalid="ignore", divide="ignore"):
        cancel_rate = np.where(total_share > 0, total_rate * p_c / total_share, 0.0)
    upgrade_rate = total_rate - cancel_rate
    return cancel_rate, upgrade_rate


def lognormal_params(mean, cv):
    """(mu, sigma) of a lognormal with the given mean and CV: sigma^2 = ln(1+cv^2), mu = ln(mean) - sigma^2/2 (A24)."""
    sigma2 = math.log1p(cv * cv)
    return math.log(mean) - sigma2 / 2, math.sqrt(sigma2)


def offered_load(cfg, transfer_regime):
    """a[168] = (lam_S + lam_I) x q x review_mean for transfer_regime, no_window arrivals (A17)."""
    lam_s, lam_i = calendar.rate_table(_with_regime(cfg, transfer_regime))
    return (lam_s + lam_i) * cfg.q * cfg.review_mean


def staffing(cfg):
    """c_m = max(1, ceil(max regular a(h) / offered_load_ratio)), the same for every combination (A17).

    Raises if mean a(h) / c_m >= 1 in either transfer_regime.
    """
    c_m = max(1, math.ceil(offered_load(cfg, REGULAR).max() / cfg.offered_load_ratio))
    for regime in TRANSFER_REGIMES:
        mean_ratio = offered_load(cfg, regime).mean() / c_m
        if mean_ratio >= 1:
            raise ValueError(f"weekly mean offered_load / c_m = {mean_ratio:.4f} >= 1 in {regime} (A17)")
    return c_m


def peak_offered_load_ratio(cfg, c_m):
    """max a(h) / c_m for cfg's own transfer_regime; a result for holiday (A17)."""
    return float(offered_load(cfg, cfg.transfer_regime).max() / c_m)


def _frozen(array):
    array = np.asarray(array, dtype=float)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class Derived:
    """Everything the model needs beyond Config. Tests may build one by hand."""
    cancel_rate: np.ndarray          # [168] per hour_of_week (A07, A09)
    upgrade_rate: np.ndarray         # [168] per hour_of_week (A07, A09, A34)
    c_m: int                         # reviewers (A17)
    peak_offered_load_ratio: float   # result for this transfer_regime (A17)
    posting_mu: float                # posting_delay lognormal (A24)
    posting_sigma: float
    release_times: np.ndarray        # ach_gate releases (A20, A22)
    settlement_times: np.ndarray     # settlement of each release (A21, A22)


def compute(cfg):
    """Build the Derived for one combination."""
    cancel_rate, upgrade_rate = decision_rates(cfg)
    c_m = staffing(cfg)
    posting_mu, posting_sigma = lognormal_params(cfg.posting_mean, cfg.posting_cv)
    release_times, settlement_times = calendar.release_calendar(cfg)
    return Derived(
        cancel_rate=_frozen(cancel_rate),
        upgrade_rate=_frozen(upgrade_rate),
        c_m=c_m,
        peak_offered_load_ratio=peak_offered_load_ratio(cfg, c_m),
        posting_mu=posting_mu,
        posting_sigma=posting_sigma,
        release_times=_frozen(release_times),
        settlement_times=_frozen(settlement_times),
    )
