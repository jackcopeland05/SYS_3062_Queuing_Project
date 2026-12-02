"""Every model input, with its A-number (system_assumptions_v3.txt).

Defaults are the most probable values from reports/Venmo cashout parameter
estimates.md; "Unknown" tags have no public evidence. Times are hours; clock
times are hours past midnight ET. Imports nothing from the project.
"""

import hashlib
import json
import math
from dataclasses import dataclass, fields

# --- Names ------------------------------------------------------------------

WINDOW = "window"            # design_regime (A06)
NO_WINDOW = "no_window"
DESIGN_REGIMES = (WINDOW, NO_WINDOW)

REGULAR = "regular"          # transfer_regime (A02)
HOLIDAY = "holiday"
TRANSFER_REGIMES = (REGULAR, HOLIDAY)

DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

# --- Calendar facts (not placeholders) ----------------------------------------

HOURS_PER_DAY = 24
DAYS_PER_WEEK = 7
HOURS_PER_WEEK = HOURS_PER_DAY * DAYS_PER_WEEK   # length of the hourly tables (A02, A07)
START_WEEKDAY = DAY_NAMES.index("Fri")           # t_start is a Friday (A32)
MONDAY = DAY_NAMES.index("Mon")
FIRST_WEEKEND_DAY = DAY_NAMES.index("Sat")       # Sat, Sun are not banking_days (A22)
SUNDAY = DAY_NAMES.index("Sun")                  # the_holiday uses Sunday's factor (A35)
SHARE_HORIZON_HOURS = 1.0                        # base_shares are calibrated at 1 hour (A09)


@dataclass(frozen=True)
class Config:
    """One combination's inputs, each tagged with its A-number and evidence basis."""

    # Experiment
    design_regime: str = WINDOW                  # A06, A33
    transfer_regime: str = REGULAR               # A02, A33
    t_start_clock: float = 17.0                  # A32: Friday 17:00 ET
    horizon_hours: float = 168.0                 # A32: t_end
    holiday_day_index: int = 3                   # A22, A32: the_holiday is the first Monday
    base_seed: int = 20261130                    # A33

    # Arrivals
    lam_standard: float = 43750.0                # A02 inferred: base rate per hour (70% of ~62.5k)
    lam_instant: float = 18750.0                 # A02 inferred: base rate per hour (30% instant)
    hour_of_day_factor: tuple = (                # A02 Unknown: index = hour of day
        0.50, 0.35, 0.25, 0.20, 0.20, 0.30, 0.50, 0.80, 1.05, 1.20, 1.30, 1.30,
        1.40, 1.30, 1.30, 1.30, 1.40, 1.50, 1.55, 1.55, 1.50, 1.30, 1.15, 0.80)
    day_of_week_factor: tuple = (                # A02 Unknown: Mon..Sun
        1.05, 1.00, 1.00, 1.05, 1.20, 0.90, 0.80)
    m_H: float = 1.25                            # A02 Unknown: pre_holiday_surge, > 1

    # Window
    window_length: float = 1.0                   # A06 documented
    base_cancel_share: float = 0.02              # A09 Unknown
    base_upgrade_share: float = 0.03             # A09 Unknown
    k_U: float = 2.0                             # A34 inferred (direction only)

    # Review
    screen_mean: float = 0.000277778             # A13: 1 s, conservative bound
    q: float = 0.02                              # A14 industry analogue
    review_mean: float = 0.0916667               # A15: 5.5 min (survey 5.6; benchmark cap 5.5)
    offered_load_ratio: float = 1.0              # A17

    # instant_push
    push_shift: float = 0.00138889               # A27: 5 s
    push_mu: float = -4.1814                     # A27: ln(55 s in hours), total median 60 s
    push_sigma: float = 1.50                     # A27: keeps 99th percentile at 30 min

    # ach_gate and settlement
    release_clock_times: tuple = (20.0,)         # A20 inferred: after 19:00 cutoff + window
    receipt_day_start: float = 3.0               # A21: receipt_day starts 03:00
    settlement_clock: float = 8.5                # A21: settlement at 08:30

    # Posting
    posting_mean: float = 1.0                    # A24 inferred
    posting_cv: float = 0.8                      # A24 inferred: time-zone spread of 9:00 local

    # Economics
    instant_cost: float = 0.25                   # A29: Visa Direct fees
    standard_cost: float = 0.0035                # A31
    instant_revenue: float = 4.00                # A30, A36: revenue-budget check


FIELD_NAMES = tuple(f.name for f in fields(Config))
_TUPLE_FIELDS = ("hour_of_day_factor", "day_of_week_factor", "release_clock_times")


def build_combination(design_regime, transfer_regime, overrides=None):
    """Return a validated Config for one combination with study overrides applied.

    Unknown override keys raise. day_of_week_factor may be a {"Mon": ...} dict.
    """
    overrides = dict(overrides or {})
    unknown = set(overrides) - set(FIELD_NAMES) | ({"design_regime", "transfer_regime"} & set(overrides))
    if unknown:
        raise ValueError(f"unknown or non-overridable config keys: {sorted(unknown)}")
    dow = overrides.get("day_of_week_factor")
    if isinstance(dow, dict):
        if set(dow) != set(DAY_NAMES):
            raise ValueError(f"day_of_week_factor needs exactly the keys {DAY_NAMES}")
        overrides["day_of_week_factor"] = tuple(dow[d] for d in DAY_NAMES)
    for name in _TUPLE_FIELDS:
        if name in overrides:
            overrides[name] = tuple(float(x) for x in overrides[name])
    cfg = Config(design_regime=design_regime, transfer_regime=transfer_regime, **overrides)
    validate(cfg)
    return cfg


def validate(cfg):
    """Raise ValueError listing every impossible input (A02, A09, A17, A20-A22, A32, A34).

    Hourly share sums and the staffing load check need derived.py and are made there.
    """
    errors = []

    def need(ok, message):
        if not ok:
            errors.append(message)

    need(cfg.design_regime in DESIGN_REGIMES, f"unknown design_regime {cfg.design_regime!r}")
    need(cfg.transfer_regime in TRANSFER_REGIMES, f"unknown transfer_regime {cfg.transfer_regime!r}")
    need(0 <= cfg.t_start_clock < HOURS_PER_DAY and float(cfg.t_start_clock).is_integer(),
         "t_start_clock must be a whole hour in [0, 24)")
    need(0 < cfg.horizon_hours <= HOURS_PER_WEEK, "horizon_hours must be in (0, 168]")
    holiday_weekday = (START_WEEKDAY + cfg.holiday_day_index) % DAYS_PER_WEEK
    need(1 <= cfg.holiday_day_index < DAYS_PER_WEEK and holiday_weekday < FIRST_WEEKEND_DAY,
         "holiday_day_index must be a weekday within the simulated_week")
    need(isinstance(cfg.base_seed, int) and cfg.base_seed >= 0, "base_seed must be a non-negative int")

    need(cfg.lam_standard >= 0 and cfg.lam_instant >= 0, "arrival rates must be >= 0")
    need(len(cfg.hour_of_day_factor) == HOURS_PER_DAY, "hour_of_day_factor needs 24 values")
    need(len(cfg.day_of_week_factor) == DAYS_PER_WEEK, "day_of_week_factor needs 7 values")
    need(all(f >= 0 for f in cfg.hour_of_day_factor + cfg.day_of_week_factor), "factors must be >= 0")
    if cfg.transfer_regime == HOLIDAY:
        need(cfg.m_H > 1, "m_H must be > 1 in the holiday transfer_regime")

    need(cfg.window_length >= 0, "window_length must be >= 0")
    need(cfg.base_cancel_share >= 0 and cfg.base_upgrade_share >= 0, "shares must be >= 0")
    need(cfg.base_cancel_share + cfg.base_upgrade_share < 1, "cancel share + upgrade share must be < 1")
    need(cfg.k_U >= 1, "k_U must be >= 1")

    need(cfg.screen_mean > 0 and cfg.review_mean > 0, "screen_mean and review_mean must be > 0")
    need(0 <= cfg.q <= 1, "q must be in [0, 1]")
    need(cfg.offered_load_ratio > 0, "offered_load_ratio must be > 0")

    need(cfg.push_shift >= 0 and cfg.push_sigma >= 0 and math.isfinite(cfg.push_mu),
         "push_shift and push_sigma must be >= 0, push_mu finite")
    need(len(cfg.release_clock_times) > 0
         and all(0 <= c < HOURS_PER_DAY for c in cfg.release_clock_times),
         "release_clock_times must be non-empty clock hours in [0, 24)")
    need(0 <= cfg.receipt_day_start < HOURS_PER_DAY and 0 <= cfg.settlement_clock < HOURS_PER_DAY,
         "receipt_day_start and settlement_clock must be in [0, 24)")
    need(cfg.posting_mean > 0 and cfg.posting_cv > 0, "posting_mean and posting_cv must be > 0")
    need(min(cfg.instant_cost, cfg.standard_cost, cfg.instant_revenue) >= 0, "economics must be >= 0")

    if errors:
        raise ValueError("invalid Config: " + "; ".join(errors))


def _canonical(field, value):
    """Float fields as float and tuple fields as float lists, so 168 and 168.0 hash alike."""
    if field.type is float:
        return float(value)
    if field.type is tuple:
        return [float(x) for x in value]
    return value


def config_hash(cfg):
    """SHA-256 fingerprint of every Config field, serialized as sorted JSON.

    Equal configs give equal hashes (ints given for float fields count as
    floats); changing any field changes the hash.
    """
    values = {f.name: _canonical(f, getattr(cfg, f.name)) for f in fields(cfg)}
    text = json.dumps(values, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
