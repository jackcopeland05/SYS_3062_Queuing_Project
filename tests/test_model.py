"""Tests 3 (test_conservation) and 4 (test_review_benchmark) of documentation/test_conditions.md.

Little's law here is computed from the table's queue intervals. Phase 4 switches
it to metrics.queue_length_series once metrics.py exists.
"""

import math

import numpy as np
import pytest
from scipy import stats
from tqdm import tqdm

from venmo_sim import week
from venmo_sim.config import (DESIGN_REGIMES, HOURS_PER_DAY, DAYS_PER_WEEK, NO_WINDOW,
                              REGULAR, TRANSFER_REGIMES, Config, build_combination)
from venmo_sim.table import Class, Group, Outcome, Status

REP = 0


# --- Test 3: conservation (A32) ---------------------------------------------

CONSERVATION_HORIZON = 6.0      # Friday 17:00 to 23:00 (runtime budget)


@pytest.mark.parametrize("design_regime", DESIGN_REGIMES)
@pytest.mark.parametrize("transfer_regime", TRANSFER_REGIMES)
def test_conservation(design_regime, transfer_regime):
    cfg = build_combination(design_regime, transfer_regime, {"horizon_hours": CONSERVATION_HORIZON})
    tb, _, _ = week.simulate(cfg, REP, check=True, progress=tqdm)     # check_invariants covers time order and stages

    statuses = (Status.IN_SYSTEM, Status.COMPLETED, Status.CANCELLED)
    assert np.isin(tb.status, statuses).all()
    for cls in (Class.STANDARD, Class.INSTANT):
        rows = tb.original_class == cls
        assert sum(np.count_nonzero(rows & (tb.status == s)) for s in statuses) == np.count_nonzero(rows)

    undetermined = tb.group == Group.UNDETERMINED
    in_window_at_t_end = np.count_nonzero((tb.status == Status.IN_SYSTEM) & undetermined)
    if design_regime == NO_WINDOW:
        assert not (tb.group == Group.CANCELLED).any()
        assert (tb.window_outcome == Outcome.NONE).all()
        assert in_window_at_t_end == 0
    else:
        assert (tb.original_class[undetermined] == Class.STANDARD).all()
        assert (tb.t0[undetermined] > cfg.horizon_hours - cfg.window_length).all()
        assert np.count_nonzero(undetermined) == in_window_at_t_end


# --- Test 4: review benchmark (A15-A17; M/M/c) -------------------------------

WARMUP, MEASURE, TAIL = 10, 50, 5       # in units of review_mean
N_BATCHES = 10                          # each 5 x review_mean long
CONFIDENCE = 0.99
LITTLE_TOL = 0.02


def erlang_c(c, a):
    """Probability of waiting in M/M/c with offered load a, via the Erlang B recursion."""
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b / (1 - (a / c) * (1 - b))


def batch_interval(values, batch):
    """99% batch-means confidence interval of the mean of values."""
    means = np.array([values[batch == k].mean() for k in range(N_BATCHES)])
    half = stats.t.ppf(0.5 + CONFIDENCE / 2, N_BATCHES - 1) * means.std(ddof=1) / math.sqrt(N_BATCHES)
    return means.mean() - half, means.mean() + half


@pytest.fixture(scope="module")
def benchmark():
    """One run: no_window, q = 1, constant rates, near-zero screen, c_m about a + sqrt(a).

    m_H = 1.0 keeps the holiday load check in staffing from rejecting the flat
    factors (test_conditions.md, Test 4 inputs).
    """
    defaults = Config()
    lam = defaults.lam_standard + defaults.lam_instant
    rm = defaults.review_mean
    a = lam * rm
    cfg = build_combination(NO_WINDOW, REGULAR, {
        "q": 1.0,
        "hour_of_day_factor": [1.0] * HOURS_PER_DAY,
        "day_of_week_factor": [1.0] * DAYS_PER_WEEK,
        "m_H": 1.0,
        "screen_mean": 1e-6,
        "offered_load_ratio": a / (a + math.sqrt(a)),
        "horizon_hours": (WARMUP + MEASURE + TAIL) * rm,
    })
    tb, info, _ = week.simulate(cfg, REP, progress=tqdm)

    start, end = WARMUP * rm, (WARMUP + MEASURE) * rm
    measured = (tb.t_screen_end >= start) & (tb.t_screen_end < end)
    waits = tb.t_mr_start[measured] - tb.t_screen_end[measured]
    batch = np.floor((tb.t_screen_end[measured] - start) / (MEASURE * rm / N_BATCHES)).astype(int)
    batch = np.minimum(batch, N_BATCHES - 1)     # rounding at the window's right edge
    return {"tb": tb, "c_m": info.c_m, "lam": lam, "mu": 1 / rm, "a": a,
            "start": start, "end": end, "measured": measured, "waits": waits, "batch": batch}


def check_every_measured_transfer_started(b):
    assert not np.isnan(b["waits"]).any()


def check_erlang_c_mean_wait(b):
    w_q = erlang_c(b["c_m"], b["a"]) / (b["c_m"] * b["mu"] - b["lam"])
    low, high = batch_interval(b["waits"], b["batch"])
    assert low <= w_q <= high, f"W_q {w_q:.3e} outside ({low:.3e}, {high:.3e})"


def check_erlang_c_probability_of_waiting(b):
    p_wait = erlang_c(b["c_m"], b["a"])
    low, high = batch_interval((b["waits"] > 0).astype(float), b["batch"])
    assert low <= p_wait <= high, f"C {p_wait:.4f} outside ({low:.4f}, {high:.4f})"


def check_littles_law(b):
    tb = b["tb"]
    entered = ~np.isnan(tb.t_screen_end)
    queue_start = tb.t_screen_end[entered]
    queue_end = np.where(np.isnan(tb.t_mr_start[entered]), b["end"], tb.t_mr_start[entered])
    overlap = np.clip(np.minimum(queue_end, b["end"]) - np.maximum(queue_start, b["start"]), 0, None)
    mean_in_queue = overlap.sum() / (b["end"] - b["start"])
    expected = b["lam"] * b["waits"].mean()
    assert abs(mean_in_queue - expected) <= LITTLE_TOL * expected, (mean_in_queue, expected)


def check_instant_waits_less(b):
    group = b["tb"].group[b["measured"]]
    instant = b["waits"][group == Group.INSTANT].mean()
    standard = b["waits"][group == Group.STANDARD].mean()
    assert instant < standard, (instant, standard)


CHECKS = {name[len("check_"):]: fn for name, fn in globals().items() if name.startswith("check_")}


@pytest.mark.parametrize("check", list(CHECKS))
def test_review_benchmark(benchmark, check):
    CHECKS[check](benchmark)
