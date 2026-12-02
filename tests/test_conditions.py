"""Tests 5 (test_extreme_and_trace) and 6 (test_reproducibility) of documentation/test_conditions.md."""

import dataclasses
import math

import numpy as np
import pytest
from tqdm import tqdm

from venmo_sim import arrivals, calendar, derived, metrics, rng, week
from inputs.config import (DESIGN_REGIMES, FIELD_NAMES, NO_WINDOW, REGULAR, TRANSFER_REGIMES,
                           WINDOW, Config, build_combination, config_hash)
from venmo_sim.eventlog import EventLog
from venmo_sim.table import Class, Group, Outcome, Status, TransferTable, allocate

HORIZON = 6.0      # Friday 17:00 to 23:00 (runtime budget)
REP = 0
TRACE_TOL = 1e-9


def run(design_regime, **overrides):
    cfg = build_combination(design_regime, REGULAR, {"horizon_hours": HORIZON, **overrides})
    table, info, _ = week.simulate(cfg, REP, check=True, progress=tqdm)
    return table, info


# --- Case 5a: q = 0 ---------------------------------------------------------

def case_5a_q_zero():
    table, info = run(WINDOW, q=0.0)
    assert info.c_m == 1
    assert not table.flagged.any()
    assert np.isnan(table.t_mr_start).all()
    for group in (Group.INSTANT, Group.STANDARD):      # Q1(iii) undefined, count 0
        mean, n = metrics.mean_manual_review_wait(table, group, HORIZON)
        assert math.isnan(mean) and n == 0


# --- Case 5b: very large c_m ------------------------------------------------

def case_5b_large_c_m():
    for design_regime in (WINDOW, NO_WINDOW):
        table, _ = run(design_regime, offered_load_ratio=0.01)
        started = ~np.isnan(table.t_mr_start)
        assert started.any()
        waits = table.t_mr_start[started] - table.t_screen_end[started]
        assert (waits == 0).all(), f"{design_regime}: {np.count_nonzero(waits)} positive waits"


# --- Case 5c: a zero-length window equals no window (A11, A33) ---------------

def case_5c_zero_window_equals_no_window():
    overrides = {"base_cancel_share": 0.0, "base_upgrade_share": 0.0, "window_length": 0.0}
    with_window, _ = run(WINDOW, **overrides)
    without, _ = run(NO_WINDOW, **overrides)
    for name in ("t_screen_end", "t_mr_start", "t_approved", "t_release", "t_settlement",
                 "t_final", "group", "status"):
        assert np.array_equal(getattr(with_window, name), getattr(without, name),
                              equal_nan=getattr(without, name).dtype.kind == "f"), name
    std = with_window.original_class == Class.STANDARD
    assert (with_window.window_outcome[std] == Outcome.CONTINUE).all()
    np.testing.assert_allclose(with_window.t_window_end[std], with_window.t0[std],
                               rtol=0, atol=TRACE_TOL)


# --- Case 5d: deterministic trace -------------------------------------------

S, I = Class.STANDARD, Class.INSTANT
NAN = math.nan

# (original_class, t0, E_window, U_window, flagged), one per row, in t0 order.
TRACE_INPUTS = [
    (S, 0.0, 2.0, 0.5, True),        # 0 flagged continue, waits behind an instant transfer
    (S, 0.5, 0.75, 0.75, True),      # 1 upgrade, flagged, jumps the standard_queue
    (I, 0.875, 0.25, 0.25, True),    # 2 native_instant, flagged, occupies the only reviewer
    (S, 5.0, 0.5, 0.25, True),       # 3 cancel
    (I, 10.0, 0.25, 0.25, False),    # 4 native_instant, not flagged
    (S, 30.0, 1.0, 0.25, False),     # 5 weekend approval settles Monday; T = window_length
    (S, 73.875, 3.0, 0.5, False),    # 6 tie: approved exactly at the Monday 20:00 release
    (S, 150.0, 4.0, 0.5, False),     # 7 left at the ach_gate at t_end
    (S, 167.5, 2.0, 0.5, False),     # 8 still in its window at t_end
]

TRACE_COLUMNS = ("window_outcome", "group", "t_window_end", "t_screen_end", "t_mr_start",
                 "t_approved", "t_release", "t_settlement", "t_final", "status")
C, U, X, N = Outcome.CONTINUE, Outcome.UPGRADE, Outcome.CANCEL, Outcome.NONE
TRACE_EXPECTED = [
    (C, Group.STANDARD, 1.0, 1.125, 2.0, 2.5, 3.0, 63.5, 63.75, Status.COMPLETED),
    (U, Group.INSTANT, 1.25, 1.375, 1.5, 2.0, NAN, NAN, 2.0625, Status.COMPLETED),
    (N, Group.INSTANT, NAN, 1.0, 1.0, 1.5, NAN, NAN, 1.5625, Status.COMPLETED),
    (X, Group.CANCELLED, 5.5, NAN, NAN, NAN, NAN, NAN, NAN, Status.CANCELLED),
    (N, Group.INSTANT, NAN, 10.125, NAN, 10.125, NAN, NAN, 10.1875, Status.COMPLETED),
    (C, Group.STANDARD, 31.0, 31.125, NAN, 31.125, 51.0, 63.5, 63.75, Status.COMPLETED),
    (C, Group.STANDARD, 74.875, 75.0, NAN, 75.0, 75.0, 87.5, 87.75, Status.COMPLETED),
    (C, Group.STANDARD, 151.0, 151.125, NAN, 151.125, NAN, NAN, NAN, Status.IN_SYSTEM),
    (N, Group.UNDETERMINED, NAN, NAN, NAN, NAN, NAN, NAN, NAN, Status.IN_SYSTEM),
]
TRACE_RELEASES = [3.0, 27.0, 51.0, 75.0, 99.0, 123.0, 147.0]
TRACE_SETTLEMENTS = [63.5, 63.5, 63.5, 87.5, 111.5, 135.5, 159.5]


def trace_table():
    table = allocate(len(TRACE_INPUTS))
    for i, (cls, t0, e, u, flagged) in enumerate(TRACE_INPUTS):
        table.original_class[i] = cls
        table.t0[i] = t0
        table.E_window[i] = e
        table.U_window[i] = u
        table.flagged[i] = flagged
    table.screen_time[:] = 0.125
    table.review_time[:] = 0.5
    table.push_time[:] = 0.0625
    table.posting_delay[:] = 0.25
    return table


def trace_derived():
    """c_m = 1; alpha = upsilon = 0.5 per hour in every hour; one release a day at 20:00."""
    return derived.Derived(
        cancel_rate=np.full(168, 0.5), upgrade_rate=np.full(168, 0.5), c_m=1,
        peak_offered_load_ratio=0.0, posting_mu=0.0, posting_sigma=0.0,
        release_times=np.array(TRACE_RELEASES), settlement_times=np.array(TRACE_SETTLEMENTS))


def case_5d_deterministic_trace():
    # Economics pinned to the hand-computed values in test_conditions.md, not the defaults.
    cfg = build_combination(WINDOW, REGULAR, {"release_clock_times": [20.0],
                                              "instant_cost": 0.20, "instant_revenue": 5.00})
    releases, settlements = calendar.release_calendar(cfg)
    np.testing.assert_array_equal(releases, TRACE_RELEASES)
    np.testing.assert_array_equal(settlements, TRACE_SETTLEMENTS)

    table = trace_table()
    log = EventLog()
    week.run_model(cfg, trace_derived(), table, log=log, check=True, progress=tqdm)

    # On a mismatch, the sorted event log shows where the model left the diagram.
    events = log.to_frame().sort_values(["t", "transfer_id"], kind="stable").to_string()
    for i, expected in enumerate(TRACE_EXPECTED):
        for name, want in zip(TRACE_COLUMNS, expected):
            got = getattr(table, name)[i]
            if isinstance(want, float) and math.isnan(want):
                ok = math.isnan(got)
            else:
                ok = abs(float(got) - float(want)) <= TRACE_TOL
            assert ok, f"row {i} {name}: got {got}, expected {want}\n{events}"
    # Upgrade switches current_class; row 8's window never ends, so it stays -1 (A10, A32).
    assert table.current_class[1] == Class.INSTANT
    assert table.current_class[8] == -1

    # Expected metrics from the trace (test_conditions.md, Case 5d), computed by hand.
    row = metrics.compute(table, cfg, trace_derived())
    expected = {
        "n_completed_standard": 3, "n_completed_instant": 3,
        "mean_ttf_standard": 37.125, "mean_ttf_instant": 0.8125,
        "mean_manual_review_wait_instant": 0.0625, "n_manual_review_wait_instant": 2,
        "mean_manual_review_wait_standard": 0.875, "n_manual_review_wait_standard": 1,
        "in_system_instant": 0, "in_system_standard": 1, "in_window_at_t_end": 1,
        "n_cancels": 1, "n_upgrades": 1,
        "standard_cost": 3 * 0.0035, "instant_cost": 3 * 0.20,
        "instant_revenue": 3 * 5.00, "instant_profit": 3 * 5.00 - 3 * 0.20,
        "n_standard_arrivals": 7, "n_native_instant": 2,
        "utilization": 1.5 / 168,
        "mean_instant_queue": 0.125 / 168, "mean_standard_queue": 0.875 / 168,
        "max_instant_queue": 1, "max_standard_queue": 1,
    }
    for name, want in expected.items():
        assert abs(row[name] - want) <= TRACE_TOL, f"{name}: got {row[name]}, expected {want}"
    counts = np.bincount(table.status, minlength=3)
    assert (counts[Status.COMPLETED], counts[Status.CANCELLED], counts[Status.IN_SYSTEM]) == (6, 1, 2)


CASES = {name[len("case_"):]: fn for name, fn in globals().items() if name.startswith("case_")}


@pytest.mark.parametrize("case", list(CASES))
def test_extreme_and_trace(case):
    CASES[case]()


# --- Test 6: reproducibility (A33) ------------------------------------------

BIRTH_COLUMNS = ("t0", "original_class", "E_window", "U_window", "screen_time", "flagged",
                 "review_time", "push_time", "posting_delay")


def birth_table(design_regime, transfer_regime, rep):
    """Birth columns only: arrivals.generate, without running the model."""
    cfg = build_combination(design_regime, transfer_regime, {"horizon_hours": HORIZON})
    return arrivals.generate(cfg, derived.compute(cfg), rng.make_streams(cfg.base_seed, rep))


def changed(cfg, name):
    """cfg with one field changed: the other regime, first tuple element + 1, or number + 1."""
    value = getattr(cfg, name)
    if name == "design_regime":
        value = NO_WINDOW if value == WINDOW else WINDOW
    elif name == "transfer_regime":
        value = TRANSFER_REGIMES[1 - TRANSFER_REGIMES.index(value)]
    elif isinstance(value, tuple):
        value = (value[0] + 1,) + value[1:]
    else:
        value = value + 1
    return dataclasses.replace(cfg, **{name: value})


def repro_same_inputs_same_output(_):
    first, _ = run(WINDOW)
    second, _ = run(WINDOW)
    for f in dataclasses.fields(TransferTable):
        a, b = getattr(first, f.name), getattr(second, f.name)
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), f.name


def repro_replications_differ(_):
    t0_rep0 = birth_table(WINDOW, REGULAR, 0).t0
    t0_rep1 = birth_table(WINDOW, REGULAR, 1).t0
    assert t0_rep0.shape != t0_rep1.shape or not np.array_equal(t0_rep0, t0_rep1)


def repro_config_hash_unchanged(_):
    assert config_hash(Config()) == config_hash(Config())
    assert config_hash(Config(horizon_hours=168)) == config_hash(Config(horizon_hours=168.0))


def repro_config_hash_changes(name):
    cfg = Config()
    assert config_hash(changed(cfg, name)) != config_hash(cfg), name


def repro_crn(transfer_regime):
    tables = [birth_table(d, transfer_regime, REP) for d in DESIGN_REGIMES]
    for name in BIRTH_COLUMNS:
        assert np.array_equal(getattr(tables[0], name), getattr(tables[1], name)), name


REPRO_CASES = (
    [("same_inputs_same_output", None), ("replications_differ", None),
     ("config_hash_unchanged", None)]
    + [("config_hash_changes", name) for name in FIELD_NAMES]
    + [("crn", regime) for regime in TRANSFER_REGIMES]
)


@pytest.mark.parametrize("case, arg", REPRO_CASES,
                         ids=[c if a is None else f"{c}-{a}" for c, a in REPRO_CASES])
def test_reproducibility(case, arg):
    globals()["repro_" + case](arg)
