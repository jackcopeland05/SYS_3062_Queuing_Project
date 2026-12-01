"""Tests 1 (test_calendar_and_parameters) and 2 (test_routers) of documentation/test_conditions.md.

Every case here is exact.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from venmo_sim import calendar, derived, routing
from venmo_sim.config import (DAY_NAMES, HOLIDAY, NO_WINDOW, REGULAR, WINDOW,
                              Config, build_combination)
from venmo_sim.table import Class, Group, Outcome

STANDIN = Path(__file__).resolve().parents[1] / "documentation" / "standin_inputs.json"
EXACT = 1e-12


def regular(**overrides):
    return build_combination(WINDOW, REGULAR, overrides)


def holiday(**overrides):
    return build_combination(WINDOW, HOLIDAY, overrides)


def settles(t_approved, cfg):
    """Settlement of a transfer approved at t: the first release at or after t (tie rule)."""
    releases, settlements = calendar.release_calendar(cfg)
    k = np.searchsorted(releases, t_approved, side="left")
    return releases[k], settlements[k]


# --- Settlement and the_holiday (A20-A22) -----------------------------------

def case_daily_release_calendar():
    releases, settlements = calendar.release_calendar(holiday(release_clock_times=[20.0]))
    np.testing.assert_array_equal(releases, [3, 27, 51, 99, 123, 147])
    np.testing.assert_array_equal(settlements, [87.5, 87.5, 87.5, 111.5, 135.5, 159.5])
    releases, settlements = calendar.release_calendar(regular(release_clock_times=[20.0]))
    np.testing.assert_array_equal(releases, [3, 27, 51, 75, 99, 123, 147])
    np.testing.assert_array_equal(settlements, [63.5, 63.5, 63.5, 87.5, 111.5, 135.5, 159.5])


def case_friday_evening_settles_tuesday():
    assert settles(2.0, holiday(release_clock_times=[20.0])) == (3.0, 87.5)
    assert settles(2.0, regular(release_clock_times=[20.0])) == (3.0, 63.5)


def case_after_sunday_release_settles_wednesday():
    assert settles(52.0, holiday(release_clock_times=[20.0])) == (99.0, 111.5)


def case_sunday_release_settles_tuesday():
    assert calendar.settlement_time(51.0, holiday(release_clock_times=[20.0])) == 87.5


def case_no_release_in_holiday_receipt_day():
    for times in ([20.0], [2.5, 20.0]):
        releases, _ = calendar.release_calendar(holiday(release_clock_times=times))
        assert not np.any((releases >= 58) & (releases < 82))
    releases, _ = calendar.release_calendar(holiday(release_clock_times=[2.5, 20.0]))
    assert 81.5 not in releases and 75.0 not in releases


def case_scalar_settlement_matches_calendar():
    for cfg in (regular(), holiday(), regular(release_clock_times=[2.5, 20.0]),
                holiday(release_clock_times=[2.5, 20.0])):
        releases, settlements = calendar.release_calendar(cfg)
        assert len(releases) > 0
        for t, s in zip(releases, settlements):
            assert calendar.settlement_time(t, cfg) == s


# --- receipt_day boundary (A21) ---------------------------------------------

def case_receipt_day_boundary():
    cfg = regular()
    assert calendar.receipt_day(9 + 59 / 60, cfg) == 0
    assert calendar.receipt_day(10.0, cfg) == 1


# --- rate_table (A02, A35) --------------------------------------------------

def case_rate_table_holiday():
    reg_s, reg_i = calendar.rate_table(regular())
    cfg = holiday()
    hol_s, hol_i = calendar.rate_table(cfg)
    hours = np.arange(168)
    surge, the_holiday, after = hours < 55, (hours >= 55) & (hours < 79), hours >= 79
    np.testing.assert_allclose(hol_s[surge], reg_s[surge] * cfg.m_H, rtol=EXACT, atol=0)
    np.testing.assert_allclose(hol_i[surge], reg_i[surge] * cfg.m_H, rtol=EXACT, atol=0)
    sunday = cfg.day_of_week_factor[DAY_NAMES.index("Sun")]
    hod = (hours[the_holiday] + 17) % 24
    expected = np.array(cfg.hour_of_day_factor)[hod] * sunday
    np.testing.assert_allclose(hol_s[the_holiday], cfg.lam_standard * expected, rtol=EXACT, atol=0)
    np.testing.assert_allclose(hol_i[the_holiday], cfg.lam_instant * expected, rtol=EXACT, atol=0)
    np.testing.assert_array_equal(hol_s[after], reg_s[after])
    np.testing.assert_array_equal(hol_i[after], reg_i[after])


# --- upgrade_multiplier (A34, A35) ------------------------------------------

def case_upgrade_multiplier():
    cfg_r, cfg_h = regular(), holiday()
    u_r, u_h = derived.upgrade_multiplier(cfg_r), derived.upgrade_multiplier(cfg_h)
    hours = np.arange(168)
    s = u_r[-1]
    np.testing.assert_allclose(u_r, np.where(hours < 55, cfg_r.k_U * s, s), rtol=EXACT, atol=0)
    np.testing.assert_allclose(u_h, np.where(hours < 79, cfg_h.k_U * s, s), rtol=EXACT, atol=0)
    lam_s, _ = calendar.rate_table(cfg_r)
    assert abs(np.average(u_r, weights=lam_s) - 1) < EXACT


# --- decision_rates (A07, A09) ----------------------------------------------

def _shares(cfg):
    alpha, upsilon = derived.decision_rates(cfg)
    total = alpha + upsilon
    reached = -np.expm1(-total)
    return alpha / total * reached, upsilon / total * reached


def case_decision_rates_shares():
    for cfg in (regular(), holiday()):
        cancel, upgrade = _shares(cfg)
        np.testing.assert_allclose(cancel, 0.02, rtol=0, atol=EXACT)
        np.testing.assert_allclose(upgrade, 0.03 * derived.upgrade_multiplier(cfg), rtol=0, atol=EXACT)


def case_decision_rates_weekly_upgrade_share():
    cfg_r, cfg_h = regular(), holiday()
    _, up_r = _shares(cfg_r)
    _, up_h = _shares(cfg_h)
    assert abs(np.average(up_r, weights=calendar.rate_table(cfg_r)[0]) - 0.03) < EXACT
    assert np.average(up_h, weights=calendar.rate_table(cfg_h)[0]) > 0.03


def case_decision_rates_zero_shares():
    alpha, upsilon = derived.decision_rates(regular(base_cancel_share=0.0, base_upgrade_share=0.0))
    assert np.all(alpha == 0) and np.all(upsilon == 0)


def case_decision_rates_shares_too_large():
    cfg = regular(base_cancel_share=0.5, base_upgrade_share=0.45)
    with pytest.raises(ValueError):
        derived.decision_rates(cfg)


# --- lognormal_params (A24) -------------------------------------------------

def case_lognormal_params():
    for mean, cv in ((1.0, 0.5), (0.25, 2.0), (3.7, 0.1)):
        mu, sigma = derived.lognormal_params(mean, cv)
        assert abs(math.exp(mu + sigma ** 2 / 2) - mean) < EXACT * mean
        assert abs(math.sqrt(math.expm1(sigma ** 2)) - cv) < EXACT * cv


# --- staffing (A17) ---------------------------------------------------------

def case_staffing():
    cfg_r, cfg_h = regular(), holiday()
    lam_s, lam_i = calendar.rate_table(cfg_r)
    a = (lam_s + lam_i) * cfg_r.q * cfg_r.review_mean
    expected = max(1, math.ceil(a.max() / 1.0))
    c_m = derived.staffing(cfg_r)
    assert c_m == expected
    assert derived.staffing(cfg_h) == expected
    assert 1 - 1 / c_m < derived.peak_offered_load_ratio(cfg_r, c_m) <= 1.0
    hol_s, hol_i = calendar.rate_table(cfg_h)
    a_h = (hol_s + hol_i) * cfg_h.q * cfg_h.review_mean
    assert derived.peak_offered_load_ratio(cfg_h, c_m) == a_h.max() / c_m


def case_staffing_q_zero():
    assert derived.staffing(regular(q=0.0)) == 1


def case_staffing_invalid_load():
    cfg = regular(hour_of_day_factor=[1.0] * 24, day_of_week_factor=[1.0] * 7, offered_load_ratio=1.5)
    with pytest.raises(ValueError):
        derived.staffing(cfg)


# --- config defaults match the stand-ins ------------------------------------

def case_config_matches_standin_inputs():
    standin = json.loads(STANDIN.read_text())
    cfg = Config()
    for key, value in standin.items():
        if isinstance(value, dict):
            value = [value[d] for d in DAY_NAMES]
        if isinstance(value, list):
            value = tuple(value)
        assert getattr(cfg, key) == value, key


CASES = {name[len("case_"):]: fn for name, fn in globals().items() if name.startswith("case_")}


@pytest.mark.parametrize("case", list(CASES))
def test_calendar_and_parameters(case):
    CASES[case]()


# --- Test 2: routers (A06-A12, A14, A16) ------------------------------------

def rates(alpha, upsilon):
    """A hand-built Derived with constant decision_rates; only R2 reads it."""
    empty = np.array([])
    return derived.Derived(
        cancel_rate=np.full(168, float(alpha)), upgrade_rate=np.full(168, float(upsilon)),
        c_m=1, peak_offered_load_ratio=0.0, posting_mu=0.0, posting_sigma=0.0,
        release_times=empty, settlement_times=empty)


def router_r1():
    assert not routing.r1_enters_window(Class.STANDARD, NO_WINDOW)
    assert not routing.r1_enters_window(Class.INSTANT, NO_WINDOW)
    assert routing.r1_enters_window(Class.STANDARD, WINDOW)
    assert not routing.r1_enters_window(Class.INSTANT, WINDOW)


def router_r2_cancel():
    assert routing.r2_window_outcome(0.5, 0.25, 0, rates(0.5, 0.5), 1.0) == (0.5, Outcome.CANCEL)


def router_r2_upgrade():
    assert routing.r2_window_outcome(0.5, 0.75, 0, rates(0.5, 0.5), 1.0) == (0.5, Outcome.UPGRADE)


def router_r2_decision_at_window_length_continues():
    assert routing.r2_window_outcome(1.0, 0.25, 0, rates(0.5, 0.5), 1.0) == (1.0, Outcome.CONTINUE)


def router_r2_late_decision_continues():
    assert routing.r2_window_outcome(3.0, 0.25, 0, rates(0.5, 0.5), 1.0) == (1.0, Outcome.CONTINUE)


def router_r2_zero_rates_continue():
    for E in (0.0, 0.5, 3.0):
        assert routing.r2_window_outcome(E, 0.25, 0, rates(0, 0), 1.0) == (1.0, Outcome.CONTINUE)
        assert routing.r2_window_outcome(E, 0.25, 0, rates(0, 0), 0.0) == (0.0, Outcome.CONTINUE)


def router_r3():
    assert routing.r3_flagged(True) is True
    assert routing.r3_flagged(False) is False
    assert routing.r3_flagged(np.bool_(True)) is True


def router_r4_r5():
    # An upgrade joins the instant group with current_class instant (A10),
    # so it gets priority 0 and goes to instant_push like a native_instant.
    assert routing.group_of(Class.STANDARD, Outcome.UPGRADE) == Group.INSTANT
    assert routing.r4_priority(Class.INSTANT) == 0
    assert routing.r5_is_instant(Class.INSTANT)
    assert routing.r4_priority(Class.STANDARD) == 1
    assert not routing.r5_is_instant(Class.STANDARD)


def router_group_of():
    assert routing.group_of(Class.INSTANT, Outcome.NONE) == Group.INSTANT
    assert routing.group_of(Class.STANDARD, Outcome.UPGRADE) == Group.INSTANT
    assert routing.group_of(Class.STANDARD, Outcome.CONTINUE) == Group.STANDARD
    assert routing.group_of(Class.STANDARD, Outcome.NONE) == Group.STANDARD
    assert routing.group_of(Class.STANDARD, Outcome.CANCEL) == Group.CANCELLED


ROUTER_CASES = {name[len("router_"):]: fn for name, fn in globals().items() if name.startswith("router_")}


@pytest.mark.parametrize("case", list(ROUTER_CASES))
def test_routers(case):
    ROUTER_CASES[case]()
