"""The diagram's routers R1-R5 and group_of (code_architecture.md Section 6).

Pure functions on one transfer's values: they read inputs, return decisions and
never modify the table, so each can be tested with hand-picked values.
"""

from venmo_sim.config import WINDOW
from venmo_sim.table import Class, Group, Outcome

# manual_review priorities; SimPy serves the lower value first (A16).
INSTANT_PRIORITY = 0
STANDARD_PRIORITY = 1


def r1_enters_window(original_class, design_regime):
    """R1: True only for a standard_arrival in the window design_regime (A06, A11)."""
    return design_regime == WINDOW and original_class == Class.STANDARD


def r2_window_outcome(E, U, h, derived, window_length):
    """R2: (delay, window_outcome) from the birth draws E, U and request hour_of_week h (A06-A09, A34).

    T = E / (cancel + upgrade rate). If T < window_length: cancel when U < cancel
    share of the rate, else upgrade, after T. Otherwise continue after window_length.
    """
    cancel = derived.cancel_rate[h]
    total = cancel + derived.upgrade_rate[h]
    if total > 0:
        decision_time = E / total
        if decision_time < window_length:
            outcome = Outcome.CANCEL if U < cancel / total else Outcome.UPGRADE
            return float(decision_time), outcome
    return float(window_length), Outcome.CONTINUE


def r3_flagged(flagged):
    """R3: the birth draw, sent on to manual_review if True; same q for both classes (A14)."""
    return bool(flagged)


def r4_priority(current_class):
    """R4: manual_review priority, instant (including upgrades) before standard (A10, A16)."""
    return INSTANT_PRIORITY if current_class == Class.INSTANT else STANDARD_PRIORITY


def r5_is_instant(current_class):
    """R5: True sends the transfer to instant_push, False to the ach_gate (A10, A12)."""
    return current_class == Class.INSTANT


def group_of(original_class, window_outcome):
    """Group: cancelled if cancelled; instant if native_instant or upgraded; else standard."""
    if window_outcome == Outcome.CANCEL:
        return Group.CANCELLED
    if original_class == Class.INSTANT or window_outcome == Outcome.UPGRADE:
        return Group.INSTANT
    return Group.STANDARD
