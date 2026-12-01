"""The TransferTable: one row per transfer, in t0 order (code_architecture.md Section 5).

Each column has exactly one writer (Section 4.3). This module imports nothing
from the project.
"""

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

# --- Codes (Section 5.2), grouped by code set -------------------------------


class Class:
    """original_class and current_class codes."""
    STANDARD = 0
    INSTANT = 1


class Outcome:
    """window_outcome codes."""
    NONE = -1
    CONTINUE = 0
    CANCEL = 1
    UPGRADE = 2


class Group:
    """group codes."""
    UNDETERMINED = -1
    STANDARD = 0
    INSTANT = 1
    CANCELLED = 2


class Status:
    """status codes at t_end (A32)."""
    IN_SYSTEM = 0
    COMPLETED = 1
    CANCELLED = 2


UNSET_CODE = -1

# Timestamps in the order a transfer reaches them; never decreasing along a row.
TIME_CHAIN = ("t0", "t_window_end", "t_screen_end", "t_mr_start",
              "t_approved", "t_release", "t_settlement", "t_final")


@dataclass
class TransferTable:
    """Named NumPy arrays, all of length n; row index = transfer id."""
    # Written by arrivals.generate (birth columns)
    t0: np.ndarray
    original_class: np.ndarray
    E_window: np.ndarray
    U_window: np.ndarray
    screen_time: np.ndarray
    flagged: np.ndarray
    review_time: np.ndarray
    push_time: np.ndarray
    posting_delay: np.ndarray
    # Written by model.transfer
    window_outcome: np.ndarray
    t_window_end: np.ndarray
    current_class: np.ndarray
    group: np.ndarray
    t_screen_end: np.ndarray
    t_mr_start: np.ndarray
    t_approved: np.ndarray
    t_release: np.ndarray
    t_settlement: np.ndarray
    t_final: np.ndarray
    # Written by week.status_at
    status: np.ndarray

    def __len__(self):
        return len(self.t0)


_DTYPES = {
    "t0": "f8", "original_class": "i1", "E_window": "f8", "U_window": "f8",
    "screen_time": "f8", "flagged": "bool", "review_time": "f8",
    "push_time": "f8", "posting_delay": "f8", "window_outcome": "i1",
    "t_window_end": "f8", "current_class": "i1", "group": "i1",
    "t_screen_end": "f8", "t_mr_start": "f8", "t_approved": "f8",
    "t_release": "f8", "t_settlement": "f8", "t_final": "f8", "status": "i1",
}


def allocate(n):
    """Create a table of n rows: float columns NaN, code columns -1, flagged False."""
    cols = {}
    for name, dtype in _DTYPES.items():
        if dtype == "f8":
            cols[name] = np.full(n, np.nan)
        elif dtype == "i1":
            cols[name] = np.full(n, UNSET_CODE, dtype=np.int8)
        else:
            cols[name] = np.zeros(n, dtype=bool)
    return TransferTable(**cols)


def check_invariants(table, cfg):
    """Raise AssertionError listing every invariant the table breaks (Section 5.3; A32).

    Checks time order, reached stages, group/status consistency, the no_window
    rule and conservation per original_class.
    """
    tb = table
    t_end = cfg.horizon_hours
    is_set = {name: ~np.isnan(getattr(tb, name)) for name in TIME_CHAIN}
    problems = {}

    def need(name, ok):
        bad = int(np.count_nonzero(~ok))
        if bad:
            problems[name] = bad

    # Time order, ignoring stages not reached.
    need("t0 set", is_set["t0"])
    running = tb.t0.copy()
    for name in TIME_CHAIN[1:]:
        col = getattr(tb, name)
        need(f"{name} >= earlier stages", ~is_set[name] | (col >= running))
        running = np.fmax(running, col)

    # Codes in range.
    need("original_class valid", np.isin(tb.original_class, (Class.STANDARD, Class.INSTANT)))
    need("status valid", np.isin(tb.status, (Status.IN_SYSTEM, Status.COMPLETED, Status.CANCELLED)))

    # Window and group.
    windowed = tb.window_outcome != Outcome.NONE
    need("window only for standard_arrivals", ~windowed | (tb.original_class == Class.STANDARD))
    need("t_window_end set iff window_outcome set", windowed == is_set["t_window_end"])
    cancelled = tb.group == Group.CANCELLED
    need("cancelled iff window_outcome cancel", cancelled == (tb.window_outcome == Outcome.CANCEL))
    need("instant group has current_class instant",
         (tb.group != Group.INSTANT) | (tb.current_class == Class.INSTANT))
    need("standard group has current_class standard",
         (tb.group != Group.STANDARD) | (tb.current_class == Class.STANDARD))
    need("native_instant never standard or cancelled",
         (tb.original_class == Class.STANDARD) | (tb.group == Group.INSTANT) | (tb.group == Group.UNDETERMINED))

    # Every reached stage has its predecessors.
    active = (tb.group == Group.STANDARD) | (tb.group == Group.INSTANT)
    need("t_screen_end only for instant or standard group", ~is_set["t_screen_end"] | active)
    need("t_mr_start needs flagged and t_screen_end",
         ~is_set["t_mr_start"] | (tb.flagged & is_set["t_screen_end"]))
    need("t_approved needs t_screen_end, and t_mr_start if flagged",
         ~is_set["t_approved"] | (is_set["t_screen_end"] & (~tb.flagged | is_set["t_mr_start"])))
    need("t_release needs standard group and t_approved",
         ~is_set["t_release"] | ((tb.group == Group.STANDARD) & is_set["t_approved"]))
    need("t_settlement set iff t_release set", is_set["t_settlement"] == is_set["t_release"])
    need("t_final needs push (instant) or settlement (standard)",
         ~is_set["t_final"]
         | ((tb.group == Group.INSTANT) & is_set["t_approved"])
         | ((tb.group == Group.STANDARD) & is_set["t_settlement"]))

    # no_window design_regime.
    if cfg.design_regime == "no_window":
        need("no_window has no window_outcome", ~windowed)

    # Status.
    completed = is_set["t_final"] & (tb.t_final <= t_end)
    need("cancelled status iff cancelled group", (tb.status == Status.CANCELLED) == cancelled)
    need("completed status iff t_final <= t_end", (tb.status == Status.COMPLETED) == completed)

    # Conservation per original_class.
    for cls in (Class.STANDARD, Class.INSTANT):
        rows = tb.original_class == cls
        counted = sum(int(np.count_nonzero(rows & (tb.status == s)))
                      for s in (Status.IN_SYSTEM, Status.COMPLETED, Status.CANCELLED))
        if counted != int(np.count_nonzero(rows)):
            problems[f"conservation, original_class {cls}"] = int(np.count_nonzero(rows)) - counted

    if problems:
        detail = "; ".join(f"{k}: {v} rows" for k, v in problems.items())
        raise AssertionError(f"TransferTable invariants broken: {detail}")


def to_frame(table):
    """Return the table as a pandas DataFrame, for output and inspection only."""
    return pd.DataFrame({f.name: getattr(table, f.name) for f in fields(table)})
