"""Optional event log for verification runs (code_architecture.md Section 6).

One row per event, appended to plain lists as the simulation runs. Production
studies leave it off. Imports nothing from the project.
"""

import pandas as pd

# Event names. Each matches one TransferTable timestamp column.
ARRIVE = "arrive"            # t0: the transfer is created
WINDOW_END = "window_end"    # t_window_end: window closed by continue or upgrade
CANCEL = "cancel"            # t_window_end: window closed by cancel; the transfer exits
SCREEN_END = "screen_end"    # t_screen_end: automated_screen done; flagged ones join a queue
MR_START = "mr_start"        # t_mr_start: a reviewer starts; manual_review_wait ends
APPROVED = "approved"        # t_approved: review complete
RELEASE = "release"          # t_release (and t_settlement): left the ach_gate
FINAL = "final"              # t_final: funds_available; the transfer exits

# Station names (jargon.txt).
ARRIVAL = "arrival"
WINDOW = "window"
AUTOMATED_SCREEN = "automated_screen"
MANUAL_REVIEW = "manual_review"
INSTANT_PUSH = "instant_push"
ACH_GATE = "ach_gate"
POSTING = "posting"

COLUMNS = ("t", "transfer_id", "event", "station", "current_class",
           "n_instant_queue", "n_standard_queue", "n_busy")


class EventLog:
    """Rows of (t, transfer_id, event, station, current_class, queue lengths, busy reviewers)."""

    def __init__(self):
        self._rows = {name: [] for name in COLUMNS}

    def record(self, t, transfer_id, event, station, current_class,
               n_instant_queue, n_standard_queue, n_busy):
        """Append one event. Queue lengths and n_busy are taken just after the event."""
        values = (t, transfer_id, event, station, current_class,
                  n_instant_queue, n_standard_queue, n_busy)
        for name, value in zip(COLUMNS, values):
            self._rows[name].append(value)

    def __len__(self):
        return len(self._rows["t"])

    def to_frame(self):
        """Return the log as a DataFrame in recording order (not always time order; see model.ACHGate)."""
        return pd.DataFrame(self._rows, columns=list(COLUMNS))
