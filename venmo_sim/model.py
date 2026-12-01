"""The discrete-event model: SimPy processes that move each transfer through the diagram.

Each transfer process reads its birth columns from its row of the TransferTable
and writes each timestamp as it is reached (code_architecture.md Section 6).
The ACHGate writes t_release, t_settlement and t_final for standard-group
transfers in one vectorized step per release (see ACHGate).

No code exists for what the assumptions rule out: dollar amounts (A04),
abandonment outside the window (A05), review rejections (A18), queue caps (A19),
release caps (A23), ACH returns (A25) and push failures (A28).
"""

import numpy as np
import simpy

from venmo_sim import calendar, eventlog, routing
from venmo_sim.table import Class, Group, Outcome


class ReviewPool(simpy.PriorityResource):
    """manual_review: c_m reviewers, instant first, non-preemptive, FIFO within class (A16, A17, A19).

    The instant_queue and standard_queue are the two priority levels of this one
    resource. The queue is unbounded and nobody leaves it early (A05, A19).
    """

    def __init__(self, env, c_m):
        super().__init__(env, capacity=c_m)

    def queue_lengths(self):
        """(n_instant_queue, n_standard_queue, n_busy). Scans the queue; used only for the event log."""
        n_instant = sum(1 for req in self.queue if req.priority == routing.INSTANT_PRIORITY)
        return n_instant, len(self.queue) - n_instant, self.count


class ACHGate:
    """The ach_gate: every waiting transfer leaves at each release, with no cap (A20-A24).

    Vectorized: a standard-group transfer that reaches the gate adds its row to a
    waiting list and its process ends. At each release the gate writes t_release,
    t_settlement and t_final = settlement + posting_delay for every waiting row at once.
    """

    def __init__(self, env, derived, table, t_end, pool, log=None):
        self.env = env
        self.table = table
        self.t_end = t_end
        self.pool = pool
        self.log = log
        self.waiting = []
        env.process(self._run(derived.release_times, derived.settlement_times))

    def join(self, i):
        """Row i, approved and in the standard group, waits for the next release."""
        self.waiting.append(i)

    def _run(self, release_times, settlement_times):
        for t_rel, t_set in zip(release_times, settlement_times):
            yield self.env.timeout(float(t_rel) - self.env.now)
            # Tie rule (code_architecture.md Section 11, decision 3): one zero-delay
            # step lets every transfer approved at exactly t_rel join first, so
            # approval at t <= t_rel catches this release.
            yield self.env.timeout(0)
            self._release(float(t_set))

    def _release(self, t_set):
        if not self.waiting:
            return
        tb = self.table
        rows = np.array(self.waiting, dtype=np.int64)
        self.waiting = []
        now = self.env.now
        tb.t_release[rows] = now
        # Settlement is fixed at the release (A21, A22), so it is recorded now,
        # even when it falls after t_end (e.g. a Friday 13:00 release settling Monday).
        tb.t_settlement[rows] = t_set
        # t_final is written only if it falls before t_end; otherwise it stays NaN
        # ("not reached"). Strict "<" matches env.run(until=t_end), which does not
        # process events at exactly t_end (Section 11, decision 4).
        t_final = t_set + tb.posting_delay[rows]
        reached = t_final < self.t_end
        tb.t_final[rows[reached]] = t_final[reached]
        if self.log is not None:
            self._log_release(rows, now, t_final, reached)

    def _log_release(self, rows, now, t_final, reached):
        # Event-log consequences of the vectorized gate:
        # - The "final" row of a standard-group transfer is recorded HERE, at the
        #   release, but carries its future time t_final. The log is therefore out
        #   of time order until it is sorted by t.
        # - Its queue lengths and n_busy are a snapshot taken at the release, not at
        #   funds_available. Do not read them as the state at t_final.
        # - No "final" row is recorded for a transfer whose t_final is after t_end.
        snapshot = self.pool.queue_lengths()
        for k, i in enumerate(rows.tolist()):
            self.log.record(now, i, eventlog.RELEASE, eventlog.ACH_GATE, Class.STANDARD, *snapshot)
            if reached[k]:
                self.log.record(float(t_final[k]), i, eventlog.FINAL, eventlog.POSTING,
                                Class.STANDARD, *snapshot)


def _record(log, pool, t, i, event, station, current_class):
    if log is not None:
        log.record(t, i, event, station, current_class, *pool.queue_lengths())


def transfer(env, i, cfg, derived, table, pool, gate, log=None):
    """The route of transfer i through the diagram, writing each timestamp to row i (A06-A28)."""
    tb = table
    t0 = float(tb.t0[i])
    original = int(tb.original_class[i])
    cls = original
    outcome = Outcome.NONE
    _record(log, pool, env.now, i, eventlog.ARRIVE, eventlog.ARRIVAL, cls)

    # R1 and the window (A06-A11, A34). A transfer still in its window at t_end
    # never reaches the lines after the timeout, so its outcome and group stay -1.
    if routing.r1_enters_window(original, cfg.design_regime):
        h = calendar.hour_of_week(t0, cfg)
        delay, outcome = routing.r2_window_outcome(
            float(tb.E_window[i]), float(tb.U_window[i]), h, derived, cfg.window_length)
        yield env.timeout(delay)
        tb.t_window_end[i] = env.now
        tb.window_outcome[i] = outcome
        if outcome == Outcome.CANCEL:
            tb.current_class[i] = cls
            tb.group[i] = Group.CANCELLED
            _record(log, pool, env.now, i, eventlog.CANCEL, eventlog.WINDOW, cls)
            return
        if outcome == Outcome.UPGRADE:
            cls = Class.INSTANT          # upgrade is immediate and keeps t0 (A10)
        _record(log, pool, env.now, i, eventlog.WINDOW_END, eventlog.WINDOW, cls)

    # Group, fixed once the window ends (or at t0 without a window).
    tb.current_class[i] = cls
    tb.group[i] = routing.group_of(original, outcome)

    # automated_screen: a pure_delay (A12, A13).
    yield env.timeout(float(tb.screen_time[i]))
    tb.t_screen_end[i] = env.now
    _record(log, pool, env.now, i, eventlog.SCREEN_END, eventlog.AUTOMATED_SCREEN, cls)

    # R3, R4 and manual_review (A14-A18). Every review approves (A18).
    if routing.r3_flagged(tb.flagged[i]):
        with pool.request(priority=routing.r4_priority(cls)) as request:
            yield request
            tb.t_mr_start[i] = env.now
            _record(log, pool, env.now, i, eventlog.MR_START, eventlog.MANUAL_REVIEW, cls)
            yield env.timeout(float(tb.review_time[i]))
            tb.t_approved[i] = env.now
        _record(log, pool, env.now, i, eventlog.APPROVED, eventlog.MANUAL_REVIEW, cls)
    else:
        tb.t_approved[i] = env.now
        _record(log, pool, env.now, i, eventlog.APPROVED, eventlog.AUTOMATED_SCREEN, cls)

    # R5: instant_push (A26-A28) or the ach_gate (A20-A24).
    if routing.r5_is_instant(cls):
        yield env.timeout(float(tb.push_time[i]))
        tb.t_final[i] = env.now
        _record(log, pool, env.now, i, eventlog.FINAL, eventlog.INSTANT_PUSH, cls)
    else:
        gate.join(i)


def source(env, cfg, derived, table, pool, gate, log=None):
    """Start transfer(i) at t0[i] for each row, in t0 order (A01)."""
    t0 = table.t0
    for i in range(len(table)):
        # max(0, ...) guards against a negative delay of one rounding unit, since
        # env.now = previous now + (t0 - previous now) may round just past t0.
        yield env.timeout(max(0.0, float(t0[i]) - env.now))
        env.process(transfer(env, i, cfg, derived, table, pool, gate, log))


def build(env, cfg, derived, table, log=None):
    """Create the ReviewPool and ACHGate, start the source, and return (pool, gate)."""
    pool = ReviewPool(env, derived.c_m)
    gate = ACHGate(env, derived, table, cfg.horizon_hours, pool, log)
    env.process(source(env, cfg, derived, table, pool, gate, log))
    return pool, gate
