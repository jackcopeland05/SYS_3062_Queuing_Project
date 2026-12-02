"""Runs one replication of one combination from start to finish (code_architecture.md Section 6; A32)."""

from dataclasses import dataclass

import numpy as np
import simpy

from venmo_sim import arrivals, derived as derived_mod, model, rng
from venmo_sim.config import config_hash
from venmo_sim.eventlog import EventLog
from venmo_sim.table import Group, Status, check_invariants


@dataclass(frozen=True)
class RunInfo:
    """Facts about one run, stored with its results."""
    base_seed: int
    rep: int
    c_m: int
    peak_offered_load_ratio: float   # for this run's transfer_regime (A17)
    config_hash: str


def simulate(cfg, rep, event_log=False, check=False, progress=None):
    """Run replication rep of cfg's combination; return (table, info, log). log is None unless event_log."""
    d = derived_mod.compute(cfg)
    streams = rng.make_streams(cfg.base_seed, rep)
    table = arrivals.generate(cfg, d, streams)
    log = EventLog() if event_log else None
    run_model(cfg, d, table, log=log, check=check, progress=progress)
    info = RunInfo(base_seed=cfg.base_seed, rep=rep, c_m=d.c_m,
                   peak_offered_load_ratio=d.peak_offered_load_ratio,
                   config_hash=config_hash(cfg))
    return table, info, log


def run_model(cfg, derived, table, log=None, check=False, progress=None):
    """Run the SimPy model on a table whose birth columns are filled, until t_end; then set status.

    Separate from simulate so tests can pass a hand-built table and Derived.
    progress: optional bar factory such as tqdm, ticked once per simulated hour.
    """
    env = simpy.Environment()
    model.build(env, cfg, derived, table, log)
    if progress is None:
        env.run(until=cfg.horizon_hours)
    else:
        # Advance the clock one simulated hour at a time so the bar can tick.
        # Results are unchanged: run(until=t) stops before any event at exactly t,
        # and the next call processes those events in the same order.
        with progress(total=cfg.horizon_hours, unit="sim h") as bar:
            t = 0.0
            while t < cfg.horizon_hours:
                step = min(t + 1.0, cfg.horizon_hours)
                env.run(until=step)
                bar.update(step - t)
                t = step
    status_at(table, cfg.horizon_hours)
    if check:
        check_invariants(table, cfg)
    return table


def status_at(table, t_end):
    """Set status: cancelled for the cancelled group, completed if t_final <= t_end, else in_system (A32)."""
    tb = table
    tb.status[:] = Status.IN_SYSTEM
    tb.status[~np.isnan(tb.t_final) & (tb.t_final <= t_end)] = Status.COMPLETED
    tb.status[tb.group == Group.CANCELLED] = Status.CANCELLED
