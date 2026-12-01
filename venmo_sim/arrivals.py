"""Creates the week's transfers and draws all their randomness at birth (code_architecture.md Section 6).

The only module that draws random numbers. Each stream is consumed in t0 order,
one value (or one window pair) per transfer, so a run with a shorter horizon
receives exactly the first rows of the full week (A33).
"""

import numpy as np

from venmo_sim import calendar
from venmo_sim.table import Class, allocate


def nhpp(rng, rates_per_hour, horizon):
    """Sorted times in [0, horizon) of a piecewise-constant Poisson process (A01, A02).

    Draws N_h ~ Poisson(rate_h x 1 h) for every hour first, then N_h uniform
    times within each hour, in hour order, only for hours before horizon.
    """
    counts = rng.poisson(rates_per_hour)[:int(np.ceil(horizon))]
    hours = np.repeat(np.arange(len(counts), dtype=float), counts)
    times = np.sort(hours + rng.random(len(hours)))
    return times[times < horizon]


def generate(cfg, derived, streams):
    """Return a TransferTable with the birth columns filled, in t0 order (A01-A03, A08, A13-A15, A24, A27, A33).

    Every input is drawn for every transfer, used or not, so transfer k gets the
    same values in every combination.
    """
    lam_standard, lam_instant = calendar.rate_table(cfg)
    t_standard = nhpp(streams["arrivals_standard"], lam_standard, cfg.horizon_hours)
    t_instant = nhpp(streams["arrivals_instant"], lam_instant, cfg.horizon_hours)
    t0 = np.concatenate([t_standard, t_instant])
    order = np.argsort(t0, kind="stable")
    n = len(t0)

    tb = allocate(n)
    tb.t0[:] = t0[order]
    tb.original_class[:] = np.repeat([Class.STANDARD, Class.INSTANT],
                                     [len(t_standard), len(t_instant)])[order]   # A03

    pairs = streams["window"].random((n, 2))        # (E, U) interleaved per transfer (A08)
    tb.E_window[:] = -np.log1p(-pairs[:, 0])        # Exp(1) by inversion
    tb.U_window[:] = pairs[:, 1]
    del pairs

    tb.screen_time[:] = streams["screen"].exponential(cfg.screen_mean, n)         # A13
    tb.flagged[:] = streams["flag"].random(n) < cfg.q                             # A14
    tb.review_time[:] = streams["review"].exponential(cfg.review_mean, n)         # A15
    tb.push_time[:] = cfg.push_shift + streams["push"].lognormal(                 # A27
        cfg.push_mu, cfg.push_sigma, n)
    tb.posting_delay[:] = streams["posting"].lognormal(                           # A24
        derived.posting_mu, derived.posting_sigma, n)
    return tb
