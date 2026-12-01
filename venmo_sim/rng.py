"""The random-number tree that makes crn work (code_architecture.md Section 6; A33).

Only this module creates generators, and only arrivals.py draws from them.
Imports nothing from the project.
"""

import numpy as np

# One stream per random input, in A33's order. Never reorder: a stream's seed
# depends on its position, so reordering changes every replication.
STREAMS = ("arrivals_standard", "arrivals_instant", "window", "screen",
           "flag", "review", "push", "posting")


def make_streams(base_seed, rep):
    """Return {stream: Generator} for replication rep (A33).

    SeedSequence(base_seed) spawns one child per replication and that child one
    grandchild per stream, so replication rep gets identical generators in every combination.
    """
    replication = np.random.SeedSequence(base_seed).spawn(rep + 1)[rep]
    return {name: np.random.default_rng(seed)
            for name, seed in zip(STREAMS, replication.spawn(len(STREAMS)))}
