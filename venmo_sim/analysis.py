"""Turns a study's summary rows into reported results (code_architecture.md Section 6; A17, A33).

    python -m venmo_sim.analysis inputs/studies/<name>.json [--target metric=half_width ...]

Writes results/<study>/analysis/: confidence_intervals.csv, paired_differences.csv and
one figure of paired differences per research question. Intervals are 95% each, with
no multiple-comparison correction. NaN replications are left out and n is reported.
"""

import argparse
import math

import matplotlib
matplotlib.use("Agg")   # files only; no display needed (Slurm, tests)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from venmo_sim import io
from inputs.config import DESIGN_REGIMES, HOLIDAY, NO_WINDOW, REGULAR, WINDOW
from venmo_sim.experiment import ID_COLUMNS

LEVEL = 0.95
DID = "holiday_minus_regular"   # transfer_regime label of the difference-in-differences

# Window standard in_system plus in_window_at_t_end, comparable with no_window standard
# in_system (research_questions_and_metrics.md, Q1(vii)).
BACKLOG = "standard_backlog_at_t_end"

# Metrics plotted for each question, with their units.
FIGURES = {
    "q1": ("Q1: time_to_funds and manual_review", {
        "mean_ttf_standard": "h", "mean_ttf_instant": "h",
        "mean_manual_review_wait_standard": "h", "mean_manual_review_wait_instant": "h",
        "sd_ttf_standard": "h", "sd_ttf_instant": "h",
        BACKLOG: "transfers", "in_system_instant": "transfers"}),
    "q2": ("Q2: cancels, upgrades, cost and revenue", {
        "n_cancels": "transfers", "n_upgrades": "transfers",
        "standard_cost": "$", "instant_cost": "$", "instant_revenue": "$", "instant_profit": "$"}),
}

SERIES = "#257de0"        # dataviz reference palette, categorical slot 1
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"


def metric_columns(df):
    """Every numeric non-identifier column."""
    return [c for c in df.columns if c not in ID_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]


def add_derived_metrics(df):
    """Return a copy with standard_backlog_at_t_end = in_system_standard + in_window_at_t_end."""
    df = df.copy()
    df[BACKLOG] = df["in_system_standard"] + df["in_window_at_t_end"]
    return df


def interval(values, level=LEVEL):
    """Mean, SD and t interval of the non-NaN values: Ȳ ± t_{n−1} · S / √n. NaN where n is too small."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    n = len(v)
    mean = v.mean() if n else math.nan
    sd = v.std(ddof=1) if n >= 2 else math.nan
    half = stats.t.ppf(0.5 + level / 2, n - 1) * sd / math.sqrt(n) if n >= 2 else math.nan
    return {"n": n, "mean": mean, "sd": sd, "half_width": half,
            "lower": mean - half, "upper": mean + half}


def confidence_intervals(df, level=LEVEL):
    """One row per (variant, combination, metric): the interval across replications."""
    rows = []
    for (variant, transfer_regime, design_regime), g in df.groupby(
            ["variant", "transfer_regime", "design_regime"], sort=False):
        for m in metric_columns(df):
            rows.append({"variant": variant, "transfer_regime": transfer_regime,
                         "design_regime": design_regime, "metric": m, **interval(g[m], level)})
    return pd.DataFrame(rows)


def _by_rep(g, design_regime, metric):
    """One combination's metric as a Series indexed by rep."""
    return g[g["design_regime"] == design_regime].set_index("rep")[metric]


def paired_differences(df, level=LEVEL):
    """Window − no_window per replication within each transfer_regime, and holiday − regular of that.

    Pairing by rep uses crn; a rep counts only where both sides are defined.
    """
    rows = []
    for variant, gv in df.groupby("variant", sort=False):
        for m in metric_columns(df):
            d = {}
            for tr, g in gv.groupby("transfer_regime", sort=False):
                if set(DESIGN_REGIMES) <= set(g["design_regime"]):
                    d[tr] = _by_rep(g, WINDOW, m) - _by_rep(g, NO_WINDOW, m)
            if REGULAR in d and HOLIDAY in d:
                d[DID] = d[HOLIDAY] - d[REGULAR]
            for tr, diff in d.items():
                rows.append({"variant": variant, "transfer_regime": tr, "metric": m,
                             **interval(diff, level)})
    return pd.DataFrame(rows)


def replications_needed(pilot_df, targets, level=LEVEL):
    """Smallest R with t_{R−1} · S / √R ≤ the target half-width, S from the pilot's paired differences.

    targets: {metric: absolute half-width}. One row per target and transfer_regime.
    """
    pd_ = paired_differences(add_derived_metrics(pilot_df), level)
    rows = []
    for metric, h in targets.items():
        sel = pd_[pd_["metric"] == metric]
        if sel.empty:
            raise ValueError(f"unknown metric {metric!r}")
        for _, r in sel.iterrows():
            if math.isnan(r["sd"]):
                need = math.nan
            else:
                need = max(2, math.ceil((stats.norm.ppf(0.5 + level / 2) * r["sd"] / h) ** 2))
                while stats.t.ppf(0.5 + level / 2, need - 1) * r["sd"] / math.sqrt(need) > h:
                    need += 1
            rows.append({"variant": r["variant"], "transfer_regime": r["transfer_regime"],
                         "metric": metric, "pilot_n": r["n"], "pilot_half_width": r["half_width"],
                         "target_half_width": h, "replications_needed": need})
    return pd.DataFrame(rows)


def plot_paired_differences(diffs, variant, key, path):
    """Small multiples, one panel per metric: each paired difference with its interval."""
    title, units = FIGURES[key]
    order = [REGULAR, HOLIDAY, DID]
    labels = ["regular", "holiday", "holiday −\nregular"]
    ncols = 4
    nrows = math.ceil(len(units) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.9 * nrows), squeeze=False)
    sel = diffs[diffs["variant"] == variant].set_index(["metric", "transfer_regime"])
    for ax, (metric, unit) in zip(axes.flat, units.items()):
        x = [i for i, tr in enumerate(order) if (metric, tr) in sel.index]
        rows = [sel.loc[(metric, order[i])] for i in x]
        ax.axhline(0, color=INK_SECONDARY, linewidth=1)
        ax.errorbar(x, [r["mean"] for r in rows], yerr=[r["half_width"] for r in rows],
                    fmt="o", color=SERIES, markersize=6, elinewidth=2, capsize=4)
        if all(r["n"] == 0 for r in rows):
            ax.text(0.5, 0.5, "undefined in every replication", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color=INK_SECONDARY)
        ax.set_xticks(range(len(order)), labels, fontsize=8, color=INK)
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_title(f"{metric} ({unit})", fontsize=9, color=INK)
        ax.tick_params(axis="y", labelsize=8, colors=INK_SECONDARY)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in list(axes.flat)[len(units):]:
        ax.set_visible(False)
    fig.suptitle(f"{title}: window − no_window, mean and {LEVEL:.0%} interval (variant {variant})",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Confidence intervals and paired differences.")
    parser.add_argument("study", help="path to an inputs/studies/*.json file whose tasks have finished")
    parser.add_argument("--target", action="append", default=[], metavar="METRIC=HALF_WIDTH",
                        help="print the replications needed for this paired-difference half-width")
    args = parser.parse_args(argv)

    study = io.load_study(args.study)
    df = add_derived_metrics(io.read_summaries(study))
    expected = len(study["variants"]) * len(study["combinations"]) * study["replications"]
    if len(df) < expected:
        print(f"warning: {len(df)} of {expected} summaries found; missing tasks are left out")
    out = io.results_dir(study) / "analysis"
    out.mkdir(exist_ok=True)
    ci = confidence_intervals(df)
    diffs = paired_differences(df)
    ci.to_csv(out / "confidence_intervals.csv", index=False)
    diffs.to_csv(out / "paired_differences.csv", index=False)
    for variant in diffs["variant"].unique():
        for key in FIGURES:
            plot_paired_differences(diffs, variant, key, out / f"{key}_paired_differences_v{variant}.png")
    print(f"wrote {out}")

    if args.target:
        targets = {}
        for t in args.target:
            metric, _, value = t.partition("=")
            targets[metric] = float(value)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            need = replications_needed(df.drop(columns=[BACKLOG]), targets)
            print(need.to_string(index=False))
            print(f"replications needed (max): {need['replications_needed'].max()}")


if __name__ == "__main__":
    main()
