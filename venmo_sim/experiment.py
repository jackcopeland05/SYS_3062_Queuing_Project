"""Command-line entry point that runs a study (code_architecture.md Section 6; A33).

    python -m venmo_sim.experiment inputs/studies/<name>.json --task N     one task, as on Slurm
    python -m venmo_sim.experiment inputs/studies/<name>.json [--workers K] every task, locally
    python -m venmo_sim.experiment inputs/studies/<name>.json --count      print the number of tasks

Task number = combination_index * R + rep, where combination_index runs over the
study's combinations, repeated for each variant. Replication rep uses the same
seeds in every combination (crn).
"""

import argparse
import json
import multiprocessing
import sys
import time
import traceback
from pathlib import Path

from venmo_sim import derived as derived_mod
from venmo_sim import io, metrics, week
from inputs.config import build_combination

# Identifier columns written before the metrics in every summary row; analysis.py
# treats every other numeric column as a metric.
ID_COLUMNS = ("task", "study", "variant", "variant_overrides", "design_regime", "transfer_regime",
              "rep", "base_seed", "c_m", "peak_offered_load_ratio", "config_hash", "runtime_s")


def n_tasks(study):
    """Number of tasks: variants x combinations x replications."""
    return len(study["variants"]) * len(study["combinations"]) * study["replications"]


def task_spec(study, task):
    """Return (variant index, design_regime, transfer_regime, rep) for a task number."""
    if not 0 <= task < n_tasks(study):
        raise ValueError(f"task {task} outside 0..{n_tasks(study) - 1}")
    combination_index, rep = divmod(task, study["replications"])
    variant, k = divmod(combination_index, len(study["combinations"]))
    design_regime, transfer_regime = study["combinations"][k]
    return variant, design_regime, transfer_regime, rep


def _variant_own_overrides(study, variant):
    """The variant's own keys: what it sets beyond the study-wide overrides and top-level keys."""
    full, shared = study["variants"][variant], study["overrides"]
    own = {k: v for k, v in full.items()
           if k not in io.TOP_LEVEL_CONFIG_KEYS and (k not in shared or shared[k] != v)}
    return json.dumps(own, sort_keys=True)


def run_task(study, task, root=None):
    """Run one (variant, combination, replication); write its summary row (and table/log if asked).

    Returns the summary row.
    """
    variant, design_regime, transfer_regime, rep = task_spec(study, task)
    cfg = build_combination(design_regime, transfer_regime, study["variants"][variant])
    start = time.perf_counter()
    table, info, log = week.simulate(cfg, rep, event_log=study["event_log"],
                                     check=study["check_invariants"])
    summary = metrics.compute(table, cfg, derived_mod.compute(cfg))
    ids = {
        "task": task, "study": study["name"], "variant": variant,
        "variant_overrides": _variant_own_overrides(study, variant),
        "design_regime": design_regime, "transfer_regime": transfer_regime, "rep": rep,
        "base_seed": info.base_seed, "c_m": info.c_m,
        "peak_offered_load_ratio": info.peak_offered_load_ratio,
        "config_hash": info.config_hash, "runtime_s": time.perf_counter() - start,
    }
    row = {**ids, **summary}
    io.write_summary(row, study, task, root)
    if study["save_tables"]:
        io.write_table(table, study, task, root)
    if log is not None:
        io.write_event_log(log, study, task, root)
    return row


def check_results_folder(study, root=None):
    """Raise if results/<name>/study.json exists and differs from this study (stale results)."""
    path = Path(root or io.RESULTS_ROOT) / study["name"] / "study.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != json.loads(json.dumps(study)):
            raise SystemExit(f"{path} differs from the study being run. Its results came from "
                             "different inputs: delete that folder or rename the study.")


def _summary_exists(study, task, root=None):
    return (Path(root or io.RESULTS_ROOT) / study["name"] / f"summary_{task}.parquet").exists()


def _run_one(args):
    """Worker wrapper: run a task and report (task, error text or None, runtime_s). Never raises."""
    study, task, root = args
    start = time.perf_counter()
    try:
        run_task(study, task, root)
        return task, None, time.perf_counter() - start
    except Exception:
        return task, traceback.format_exc(), time.perf_counter() - start


def _describe(study, task):
    variant, design_regime, transfer_regime, rep = task_spec(study, task)
    return f"task {task:>4}  variant {variant}  {design_regime}/{transfer_regime}  rep {rep}"


def run_all(study, workers=None, skip_existing=False, root=None):
    """Run every task, serially or on a pool of workers; return the list of failed task numbers.

    Each worker runs one task and exits (maxtasksperchild=1), returning its memory to the OS.
    """
    tasks = [t for t in range(n_tasks(study))
             if not (skip_existing and _summary_exists(study, t, root))]
    print(f"{study['name']}: {len(tasks)} of {n_tasks(study)} tasks to run", flush=True)
    jobs = [(study, t, root) for t in tasks]
    failed = []

    def report(result):
        task, error, seconds = result
        print(f"{_describe(study, task)}  {seconds:8.1f} s  {'FAILED' if error else 'ok'}", flush=True)
        if error:
            print(error, file=sys.stderr, flush=True)
            failed.append(task)

    if workers and workers > 1:
        with multiprocessing.Pool(workers, maxtasksperchild=1) as pool:
            for result in pool.imap_unordered(_run_one, jobs, chunksize=1):
                report(result)
    else:
        for job in jobs:
            report(_run_one(job))
    return sorted(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a study: one task (--task) or all of them.")
    parser.add_argument("study", help="path to an inputs/studies/*.json file")
    parser.add_argument("--task", type=int, help="run only this task (one Slurm array task)")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes for a local run")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip tasks whose summary file already exists")
    parser.add_argument("--count", action="store_true", help="print the number of tasks and exit")
    args = parser.parse_args(argv)

    study = io.load_study(args.study)
    if args.count:
        print(n_tasks(study))
        return 0
    if args.task is not None and not 0 <= args.task < n_tasks(study):
        parser.error(f"--task must be in 0..{n_tasks(study) - 1} for {study['name']}")
    check_results_folder(study)
    if args.task is not None:
        if args.skip_existing and _summary_exists(study, args.task):
            print(f"{_describe(study, args.task)}  summary exists, skipped")
            return 0
        task, error, seconds = _run_one((study, args.task, None))
        print(f"{_describe(study, task)}  {seconds:8.1f} s  {'FAILED' if error else 'ok'}")
        if error:
            print(error, file=sys.stderr)
            return 1
        return 0
    failed = run_all(study, args.workers, args.skip_existing)
    if failed:
        print(f"{len(failed)} task(s) failed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":   # required on Windows, where each worker re-imports this module
    sys.exit(main())
