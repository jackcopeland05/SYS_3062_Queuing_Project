"""All reading and writing, so file formats and paths stay out of the model (code_architecture.md Section 6).

Results go to <repo root>/results/<study name>/ unless a root is given. Every
file is written to a temporary name and then renamed, so parallel Slurm tasks
and readers never see a half-written file.
"""

import json
import os
import re
import tempfile
from pathlib import Path

import pandas as pd

from venmo_sim.config import DESIGN_REGIMES, TRANSFER_REGIMES, Config, build_combination
from venmo_sim.table import to_frame

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"

# Combination order used for task numbering: (window, regular), (no_window, regular),
# (window, holiday), (no_window, holiday) (code_architecture.md, experiment.py).
ALL_COMBINATIONS = tuple((d, t) for t in TRANSFER_REGIMES for d in DESIGN_REGIMES)

REQUIRED_KEYS = ("name", "replications")
STUDY_DEFAULTS = {
    "base_seed": Config.base_seed,
    "combinations": "all",
    "overrides": {},
    "variants": [],
    "horizon_hours": Config.horizon_hours,
    "save_tables": False,
    "event_log": False,
    "check_invariants": False,
}
_TOP_LEVEL_CONFIG_KEYS = ("base_seed", "horizon_hours")


def load_study(path):
    """Read a study .json, fill defaults and validate it; return the normalized dict.

    combinations becomes a list of (design_regime, transfer_regime); variants becomes the
    full override dict of each variant (overrides + variant + base_seed + horizon_hours).
    Every Config is built once, so a bad override fails here.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    errors = []
    unknown = set(raw) - set(REQUIRED_KEYS) - set(STUDY_DEFAULTS)
    if unknown:
        errors.append(f"unknown study keys {sorted(unknown)}")
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        errors.append(f"missing study keys {missing}")
    if errors:
        raise ValueError(f"invalid study {path}: " + "; ".join(errors))
    study = {**STUDY_DEFAULTS, **raw}

    def need(ok, message):
        if not ok:
            errors.append(message)

    need(isinstance(study["name"], str) and re.fullmatch(r"[A-Za-z0-9_.-]+", study["name"]),
         "name must be letters, digits, '_', '.' or '-' (it names the results folder)")
    need(isinstance(study["replications"], int) and study["replications"] >= 1,
         "replications must be an int >= 1")
    for key in ("save_tables", "event_log", "check_invariants"):
        need(isinstance(study[key], bool), f"{key} must be true or false")
    need(isinstance(study["overrides"], dict), "overrides must be an object")
    need(isinstance(study["variants"], list) and all(isinstance(v, dict) for v in study["variants"]),
         "variants must be a list of objects")
    clash = set(_TOP_LEVEL_CONFIG_KEYS) & set(study["overrides"]).union(
        *(v for v in study["variants"] if isinstance(v, dict)))
    need(not clash, f"{sorted(clash)} belong at the top level of the study, not in overrides")

    combos = study["combinations"]
    if combos == "all":
        combos = list(ALL_COMBINATIONS)
    else:
        combos = [tuple(c) for c in combos] if isinstance(combos, list) else []
        need(combos and all(c in ALL_COMBINATIONS for c in combos),
             f'combinations must be "all" or a list of pairs from {list(ALL_COMBINATIONS)}')
    if errors:
        raise ValueError(f"invalid study {path}: " + "; ".join(errors))

    top = {k: study[k] for k in _TOP_LEVEL_CONFIG_KEYS}
    study["combinations"] = combos
    study["variants"] = [{**study["overrides"], **v, **top} for v in (study["variants"] or [{}])]
    for variant in study["variants"]:
        for design_regime, transfer_regime in combos:
            build_combination(design_regime, transfer_regime, variant)   # raises on bad overrides
    return study


def _atomic_write(path, write):
    """Call write(temp_path), then rename the temp file to path."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def results_dir(study, root=None):
    """Return results/<study name>/, creating it and writing the normalized study as study.json if absent."""
    folder = Path(root or RESULTS_ROOT) / study["name"]
    folder.mkdir(parents=True, exist_ok=True)
    study_file = folder / "study.json"
    if not study_file.exists():
        text = json.dumps(study, indent=2)
        _atomic_write(study_file, lambda tmp: Path(tmp).write_text(text, encoding="utf-8"))
    return folder


def _write_frame(frame, study, kind, task, root):
    path = results_dir(study, root) / f"{kind}_{task}.parquet"
    _atomic_write(path, lambda tmp: frame.to_parquet(tmp, index=False))
    return path


def write_summary(row, study, task, root=None):
    """Write one summary row (dict) to results/<study>/summary_<task>.parquet; return the path."""
    return _write_frame(pd.DataFrame([row]), study, "summary", task, root)


def write_table(table, study, task, root=None):
    """Write a TransferTable to results/<study>/table_<task>.parquet, for inspection; return the path."""
    return _write_frame(to_frame(table), study, "table", task, root)


def write_event_log(log, study, task, root=None):
    """Write an EventLog to results/<study>/event_log_<task>.parquet; return the path."""
    return _write_frame(log.to_frame(), study, "event_log", task, root)


def read_summaries(study, root=None):
    """Return every summary_<task>.parquet of the study as one DataFrame, in task order."""
    folder = Path(root or RESULTS_ROOT) / study["name"]
    files = sorted(folder.glob("summary_*.parquet"), key=lambda p: int(p.stem.split("_")[1]))
    if not files:
        raise FileNotFoundError(f"no summary files in {folder}")
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
