# CLAUDE.md

SYS 3062 queuing lab project: a discrete-event simulation of Venmo cash-outs. It measures how the 1-hour cancel/upgrade window on standard transfers affects time_to_funds and upgrade revenue, in a regular week and a holiday week.

## Architecture in brief

- **Engine:** SimPy, one process per transfer (`venmo_sim/model.py`). Each process walks the diagram: window → automated_screen → manual_review (a `PriorityResource`, instant first) → instant_push, or ach_gate → settlement → posting_delay.
- **One data structure:** a `TransferTable` (`venmo_sim/table.py`) of NumPy arrays, one row per transfer in t0 order. `arrivals.py` creates it, `model.py` fills in timestamps, `week.status_at` sets each transfer's status, and `metrics.py` reads it. Each column has exactly one writer.
- **Randomness:** every per-transfer random value is drawn at birth in `arrivals.py`, from separate streams set up by `rng.py`. This keeps common random numbers (crn) intact across combinations. No other module draws random numbers.
- **Parameters:** defaults live in `config.py`, each tagged with its A-number. Derived quantities are computed in `derived.py`, and calendar logic is in `calendar.py`. Experiments are `studies/*.json` files that list only overrides. Model logic contains no hard-coded numbers.
- **Running:** `python -m venmo_sim.experiment studies/<name>.json` runs locally with a conda-forge env. On Slurm it adds `--task N`, one replication per array task. `analysis.py` produces confidence intervals and paired differences.
- **Tests:** three files with at most two tests each. `python -m pytest` must pass before any change is done.

## Reference documents

All of these files live in the `documentation/` folder, not the repository root.

| File | What it is |
|---|---|
| `documentation/system_assumptions_v3.txt` | The conceptual model: assumptions A01–A36 (arrivals, window behavior, review, ach_gate and settlement, instant_push, economics, experiment design), each tagged with its evidence basis. The code must implement these exactly. |
| `documentation/research_questions_and_metrics.md` | The research question and the metrics that answer it: Q1 (time_to_funds, manual_review_wait, in_system counts, spread) and Q2 (cancels, upgrades, cost, revenue, profit), with their exact definitions. `metrics.py` implements these. |
| `documentation/jargon.txt` | The project vocabulary. Every term used in the documents and the code (e.g. design_regime, transfer_regime, combination, group, t0, t_final, in_system, ach_gate) is defined here. Use these names in code; never use the retired terms listed there. |
| `documentation/venmo_queuing_diagram.png` | The routing network diagram: two arrival streams, the stations, routers R1–R5, and the exits. Dashed "no queue" boxes are pure_delays; only manual_review and the ach_gate hold queues. `model.transfer` follows it step by step. |
| `documentation/code_architecture.md` | The full code specification: every file and function, how they interact, the TransferTable schema, the tests, and which assumption each piece implements. Read it before changing code. |
| `documentation/test_conditions.md` | The six verification tests in prose: inputs, expected values (including the hand-computed deterministic trace) and tolerances. Authoritative over the brief list in code_architecture §7. |
| `documentation/standin_inputs.json` | Stand-in values (not researched) for every model input, keyed by `Config` field name. Times are in hours, clock times in hours past midnight ET. `config.py` defaults copy these. |
| `documentation/implementation_plan.txt` | The order to build the codebase, in six phases with a test checkpoint after each, plus the decisions to settle before coding. |

## Rules

- Use `documentation/jargon.txt` names exactly.
- Draw random numbers only in `arrivals.py`.
- Put new numbers in `config.py` with their assumption tag/identifier.
- Never reduce arrival volume or c_m to make a run faster.
- When code and documents disagree, `documentation/system_assumptions_v3.txt` and `documentation/research_questions_and_metrics.md` win. Flag the conflict rather than guessing.
- No new dependencies, frameworks, abstract base classes or plugin systems unless asked.
- Never weaken or delete a verification test to make it pass; report the failure.
-  Functions descriptions should not be more than 50 words unless absolutely necessary.
