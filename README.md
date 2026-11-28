# scheduled-batch-scoring

A daily batch job that scores every customer with the current churn model. Models live in an MLflow model
registry, with a `champion` alias pointing at the version in use. Every prediction row records the model version
that made it. The job is written to be rerun, backfilled and interrupted safely, and each rule is shown against a
naive version that skips it.

The tracker listed Airflow; the job is a plain entry point (`python -m batchscore.run --date …`) that any
scheduler can call, and it uses its exit code to tell the scheduler when it should retry.

## What the careful job does

- Resolves `champion` **once** at the start and uses that version for the whole run.
- Refuses to score a day whose feature snapshot hasn't arrived (exit code 2), instead of quietly using an older one.
- Replaces the day's partition in one transaction (`delete` + `insert` inside `begin … commit`), so a rerun gives
  the same rows, not double.
- Can be pinned to a version (`--version 1`) for backfills.

DuckDB holds the feature snapshots and predictions; MLflow uses a local SQLite store.

## Results

`python -m batchscore` (with `PYTHONPATH=src`). 5,000 customers per day. v1 is logistic regression, v2 gradient
boosting.

**The champion is promoted while the job is running** (after 2 of 5 chunks)

| job | versions in one day's predictions |
|---|---|
| careful (champion resolved once) | v1: 5,000 |
| naive (looked up per chunk) | **v1: 2,000, v2: 3,000** |

The naive job's output for 1 March came from two different models, so a "top 10%"
list taken from it mixes them.

**The same day run twice**

| job | rows | customers |
|---|---|---|
| careful (replace the partition) | 5,000 | 5,000 |
| naive (append) | **10,000** | 5,000 |

**The day's snapshot never arrived** (4 March)

| job | outcome |
|---|---|
| careful | refused: no feature snapshot for 2025-03-04 (latest is 2025-03-03), exit code 2 |
| naive | scored 5,000 customers **using the 3 March snapshot**, stamped as 4 March |

**Backfilling a past day**

1 March was scored with v1, and those scores decided who got a retention offer. Later v2 becomes champion.

| rescore of 1 March | overlap with the top-10% list that was actually sent | AUC on that day |
|---|---|---|
| with today's champion (v2) | **80%** | 0.7259 |
| pinned to the version used then (v1) | 100% | 0.7356 |

Rescoring history with today's model rewrites a fifth of a decision that was already made. A backfill meant to
repair or reproduce past output should pin the version that produced it. That's only possible because every row
records its version. (Here v2 wasn't even better: the promotion was a mistake that the AUC tag in the registry
would have shown.)

## Scheduling

```
# cron, every day at 06:10
10 6 * * *  cd /srv/scoring && python -m batchscore.run --date $(date -d yesterday +\%F) --warehouse wh.duckdb --mlflow-root /srv/mlflow

# a backfill with the version that was champion at the time
python -m batchscore.run --from 2025-03-01 --to 2025-03-03 --version 1
```

## Layout

```
src/batchscore/warehouse.py    feature snapshots and the predictions table (DuckDB)
src/batchscore/registry.py     training, registering and loading versions (MLflow)
src/batchscore/job.py          the scoring job, careful and naive
src/batchscore/run.py          the scheduler's entry point
src/batchscore/experiments.py  the tables above
tests/                         pytest
```

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python -m batchscore
pytest -q
```

MLflow 3 saves scikit-learn models with skops, which refuses to load types it can't verify. The registry code passes
`skops_trusted_types` for the gradient-boosting tree type, because these models are trained here.
