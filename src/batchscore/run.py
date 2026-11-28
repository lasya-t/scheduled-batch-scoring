"""Entry point a scheduler calls once a day (cron, Airflow, a GitHub Actions schedule...).

    python -m batchscore.run --date 2025-03-03 --warehouse wh.duckdb --mlflow-root ./mlflow
    python -m batchscore.run --from 2025-03-01 --to 2025-03-03 --version 1     # backfill with a pinned version

Exit code 2 when the day's features are missing, so the scheduler marks the run failed and can retry later.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta

from batchscore import registry
from batchscore.job import StaleFeatures, score_day
from batchscore.warehouse import connect


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--date", type=date.fromisoformat)
    p.add_argument("--from", dest="start", type=date.fromisoformat)
    p.add_argument("--to", dest="end", type=date.fromisoformat)
    p.add_argument("--version", help="score with this model version instead of the champion")
    p.add_argument("--warehouse", default="warehouse.duckdb")
    p.add_argument("--mlflow-root", default=".")
    a = p.parse_args(argv)
    days = [a.date] if a.date else [a.start + timedelta(days=i) for i in range((a.end - a.start).days + 1)]
    client = registry.setup(a.mlflow_root)
    con = connect(a.warehouse)
    for d in days:
        try:
            print(score_day(con, client, d, pinned_version=a.version))
        except StaleFeatures as e:
            print(f"FAILED {d}: {e}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
