"""A DuckDB warehouse with one feature snapshot per day and a predictions table partitioned by day."""
from __future__ import annotations

from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd

FEATURES = ["tenure_months", "monthly_bill", "support_calls_90d", "dropped_calls_30d", "data_gb"]


def connect(path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(path)
    con.execute("""create table if not exists features (snapshot_date date, customer_id int, tenure_months int,
                   monthly_bill double, support_calls_90d int, dropped_calls_30d int, data_gb double,
                   churned_next_30d boolean)""")
    con.execute("""create table if not exists predictions (score_date date, customer_id int, churn_probability double,
                   model_name varchar, model_version varchar, scored_at timestamp)""")
    return con


def snapshot(day: date, n: int = 5_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + day.toordinal())
    df = pd.DataFrame({"snapshot_date": day, "customer_id": np.arange(n),
                       "tenure_months": rng.integers(1, 100, n), "monthly_bill": rng.normal(65, 20, n).round(2),
                       "support_calls_90d": rng.poisson(1.0, n), "dropped_calls_30d": rng.poisson(2.0, n),
                       "data_gb": rng.lognormal(2.3, 0.6, n).round(1)})
    z = -2.2 + 0.5 * df.support_calls_90d + 0.2 * df.dropped_calls_30d - 0.02 * df.tenure_months + 0.01 * (df.monthly_bill - 65)
    df["churned_next_30d"] = rng.random(n) < 1 / (1 + np.exp(-z))
    return df


def load_days(con, first: date, days: int, skip: set[date] = frozenset()) -> None:
    for i in range(days):
        d = first + timedelta(days=i)
        if d not in skip:
            con.register("snap", snapshot(d))
            con.execute("insert into features select * from snap")
            con.unregister("snap")
