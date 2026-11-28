from __future__ import annotations

import os
from datetime import date

import pandas as pd
from sklearn.metrics import roc_auc_score

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from batchscore import registry  # noqa: E402
from batchscore.job import StaleFeatures, score_day  # noqa: E402
from batchscore.warehouse import connect, load_days  # noqa: E402

D1, D2, D3, D4 = (date(2025, 3, d) for d in (1, 2, 3, 4))


def world():
    client = registry.setup()
    v1, v2 = registry.two_versions(client)
    con = connect()
    load_days(con, D1, 4, skip={D4})  # the 4 March snapshot never arrives
    return client, con, v1, v2


def _top(con, day, version=None, share=0.1) -> set[int]:
    q = "select customer_id, churn_probability from predictions where score_date = ?"
    df = con.execute(q + (" and model_version = ?" if version else ""), [day, version] if version else [day]).df()
    return set(df.nlargest(int(len(df) * share), "churn_probability").customer_id)


def promotion_mid_run() -> pd.DataFrame:
    rows = []
    for careful in (True, False):
        client, con, v1, v2 = world()
        promote = lambda i: client.set_registered_model_alias(registry.NAME, "champion", v2) if i == 2 else None  # noqa: E731
        r = score_day(con, client, D1, careful=careful, between_chunks=promote)
        by_v = con.execute("select model_version, count(*) from predictions group by 1 order by 1").fetchall()
        rows.append({"job": "careful (champion resolved once)" if careful else "naive (looked up per chunk)",
                     "versions_in_one_day": ", ".join(f"v{v}: {n:,}" for v, n in by_v)})
    return pd.DataFrame(rows)


def reruns() -> pd.DataFrame:
    rows = []
    for careful in (True, False):
        client, con, *_ = world()
        for _ in range(2):
            score_day(con, client, D1, careful=careful)
        n, distinct = con.execute("select count(*), count(distinct customer_id) from predictions").fetchone()
        rows.append({"job": "careful (replace the partition)" if careful else "naive (append)",
                     "runs": 2, "rows": n, "customers": distinct})
    return pd.DataFrame(rows)


def missing_snapshot() -> pd.DataFrame:
    rows = []
    for careful in (True, False):
        client, con, *_ = world()
        try:
            r = score_day(con, client, D4, careful=careful)
            outcome = f"scored {r['rows']:,} customers using the {r['snapshot_used']} snapshot"
        except StaleFeatures as e:
            outcome = f"refused: {e}"
        rows.append({"job": "careful" if careful else "naive", "4 March": outcome})
    return pd.DataFrame(rows)


def backfill() -> pd.DataFrame:
    """Day 1 was scored with v1. Later v2 becomes champion. Rescoring day 1 'with the champion' rewrites history."""
    client, con, v1, v2 = world()
    score_day(con, client, D1)
    labels = con.execute("select customer_id, churned_next_30d from features where snapshot_date = ?", [D1]).df()
    original = _top(con, D1)
    client.set_registered_model_alias(registry.NAME, "champion", v2)
    score_day(con, client, D1)  # careful job, but with today's champion
    rescored = _top(con, D1)
    score_day(con, client, D1, pinned_version=v1)  # the version that actually made the decisions
    pinned = _top(con, D1)

    def auc(version):
        p = registry.load(version).predict_proba(
            con.execute("select * from features where snapshot_date = ?", [D1]).df()[registry.FEATURES])[:, 1]
        return round(roc_auc_score(labels.churned_next_30d, p), 4)

    return pd.DataFrame([
        {"rescore of 1 March": "with today's champion (v2)", "top-10% list overlap with what was sent": f"{len(original & rescored) / len(original):.0%}",
         "auc_on_that_day": auc(v2)},
        {"rescore of 1 March": "pinned to the version used then (v1)", "top-10% list overlap with what was sent": f"{len(original & pinned) / len(original):.0%}",
         "auc_on_that_day": auc(v1)}])
