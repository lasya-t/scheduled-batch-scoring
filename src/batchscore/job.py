"""The daily scoring job: score every customer in the day's feature snapshot with the champion model.

The careful version resolves the champion once and uses it for the whole run, refuses to score if the day's
snapshot is missing, and replaces the day's partition in one transaction. The naive version does none of that.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Callable

import pandas as pd

from batchscore.registry import NAME, champion, load
from batchscore.warehouse import FEATURES

CHUNK = 1_000


class StaleFeatures(Exception):
    pass


def score_day(con, client, day: date, careful: bool = True, between_chunks: Callable[[int], None] | None = None,
              pinned_version: str | None = None) -> dict:
    snap_date = con.execute("select max(snapshot_date) from features where snapshot_date <= ?", [day]).fetchone()[0]
    if snap_date is None or (careful and snap_date != day):
        if careful:
            raise StaleFeatures(f"no feature snapshot for {day} (latest is {snap_date})")
    feats = con.execute("select * from features where snapshot_date = ?", [snap_date]).df()
    version = pinned_version or champion(client)
    model = load(version)
    out = []
    for i, start in enumerate(range(0, len(feats), CHUNK)):
        if between_chunks:
            between_chunks(i)
        if not careful and not pinned_version:
            v = champion(client)  # looked up again for every chunk
            if v != version:
                version, model = v, load(v)
        chunk = feats.iloc[start:start + CHUNK]
        out.append(pd.DataFrame({"score_date": day, "customer_id": chunk.customer_id,
                                 "churn_probability": model.predict_proba(chunk[FEATURES])[:, 1],
                                 "model_name": NAME, "model_version": version,
                                 "scored_at": datetime.now(timezone.utc).replace(tzinfo=None)}))
    preds = pd.concat(out, ignore_index=True)
    con.register("preds", preds)
    if careful:
        con.execute("begin")
        con.execute("delete from predictions where score_date = ?", [day])
        con.execute("insert into predictions select * from preds")
        con.execute("commit")
    else:
        con.execute("insert into predictions select * from preds")
    con.unregister("preds")
    return {"day": day, "rows": len(preds), "snapshot_used": snap_date,
            "versions": sorted(preds.model_version.unique())}
