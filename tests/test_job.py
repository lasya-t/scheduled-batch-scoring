import os
from datetime import date

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from batchscore import experiments as ex  # noqa: E402
from batchscore import registry  # noqa: E402
from batchscore.job import StaleFeatures, score_day  # noqa: E402
from batchscore.run import main  # noqa: E402
from batchscore.warehouse import connect, load_days  # noqa: E402


@pytest.fixture(scope="module")
def world():
    return ex.world()


def test_careful_job_uses_one_version_and_replaces_the_day(world):
    client, con, v1, _ = world
    for _ in range(2):
        r = score_day(con, client, ex.D2)
    assert r["versions"] == [v1]
    assert con.execute("select count(*) from predictions where score_date = ?", [ex.D2]).fetchone()[0] == 5_000


def test_missing_snapshot_is_refused(world):
    client, con, *_ = world
    with pytest.raises(StaleFeatures):
        score_day(con, client, ex.D4)


def test_naive_job_mixes_versions_on_promotion():
    t = ex.promotion_mid_run().set_index("job")
    assert "v2" not in t.iloc[0, 0] and "v2" in t.iloc[1, 0]


def test_run_entry_point_backfills_and_fails_on_missing_day(tmp_path):
    root, wh = str(tmp_path), str(tmp_path / "wh.duckdb")
    client = registry.setup(root)
    v1, _ = registry.two_versions(client)
    con = connect(wh)
    load_days(con, date(2025, 3, 1), 2)
    con.close()
    assert main(["--from", "2025-03-01", "--to", "2025-03-02", "--warehouse", wh, "--mlflow-root", root,
                 "--version", v1]) == 0
    assert main(["--date", "2025-03-05", "--warehouse", wh, "--mlflow-root", root]) == 2
