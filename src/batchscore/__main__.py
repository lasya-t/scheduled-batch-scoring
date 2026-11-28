"""python -m batchscore   (runs the experiments; MLflow and DuckDB live in temp folders)"""
import pandas as pd

from batchscore import experiments as ex

pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)


def main() -> None:
    print("== champion promoted while the job is running\n" + ex.promotion_mid_run().to_string(index=False))
    print("\n== the same day run twice\n" + ex.reruns().to_string(index=False))
    print("\n== the day's feature snapshot never arrived\n" + ex.missing_snapshot().to_string(index=False))
    print("\n== backfilling a past day\n" + ex.backfill().to_string(index=False))


if __name__ == "__main__":
    main()
