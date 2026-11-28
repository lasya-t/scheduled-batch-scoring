"""Two churn models in an MLflow model registry, with a 'champion' alias pointing at the one in use."""
from __future__ import annotations

import os
import tempfile
import warnings
from datetime import date

import mlflow
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from batchscore.warehouse import FEATURES, snapshot

NAME = "churn"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def setup(root: str | None = None) -> MlflowClient:
    root = root or tempfile.mkdtemp(prefix="mlflow_")
    mlflow.set_tracking_uri(f"sqlite:///{root}/mlflow.db")
    mlflow.set_experiment("churn")
    return MlflowClient()


def register(model, name: str = NAME, **tags) -> str:
    train, test = snapshot(date(2025, 1, 1), 20_000), snapshot(date(2025, 1, 2), 5_000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(train[FEATURES], train.churned_next_30d)
        auc = roc_auc_score(test.churned_next_30d, model.predict_proba(test[FEATURES])[:, 1])
        with mlflow.start_run():
            mlflow.log_metric("test_auc", auc)
            # MLflow 3 saves sklearn models with skops, which refuses types it can't check; this one is our own
            mlflow.sklearn.log_model(model, name="model", registered_model_name=name,
                                     input_example=train[FEATURES].head(2),
                                     skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
    client = MlflowClient()
    v = str(max(client.search_model_versions(f"name='{name}'"), key=lambda m: int(m.version)).version)
    for k, val in {**tags, "test_auc": f"{auc:.4f}"}.items():
        client.set_model_version_tag(name, v, k, str(val))
    return v


def two_versions(client: MlflowClient) -> tuple[str, str]:
    v1 = register(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), kind="logistic regression")
    v2 = register(HistGradientBoostingClassifier(max_depth=3, random_state=0), kind="gradient boosting")
    client.set_registered_model_alias(NAME, "champion", v1)
    return v1, v2


def champion(client: MlflowClient) -> str:
    return str(client.get_model_version_by_alias(NAME, "champion").version)


def load(version: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mlflow.sklearn.load_model(f"models:/{NAME}/{version}")
