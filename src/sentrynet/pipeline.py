"""Entry points for ModelGuard's release pipeline: fetch, build features, train.

ModelGuard runs these with paths it chooses (MODELGUARD_* environment
variables), does the train/holdout split itself, and computes every gated
metric itself. The train step never sees the holdout: it picks its decision
threshold on its own training data and logs it with the model.
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from collections.abc import Iterable
from pathlib import Path

import mlflow
import pandas as pd

from sentrynet.data.loader import load_transactions
from sentrynet.data.split import temporal_split
from sentrynet.features.geo import addr_change_flag
from sentrynet.features.merchant_risk import MerchantRiskEncoder
from sentrynet.features.recency import time_since_last
from sentrynet.features.velocity import transaction_velocity
from sentrynet.graph.build import build_bipartite_graph
from sentrynet.graph.features import LOUVAIN_SEED, extract_entity_features
from sentrynet.graph.fingerprint import (
    build_card_entity_ids,
    build_device_fingerprints,
    cap_high_frequency_entities,
)
from sentrynet.graph.join import transaction_entity_features
from sentrynet.modeling.evaluate import select_threshold_by_cost
from sentrynet.modeling.train import XGB_RANDOM_STATE, train_model

COMPETITION = "ieee-fraud-detection"
RAW_FILES = ("train_transaction.csv", "train_identity.csv")
COST_FP, COST_FN = 5.0, 100.0


def fetch() -> None:
    raw = Path(os.environ["MODELGUARD_RAW_DIR"])
    for name in RAW_FILES:
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", COMPETITION, "-f", name, "-p", str(raw), "-q"],
            check=True,
        )
    for archive in raw.glob("*.zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(raw)
        archive.unlink()
    missing = [name for name in RAW_FILES if not (raw / name).is_file()]
    if missing:
        sys.exit(f"fetch: missing {', '.join(missing)} after download")


def build_features(raw_dir: Path) -> pd.DataFrame:
    """Notebook 02 (cells 3, 5, 7), unchanged."""
    df = load_transactions(raw_dir / "train_transaction.csv", raw_dir / "train_identity.csv")

    df["card_entity_id"] = build_card_entity_ids(df)
    df["velocity_1h"] = transaction_velocity(df, "card_entity_id", "TransactionDT", 3600)
    df["time_since_last"] = time_since_last(df, "card_entity_id", "TransactionDT")
    df["addr_changed"] = addr_change_flag(df, "card_entity_id", "TransactionDT")

    df["device_fingerprint"] = cap_high_frequency_entities(build_device_fingerprints(df))
    g = build_bipartite_graph(
        df, transaction_id_col="TransactionID",
        entity_cols=("device_fingerprint", "card_entity_id"),
    )
    entity_features = extract_entity_features(g)
    graph_features = transaction_entity_features(
        df, entity_cols=("device_fingerprint", "card_entity_id"), entity_features=entity_features
    )
    return pd.concat([df, graph_features], axis=1)


def features() -> None:
    build_features(Path(os.environ["MODELGUARD_RAW_DIR"])).to_parquet(os.environ["MODELGUARD_FEATURES_PATH"])


def feature_columns(columns: Iterable[str]) -> list[str]:
    """Notebook 03 cell 5's feature list, in the same order, minus the community ids.

    A community id is a label, not a quantity: its value depends on the order
    Louvain visits nodes, and communities first seen later get new ones. The
    label-free graph features (degree, component size, clustering) stay.
    """
    columns = list(columns)
    raw_numeric_cols = (
        [c for c in columns if c.startswith("V")]
        + [c for c in columns if c.startswith("C") and c[1:].isdigit()]
        + [c for c in columns if c.startswith("D") and c[1:].isdigit()]
        + ["card1", "card2", "card3", "card5", "addr1", "addr2"]
    )
    graph_stat_cols = [
        c for c in columns
        if (c.startswith("device_fingerprint_") or c.startswith("card_entity_id_"))
        and not c.endswith("_community_id")
    ]
    return (
        ["TransactionAmt", "dist1", "dist2", "velocity_1h", "time_since_last",
         "addr_changed", "merchant_risk"]
        + graph_stat_cols
        # [demo] raw_numeric_cols (V*, C*, D*, card1-5, addr1-2) removed on purpose
        # to show ModelGuard denying a weaker model. Never merge.
    )


class FraudModel(mlflow.pyfunc.PythonModel):
    """Merchant-risk encoding, then XGBoost. Takes the features frame, returns P(fraud)."""

    def __init__(self, encoder: MerchantRiskEncoder, model, columns: list[str]):
        self.encoder = encoder
        self.model = model
        self.columns = columns

    def predict(self, context, model_input, params=None):
        X = model_input.assign(merchant_risk=self.encoder.transform(model_input))
        return self.model.predict_proba(X[self.columns])[:, 1]


def _fit(df: pd.DataFrame, columns: list[str]):
    encoder = MerchantRiskEncoder(category_col="ProductCD").fit(df)
    model = train_model(df.assign(merchant_risk=encoder.transform(df))[columns], df["isFraud"])
    return encoder, model


def model_metadata(threshold: float) -> dict:
    """What ModelGuard reads from the logged model, plus the seeds that make training repeatable."""
    return {
        "decision_threshold": round(float(threshold), 4),
        "threshold_selection": {
            "method": "min_expected_cost", "cost_fp": COST_FP, "cost_fn": COST_FN,
            "selected_on": "last 20% of the training data by TransactionDT",
        },
        "seeds": {"louvain": LOUVAIN_SEED, "xgboost_random_state": XGB_RANDOM_STATE},
    }


def train() -> None:
    df = pd.read_parquet(os.environ["MODELGUARD_TRAIN_PATH"])
    columns = feature_columns(df.columns)

    # Pick the threshold without the holdout: fit on the first 80% (by time)
    # of the training data, choose by cost on the last 20%, then refit on all.
    fit_part, val_part = temporal_split(df, time_col="TransactionDT", train_frac=0.8)
    encoder, model = _fit(fit_part, columns)
    val_scores = model.predict_proba(val_part.assign(merchant_risk=encoder.transform(val_part))[columns])[:, 1]
    threshold, _ = select_threshold_by_cost(val_part["isFraud"], val_scores, cost_fp=COST_FP, cost_fn=COST_FN)
    encoder, model = _fit(df, columns)

    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    with mlflow.start_run():
        # No input_example or signature: either would store data rows with the model.
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=FraudModel(encoder, model, columns),
            metadata=model_metadata(threshold),
            pip_requirements=["mlflow", "xgboost", "pandas", "scikit-learn"],
        )
    Path(os.environ["MODELGUARD_MODEL_URI_FILE"]).write_text(info.model_uri)
