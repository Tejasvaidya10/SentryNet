"""Entry points for ModelGuard's release pipeline: fetch, build features (fit, transform), train.

ModelGuard runs these with paths it chooses (MODELGUARD_* environment
variables), splits the raw data by time itself, and computes every gated
metric itself. `features fit` sees only the training period and saves what it
learned; `features transform` builds holdout features (no labels) from that
state and each row's own past. The train step never sees the holdout: it
picks its decision threshold on its own training data and logs it with the model.
"""

from __future__ import annotations

import json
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
    high_frequency_values,
)
from sentrynet.graph.join import transaction_entity_features
from sentrynet.modeling.evaluate import select_threshold_by_cost
from sentrynet.modeling.scoring import DEFAULT_ENTITY_FEATURE_FALLBACK
from sentrynet.modeling.train import XGB_RANDOM_STATE, train_model

COMPETITION = "ieee-fraud-detection"
RAW_FILES = ("train_transaction.csv", "train_identity.csv")
COST_FP, COST_FN = 5.0, 100.0

ENTITY_COLS = ("device_fingerprint", "card_entity_id")
HISTORY_COLS = ["card_entity_id", "TransactionDT", "addr1", "addr2"]
# A new entity in the holdout is scored the way SentryNet's scoring path scores one.
# Community ids are labels, not quantities, so they are left out (see feature_columns).
UNSEEN_ENTITY = {k: v for k, v in DEFAULT_ENTITY_FEATURE_FALLBACK.items() if k != "community_id"}
ENTITY_STATE = "entity_features.parquet"
FINGERPRINT_STATE = "high_frequency_fingerprints.json"
HISTORY_STATE = "history.parquet"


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


def _load(raw_dir: Path, *, require_label: bool) -> pd.DataFrame:
    return load_transactions(
        raw_dir / "train_transaction.csv", raw_dir / "train_identity.csv", require_label=require_label
    )


def _backward_features(df: pd.DataFrame) -> pd.DataFrame:
    """Velocity, time since last and address change: each row looks only at earlier rows of its card."""
    return pd.DataFrame({
        "velocity_1h": transaction_velocity(df, "card_entity_id", "TransactionDT", 3600),
        "time_since_last": time_since_last(df, "card_entity_id", "TransactionDT"),
        "addr_changed": addr_change_flag(df, "card_entity_id", "TransactionDT"),
    }, index=df.index)


def fit_features(raw_dir: Path, state_dir: Path) -> pd.DataFrame:
    """build_features on the training period, saving what transform needs into state_dir.

    The graph and the high-frequency fingerprint set come from training rows
    only. Community ids are left out of the entity table, so no output has them.
    """
    df = _load(raw_dir, require_label=True)
    df["card_entity_id"] = build_card_entity_ids(df)
    df = df.join(_backward_features(df))

    fingerprints = build_device_fingerprints(df)
    high_frequency = high_frequency_values(fingerprints)
    df["device_fingerprint"] = cap_high_frequency_entities(fingerprints, high_frequency=high_frequency)
    g = build_bipartite_graph(df, transaction_id_col="TransactionID", entity_cols=ENTITY_COLS)
    entity_features = extract_entity_features(g).drop(columns=["community_id"])
    graph_features = transaction_entity_features(df, entity_cols=ENTITY_COLS, entity_features=entity_features)

    state_dir = Path(state_dir)
    entity_type, entity_value = zip(*((key[1], key[2]) for key in entity_features["entity_key"])) or ((), ())
    entity_features.drop(columns=["entity_key"]).assign(
        entity_type=list(entity_type), entity_value=list(entity_value)
    ).to_parquet(state_dir / ENTITY_STATE, index=False)
    (state_dir / FINGERPRINT_STATE).write_text(json.dumps(sorted(high_frequency)))
    df[HISTORY_COLS].to_parquet(state_dir / HISTORY_STATE, index=False)
    return pd.concat([df, graph_features], axis=1)


def _entity_table(state_dir: Path) -> pd.DataFrame:
    table = pd.read_parquet(state_dir / ENTITY_STATE)
    keys = list(zip(["entity"] * len(table), table["entity_type"], table["entity_value"]))
    stats = table.drop(columns=["entity_type", "entity_value"])
    return pd.concat([pd.DataFrame({"entity_key": keys}), stats], axis=1)


def transform_features(raw_dir: Path, state_dir: Path) -> pd.DataFrame:
    """Holdout features from the fitted state and each row's own past; never refits, never writes state."""
    state_dir = Path(state_dir)
    df = _load(raw_dir, require_label=False)
    df["card_entity_id"] = build_card_entity_ids(df)

    # Backward-looking features over the training history then these rows, kept for these rows.
    history = pd.read_parquet(state_dir / HISTORY_STATE)
    combined = pd.concat([history, df[HISTORY_COLS]], ignore_index=True)
    backward = _backward_features(combined).iloc[len(history):]
    df = df.join(backward.set_axis(df.index))

    high_frequency = set(json.loads((state_dir / FINGERPRINT_STATE).read_text()))
    df["device_fingerprint"] = cap_high_frequency_entities(build_device_fingerprints(df), high_frequency=high_frequency)
    graph_features = transaction_entity_features(
        df, entity_cols=ENTITY_COLS, entity_features=_entity_table(state_dir), fallback=UNSEEN_ENTITY
    )
    return pd.concat([df, graph_features], axis=1)


def features() -> None:
    """`sentrynet-features fit|transform`, with ModelGuard's paths."""
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action not in ("fit", "transform"):
        sys.exit(f"usage: sentrynet-features fit|transform (got {action!r})")
    raw_dir = Path(os.environ["MODELGUARD_RAW_DIR"])
    state_dir = Path(os.environ["MODELGUARD_FEATURE_STATE_DIR"])
    build = fit_features if action == "fit" else transform_features
    build(raw_dir, state_dir).to_parquet(os.environ["MODELGUARD_FEATURES_PATH"], index=False)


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
        + raw_numeric_cols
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
