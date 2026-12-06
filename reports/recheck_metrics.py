"""Recompute the headline evaluation numbers and save them to recheck_metrics.json.

Run from the repo root after notebook 02 has written data/features.parquet:

    uv run python reports/recheck_metrics.py

It uses notebook 03's temporal split (first 70% of TransactionDT for training,
the rest for testing) and the release pipeline's own code: the feature list
(`feature_columns`, which leaves out Louvain community ids), the fit step
(`_fit`: merchant-risk encoding fit on training rows, then XGBoost), and the
threshold rule from `sentrynet-train` (fit on the first 80% of the training
rows by time, pick the threshold by cost on the last 20%, apply it to the
model fit on all training rows). The test window is never used to pick a
threshold, except in the `test_picked_threshold` entries, which show the old
method for reference.

It also records what notebook 03 does not print: ROC-AUC, the operating point,
the 9-feature baseline, the graph ablation, feature importance, entity counts,
and SMOTE on the current feature set.

Graph statistics here come from notebook 02's graph of all transactions, so a
training row's graph stats can count later transactions. The release pipeline
builds its graph from training rows only (`sentrynet-features fit`).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score

from sentrynet.config import DATA_DIR
from sentrynet.data.split import temporal_split
from sentrynet.features.recency import time_since_last
from sentrynet.modeling.evaluate import pr_auc, precision_recall_at_threshold, select_threshold_by_cost
from sentrynet.pipeline import COST_FN, COST_FP, _fit, feature_columns

FEATURES_PATH = DATA_DIR / "features.parquet"
OUT_PATH = Path(__file__).with_name("recheck_metrics.json")
GRAPH_PREFIXES = ("device_fingerprint_", "card_entity_id_")
# Notebook 03's first model, before the Vesta columns were added (commit fb14035).
BASELINE_9 = [
    "TransactionAmt", "dist1", "dist2", "velocity_1h", "time_since_last", "addr_changed",
    "merchant_risk", "device_fingerprint_degree", "card_entity_id_degree",
]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _with_risk(encoder, df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(merchant_risk=encoder.transform(df))


def _pipeline_threshold(train_df: pd.DataFrame, cols: list[str]) -> float:
    """sentrynet-train's rule: fit on the first 80% of training rows by time, pick by cost on the last 20%."""
    fit_part, val_part = temporal_split(train_df, time_col="TransactionDT", train_frac=0.8)
    encoder, model = _fit(fit_part, cols)
    scores = model.predict_proba(_with_risk(encoder, val_part)[cols])[:, 1]
    threshold, _ = select_threshold_by_cost(val_part["isFraud"], scores, cost_fp=COST_FP, cost_fn=COST_FN)
    return float(threshold)


def _operating_point(test_df: pd.DataFrame, scores: np.ndarray, threshold: float) -> dict:
    y = test_df["isFraud"].to_numpy()
    flagged = scores >= threshold
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    precision, recall = precision_recall_at_threshold(y, scores, threshold)
    amounts = test_df["TransactionAmt"].to_numpy()
    return {
        "threshold": round(threshold, 2),
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "flag_rate": round(float(flagged.mean()), 4),
        "fraud_dollars_caught_share": round(float(amounts[flagged & (y == 1)].sum() / amounts[y == 1].sum()), 4),
        "false_positives": fp,
        "false_negatives": fn,
        "cost": fp * COST_FP + fn * COST_FN,
    }


def _evaluate(train_df: pd.DataFrame, test_df: pd.DataFrame, cols: list[str]) -> tuple[dict, np.ndarray, object]:
    encoder, model = _fit(train_df, cols)
    scores = model.predict_proba(_with_risk(encoder, test_df)[cols])[:, 1]
    y = test_df["isFraud"]
    result = {
        "n_features": len(cols),
        "pr_auc": round(pr_auc(y, scores), 4),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
    }
    result["pr_auc_over_base_rate"] = round(result["pr_auc"] / float(y.mean()), 2)
    return result, scores, model


def main() -> None:
    if not FEATURES_PATH.exists():
        sys.exit(f"{FEATURES_PATH} not found. Run notebooks/02_feature_engineering.ipynb first.")
    df = pd.read_parquet(FEATURES_PATH)

    # A features file built before the stable sort (commit f36ea85) differs on tied rows.
    current_tsl = time_since_last(df, "card_entity_id", "TransactionDT")
    stale = ~((current_tsl == df["time_since_last"]) | (current_tsl.isna() & df["time_since_last"].isna()))
    if stale.any():
        sys.exit(f"{int(stale.sum())} rows of time_since_last differ from the current code. Rerun notebook 02.")

    train_df, test_df = temporal_split(df, time_col="TransactionDT")
    y_test = test_df["isFraud"]
    cols = feature_columns(df.columns)
    graph_cols = [c for c in cols if c.startswith(GRAPH_PREFIXES)]
    no_graph_cols = [c for c in cols if c not in graph_cols]

    out: dict = {
        "generated": date.today().isoformat(),
        "code_commit": _git("rev-parse", "--short", "HEAD"),
        "src_changed_since_commit": bool(_git("status", "--porcelain", "--", "src")),
        "features_parquet_sha256": _sha256(FEATURES_PATH),
        "versions": {"pandas": pd.__version__, "numpy": np.__version__,
                     "xgboost": xgb.__version__, "scikit-learn": sklearn.__version__},
        "cost_model": {"false_positive": COST_FP, "false_negative": COST_FN, "assumed": True},
    }
    out["data"] = {
        "rows": len(df),
        "feature_table_columns": df.shape[1],
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "test_fraud_rate": round(float(y_test.mean()), 4),
        "test_frauds": int(y_test.sum()),
        "test_fraud_dollars": round(float(test_df.loc[y_test == 1, "TransactionAmt"].sum()), 2),
        "cost_flagging_nothing": int(y_test.sum()) * COST_FN,
    }
    out["entities"] = {
        "card_entities": int(df["card_entity_id"].nunique()),
        "device_fingerprints_after_cap": int(df["device_fingerprint"].nunique()),
        "share_with_device_fingerprint": round(float(df["device_fingerprint"].notna().mean()), 4),
        "addr_changed_true_rows": int(df["addr_changed"].sum()),
    }
    out["features"] = {
        "model_features": len(cols),
        "graph_features": graph_cols,
        "community_id_columns_in_table": [c for c in df.columns if c.endswith("_community_id")],
    }

    baseline, baseline_scores, _ = _evaluate(train_df, test_df, BASELINE_9)
    baseline["pipeline_threshold"] = _operating_point(test_df, baseline_scores, _pipeline_threshold(train_df, BASELINE_9))
    test_t, _ = select_threshold_by_cost(y_test, baseline_scores, cost_fp=COST_FP, cost_fn=COST_FN)
    baseline["test_picked_threshold"] = _operating_point(test_df, baseline_scores, float(test_t))
    out["baseline_9_features"] = baseline
    print("baseline:", {k: baseline[k] for k in ("pr_auc", "roc_auc")}, flush=True)

    model_result, scores, model = _evaluate(train_df, test_df, cols)
    model_result["pipeline_threshold"] = _operating_point(test_df, scores, _pipeline_threshold(train_df, cols))
    test_t, _ = select_threshold_by_cost(y_test, scores, cost_fp=COST_FP, cost_fn=COST_FN)
    model_result["test_picked_threshold"] = _operating_point(test_df, scores, float(test_t))
    model_result["threshold_0.5"] = _operating_point(test_df, scores, 0.5)
    importance = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    model_result["top_features"] = list(importance.index[:5])
    model_result["graph_feature_importance_rank"] = {c: int(importance.index.get_loc(c)) + 1 for c in graph_cols}
    out["model"] = model_result
    print("model:", {k: model_result[k] for k in ("pr_auc", "roc_auc")}, model_result["pipeline_threshold"], flush=True)

    out["graph_ablation"] = {
        "with_graph": {k: model_result[k] for k in ("n_features", "pr_auc", "roc_auc")},
        "without_graph": _evaluate(train_df, test_df, no_graph_cols)[0],
    }
    print("ablation:", out["graph_ablation"], flush=True)

    # Notebook 03's SMOTE comparison, on the current feature set.
    encoder, _ = _fit(train_df, cols)
    X_train = _with_risk(encoder, train_df)[cols].fillna(-999)
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_train, train_df["isFraud"])
    smote_model = xgb.XGBClassifier(eval_metric="aucpr", random_state=42).fit(X_res, y_res)
    smote_scores = smote_model.predict_proba(_with_risk(encoder, test_df)[cols].fillna(-999))[:, 1]
    out["smote_comparison"] = {"smote_pr_auc": round(pr_auc(y_test, smote_scores), 4),
                               "class_weighting_pr_auc": model_result["pr_auc"]}
    print("smote:", out["smote_comparison"], flush=True)

    # How much the numbers move when only tie order changes: time_since_last as the
    # code computed it before the stable sort (pandas' default sort, not stable).
    old_order = df.sort_values("TransactionDT")
    old_tsl = old_order.groupby("card_entity_id")["TransactionDT"].diff().reindex(df.index)
    changed = ~((old_tsl == df["time_since_last"]) | (old_tsl.isna() & df["time_since_last"].isna()))
    sensitivity = {
        "rows_tied_on_card_and_time": int(df.duplicated(["card_entity_id", "TransactionDT"], keep=False).sum()),
        "time_since_last_rows_changed": int(changed.sum()),
    }
    if changed.any():
        old_train, old_test = temporal_split(df.assign(time_since_last=old_tsl), time_col="TransactionDT")
        old_result, old_scores, _ = _evaluate(old_train, old_test, cols)
        old_result["pipeline_threshold"] = _operating_point(old_test, old_scores, _pipeline_threshold(old_train, cols))
        t_old, _ = select_threshold_by_cost(old_test["isFraud"], old_scores, cost_fp=COST_FP, cost_fn=COST_FN)
        old_result["test_picked_threshold"] = _operating_point(old_test, old_scores, float(t_old))
        sensitivity["model_with_old_tie_order"] = old_result
    out["sensitivity_to_tie_order"] = sensitivity
    print("sensitivity:", {k: v for k, v in sensitivity.items() if k != "model_with_old_tie_order"}, flush=True)

    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
