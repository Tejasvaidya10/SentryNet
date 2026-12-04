from sentrynet.graph.features import LOUVAIN_SEED
from sentrynet.modeling.train import XGB_RANDOM_STATE
from sentrynet.pipeline import feature_columns, model_metadata


def test_model_metadata_records_threshold_and_seeds():
    meta = model_metadata(0.29371)
    assert meta["decision_threshold"] == 0.2937
    assert meta["threshold_selection"]["method"] == "min_expected_cost"
    assert meta["seeds"] == {"louvain": LOUVAIN_SEED, "xgboost_random_state": XGB_RANDOM_STATE}


def test_feature_columns_leave_out_community_ids():
    # Community ids are arbitrary labels (their values depend on the order
    # Louvain visits nodes, and communities first seen later get new ones),
    # so the model must not treat them as numbers.
    columns = [
        "TransactionAmt", "V1", "C1", "D1",
        "card_entity_id_degree", "card_entity_id_component_size",
        "card_entity_id_community_id", "card_entity_id_clustering_coeff",
        "device_fingerprint_degree", "device_fingerprint_component_size",
        "device_fingerprint_community_id", "device_fingerprint_clustering_coeff",
    ]
    selected = feature_columns(columns)
    assert not [c for c in selected if c.endswith("_community_id")]
    for kept in ("degree", "component_size", "clustering_coeff"):
        assert f"card_entity_id_{kept}" in selected
        assert f"device_fingerprint_{kept}" in selected


def test_features_rejects_an_unknown_action(monkeypatch, capsys):
    import sys

    import pytest

    from sentrynet.pipeline import features

    monkeypatch.setattr(sys, "argv", ["sentrynet-features", "refit"])
    with pytest.raises(SystemExit) as exit_info:
        features()
    assert exit_info.value.code not in (0, None)
    assert "usage" in str(exit_info.value.code) + capsys.readouterr().err
