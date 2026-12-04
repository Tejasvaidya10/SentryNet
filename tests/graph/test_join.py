import pandas as pd

from sentrynet.graph.build import build_bipartite_graph
from sentrynet.graph.features import extract_entity_features
from sentrynet.graph.join import transaction_entity_features


def test_transaction_entity_features_joins_stats_by_membership():
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3],
            "device": ["d1", "d1", "d2"],
        }
    )
    g = build_bipartite_graph(df, transaction_id_col="TransactionID", entity_cols=("device",))
    entity_features = extract_entity_features(g)

    result = transaction_entity_features(df, entity_cols=("device",), entity_features=entity_features)

    assert result["device_degree"].tolist() == [2, 2, 1]
    assert list(result.index) == list(df.index)


def test_unseen_entity_gets_the_fallback_and_missing_stays_missing():
    import numpy as np

    df = pd.DataFrame({"TransactionID": [1, 2], "device": ["d1", "d1"]})
    g = build_bipartite_graph(df, transaction_id_col="TransactionID", entity_cols=("device",))
    entity_features = extract_entity_features(g).drop(columns=["community_id"])
    new = pd.DataFrame({"TransactionID": [3, 4, 5], "device": ["d1", "d9", np.nan]})
    fallback = {"degree": 0, "component_size": 1, "clustering_coeff": 0.0}

    result = transaction_entity_features(new, ("device",), entity_features, fallback=fallback)

    assert list(result.columns) == ["device_degree", "device_component_size", "device_clustering_coeff"]
    assert result.iloc[0].tolist() == [2, 3, 0.0]
    assert result.iloc[1].tolist() == [0, 1, 0.0]
    assert result.iloc[2].isna().all()


def test_without_fallback_unseen_entity_stays_missing():
    df = pd.DataFrame({"TransactionID": [1], "device": ["d1"]})
    g = build_bipartite_graph(df, transaction_id_col="TransactionID", entity_cols=("device",))
    entity_features = extract_entity_features(g)
    result = transaction_entity_features(pd.DataFrame({"device": ["d9"]}), ("device",), entity_features)
    assert result.isna().all(axis=None)
