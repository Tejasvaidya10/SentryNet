from sentrynet.graph.features import LOUVAIN_SEED
from sentrynet.modeling.train import XGB_RANDOM_STATE
from sentrynet.pipeline import model_metadata


def test_model_metadata_records_threshold_and_seeds():
    meta = model_metadata(0.29371)
    assert meta["decision_threshold"] == 0.2937
    assert meta["threshold_selection"]["method"] == "min_expected_cost"
    assert meta["seeds"] == {"louvain": LOUVAIN_SEED, "xgboost_random_state": XGB_RANDOM_STATE}
