import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from sentrynet.graph.build import build_bipartite_graph
from sentrynet.graph.features import extract_entity_features

SRC = Path(__file__).resolve().parents[2] / "src"

# A ring of entities: device i and card i share a transaction, card i and
# device i+1 share another. Every entity has two neighbours of equal weight,
# so Louvain's choice between them depends on neighbour order.
_RING_SCRIPT = """
import json
import pandas as pd
from sentrynet.graph.build import build_bipartite_graph
from sentrynet.graph.features import extract_entity_features

n = 40
devices, cards = [], []
for i in range(n):
    devices += [f"d{i}", f"d{(i + 1) % n}"]
    cards += [f"c{i}", f"c{i}"]
df = pd.DataFrame({"TransactionID": range(2 * n), "device": devices, "card": cards})
g = build_bipartite_graph(df, transaction_id_col="TransactionID", entity_cols=("device", "card"))
result = extract_entity_features(g)
print(json.dumps([[list(k), int(c)] for k, c in zip(result["entity_key"], result["community_id"])]))
"""


def _ring_communities(hash_seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(SRC)}
    out = subprocess.run([sys.executable, "-c", _RING_SCRIPT], env=env, capture_output=True, text=True, check=True)
    return out.stdout


def test_community_ids_do_not_depend_on_string_hashing():
    # Python randomizes string hashing per process, so set iteration order
    # changes between runs; the features must not.
    outputs = {seed: _ring_communities(seed) for seed in ("0", "1", "2", "3", "4", "5")}
    assert len(set(outputs.values())) == 1, "community ids differ between hash seeds"


def test_extract_entity_features_degree_and_component_size():
    # 3 transactions share device "d1" (degree 3); 1 transaction has its own device "d2".
    df = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4],
            "device": ["d1", "d1", "d1", "d2"],
        }
    )
    g = build_bipartite_graph(df, transaction_id_col="TransactionID", entity_cols=("device",))
    result = extract_entity_features(g)

    d1_key = ("entity", "device", "d1")
    d2_key = ("entity", "device", "d2")

    def row_for(key):
        return result[result["entity_key"] == key].iloc[0]

    assert row_for(d1_key)["degree"] == 3
    assert row_for(d2_key)["degree"] == 1
    # d1's component contains txns 1,2,3 + entity d1 = 4 nodes; d2's component contains txn 4 + entity d2 = 2 nodes.
    assert row_for(d1_key)["component_size"] == 4
    assert row_for(d2_key)["component_size"] == 2


def test_extract_entity_features_handles_graph_with_no_shared_entities():
    # No entity is shared by more than one transaction -> no projected edges, no communities.
    df = pd.DataFrame({"TransactionID": [1, 2], "device": ["d1", "d2"]})
    g = build_bipartite_graph(df, transaction_id_col="TransactionID", entity_cols=("device",))
    result = extract_entity_features(g)
    assert (result["community_id"] == -1).all()
    assert (result["clustering_coeff"] == 0.0).all()
