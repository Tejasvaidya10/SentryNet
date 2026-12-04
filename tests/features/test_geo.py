from sentrynet.features.geo import addr_change_flag
import pandas as pd


def test_addr_change_flag_true_only_when_addr_changes():
    df = pd.DataFrame(
        {
            "entity": ["A", "A", "A"],
            "TransactionDT": [0, 100, 200],
            "addr1": [100, 100, 200],
            "addr2": [10, 10, 10],
        }
    )
    result = addr_change_flag(df, entity_col="entity", time_col="TransactionDT")
    assert result.tolist() == [False, False, True]


def test_addr_change_flag_false_for_first_transaction_per_entity():
    df = pd.DataFrame(
        {
            "entity": ["A", "B"],
            "TransactionDT": [0, 0],
            "addr1": [100, 200],
            "addr2": [10, 20],
        }
    )
    result = addr_change_flag(df, entity_col="entity", time_col="TransactionDT")
    assert result.tolist() == [False, False]


def test_addr_change_flag_breaks_ties_by_file_order():
    # Tied timestamps must keep file order, or adding later rows can reorder them.
    import numpy as np

    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "card": "a",
        "t": rng.integers(0, 50, 20_000) * 10,
        "addr1": rng.choice([100.0, 200.0, 300.0], 20_000),
        "addr2": rng.choice([10.0, 20.0, 30.0], 20_000),
    })
    stable = df.sort_values("t", kind="mergesort")
    changed = pd.Series(False, index=stable.index)
    for col in ("addr1", "addr2"):
        prev = stable.groupby("card")[col].shift()
        changed = changed | (prev.notna() & stable[col].notna() & (prev != stable[col]))
    pd.testing.assert_series_equal(addr_change_flag(df, "card", "t"), changed.reindex(df.index), check_names=False)
