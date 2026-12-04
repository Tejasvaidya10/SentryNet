import pandas as pd
import pytest

from sentrynet.data.loader import validate_schema, REQUIRED_COLUMNS


def test_validate_schema_raises_on_missing_columns():
    df = pd.DataFrame({"TransactionID": [1, 2]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_schema(df)


def test_validate_schema_passes_with_all_columns():
    df = pd.DataFrame({col: [0] for col in REQUIRED_COLUMNS})
    validate_schema(df)  # should not raise


def _write_transactions(path, with_label):
    row = {c: 1 for c in REQUIRED_COLUMNS}
    if not with_label:
        del row["isFraud"]
    pd.DataFrame([row]).to_csv(path, index=False)
    return path


def test_load_transactions_without_label_when_not_required(tmp_path):
    from sentrynet.data.loader import load_transactions

    df = load_transactions(_write_transactions(tmp_path / "t.csv", with_label=False), require_label=False)
    assert "isFraud" not in df.columns and len(df) == 1


def test_load_transactions_requires_label_by_default(tmp_path):
    from sentrynet.data.loader import load_transactions

    with pytest.raises(ValueError, match="isFraud"):
        load_transactions(_write_transactions(tmp_path / "t.csv", with_label=False))
