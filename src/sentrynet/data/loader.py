from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "isFraud",
    "ProductCD",
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "D1",
}


def validate_schema(df: pd.DataFrame, *, require_label: bool = True) -> None:
    required = REQUIRED_COLUMNS if require_label else REQUIRED_COLUMNS - {"isFraud"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def load_transactions(
    transaction_path: str | Path,
    identity_path: str | Path | None = None,
    *,
    require_label: bool = True,
) -> pd.DataFrame:
    """Load transactions (and identity, joined by TransactionID).

    require_label=False is for ModelGuard's holdout, which arrives without isFraud.
    """
    df = pd.read_csv(transaction_path)
    if identity_path is not None:
        identity_df = pd.read_csv(identity_path)
        df = df.merge(identity_df, on="TransactionID", how="left")
    validate_schema(df, require_label=require_label)
    return df
