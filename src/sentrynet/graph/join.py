import pandas as pd


def transaction_entity_features(
    df: pd.DataFrame,
    entity_cols: tuple[str, ...],
    entity_features: pd.DataFrame,
    fallback: dict | None = None,
) -> pd.DataFrame:
    """Each transaction's entity stats, looked up by entity.

    With `fallback`, an entity value that isn't in the table (a new entity)
    gets the fallback stats; a missing entity value (no signal) stays missing.
    """
    stat_cols = [c for c in entity_features.columns if c != "entity_key"]
    lookup = {
        row.entity_key: {stat: getattr(row, stat) for stat in stat_cols}
        for row in entity_features.itertuples(index=False)
    }
    unseen = fallback if fallback is not None else {}

    result = pd.DataFrame(index=df.index)
    for col in entity_cols:
        values = df[col]
        keys = list(zip(["entity"] * len(df), [col] * len(df), values))
        known = [lookup.get(k, unseen if pd.notna(v) else {}) for k, v in zip(keys, values)]
        for stat in stat_cols:
            result[f"{col}_{stat}"] = [stats.get(stat) for stats in known]
    return result
