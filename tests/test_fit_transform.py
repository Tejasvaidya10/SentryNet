"""`sentrynet-features fit|transform`: the fit/transform contract ModelGuard 0.3 runs.

The fixture builds a small synthetic IEEE-CIS-shaped dataset and splits it the
way ModelGuard does: training rows at or before the 0.7 time quantile (labels
included), holdout rows after it (no isFraud), and the early holdout at or
before the holdout's median time.
"""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentrynet.pipeline import build_features, fit_features, transform_features

N = 3000


@dataclass(frozen=True)
class Raw:
    train: Path
    holdout: Path
    early: Path
    state: Path
    unseen_cards: frozenset


def _synthetic(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, frozenset]:
    # Many ties: 3000 events over 600 distinct minutes.
    dt = np.sort(rng.integers(0, 600, N)) * 60 + 86_400
    card1 = rng.integers(1000, 1150, N)
    # In the last 30% of rows, a fifth of the cards are new ones, never seen in training.
    late = np.arange(N) >= int(N * 0.7)
    new = late & (rng.random(N) < 0.2)
    card1[new] = rng.integers(9000, 9050, new.sum())

    def with_nan(values, share):
        out = values.astype(float)
        out[rng.random(N) < share] = np.nan
        return out

    tx = pd.DataFrame({
        "TransactionID": np.arange(1, N + 1),
        "isFraud": (rng.random(N) < 0.1).astype(int),
        "TransactionDT": dt,
        "TransactionAmt": np.round(rng.gamma(2.0, 40.0, N), 2),
        "ProductCD": rng.choice(["W", "C", "R"], N),
        "card1": card1,
        "card2": with_nan(rng.choice([111, 222, 333], N), 0.05),
        "card3": with_nan(rng.choice([150, 185], N), 0.05),
        "card5": with_nan(rng.choice([226, 102], N), 0.05),
        "card6": rng.choice(["debit", "credit"], N),
        "addr1": with_nan(rng.choice([100, 200, 300], N), 0.1),
        "addr2": with_nan(rng.choice([87, 60], N), 0.1),
        "dist1": with_nan(rng.integers(0, 50, N), 0.5),
        "D1": with_nan(rng.integers(0, 3, N), 0.05),
        "C1": rng.integers(0, 5, N),
        "V1": with_nan(rng.integers(0, 2, N), 0.3),
    })
    # One busy card: identical card/address fields and D1 = 0 make one card entity, with
    # many same-second ties, so tied rows' order matters to its backward-looking features.
    busy = rng.random(N) < 0.15
    tx.loc[busy, ["card1", "card2", "card3", "card5", "addr1", "addr2", "D1"]] = [1000, 111, 150, 226, 100, 87, 0]
    tx.loc[busy, "TransactionDT"] = 86_400 + rng.integers(0, 40, busy.sum()) * 900
    tx = tx.sort_values("TransactionDT", kind="mergesort", ignore_index=True)
    tx["TransactionID"] = np.arange(1, N + 1)
    # Most transactions have identity rows. One device/browser pair is common enough
    # (> 1000 training rows) to be capped, though the holdout alone has fewer than 1000.
    has_id = rng.random(N) < 0.85
    ids = tx.loc[has_id, ["TransactionID"]].copy()
    common = rng.random(len(ids)) < 0.75
    ids["DeviceInfo"] = np.where(common, "Windows", rng.choice(["SM-G9", "iOS Device", "MacOS", None], len(ids)))
    ids["id_31"] = np.where(common, "chrome 63.0", rng.choice(["safari", "edge 16.0", None], len(ids)))
    return tx, ids, frozenset(card1[new].tolist())


def _write(directory: Path, tx: pd.DataFrame, ids: pd.DataFrame) -> Path:
    directory.mkdir(parents=True)
    tx.to_csv(directory / "train_transaction.csv", index=False)
    ids[ids["TransactionID"].isin(tx["TransactionID"])].to_csv(directory / "train_identity.csv", index=False)
    return directory


@pytest.fixture(scope="module")
def raw(tmp_path_factory) -> Raw:
    root = tmp_path_factory.mktemp("raw")
    tx, ids, unseen = _synthetic(np.random.default_rng(0))
    cutoff = tx["TransactionDT"].quantile(0.7)
    train, holdout = tx[tx["TransactionDT"] <= cutoff], tx[tx["TransactionDT"] > cutoff].drop(columns="isFraud")
    early = holdout[holdout["TransactionDT"] <= holdout["TransactionDT"].quantile(0.5)]
    state = root / "state"
    state.mkdir()
    r = Raw(_write(root / "train", train, ids), _write(root / "holdout", holdout, ids),
            _write(root / "early", early, ids), state, unseen)
    fit_features(r.train, r.state)
    return r


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        h.update(str(p.relative_to(path)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def test_fixture_has_ties_and_unseen_cards(raw):
    holdout = pd.read_csv(raw.holdout / "train_transaction.csv")
    busy = holdout[holdout["card1"] == 1000]
    assert busy.duplicated("TransactionDT").sum() > 20  # same-card rows tied on time
    assert holdout["card1"].isin(raw.unseen_cards).any()
    early = pd.read_csv(raw.early / "train_transaction.csv")
    assert 0 < len(early) < len(holdout)


def test_transform_is_past_only(raw):
    early = transform_features(raw.early, raw.state).set_index("TransactionID")
    full = transform_features(raw.holdout, raw.state).set_index("TransactionID")
    # By value, as ModelGuard compares: a column may be int early and float in full.
    pd.testing.assert_frame_equal(early, full.loc[early.index], check_exact=True, check_dtype=False)


def test_transform_does_not_write_state(raw):
    before = _digest(raw.state)
    modes = {p: p.stat().st_mode for p in [raw.state, *raw.state.rglob("*")]}
    for p in modes:  # read-only, as ModelGuard leaves it
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    try:
        transform_features(raw.holdout, raw.state)
    finally:
        for p, mode in modes.items():
            p.chmod(mode)
    assert _digest(raw.state) == before


def test_state_files(raw):
    assert sorted(p.name for p in raw.state.iterdir()) == [
        "entity_features.parquet", "high_frequency_fingerprints.json", "history.parquet"]
    history = pd.read_parquet(raw.state / "history.parquet")
    assert list(history.columns) == ["card_entity_id", "TransactionDT", "addr1", "addr2"]
    assert len(history) == len(pd.read_csv(raw.train / "train_transaction.csv"))


def test_no_community_id_anywhere(raw):
    fitted = fit_features(raw.train, raw.state)
    transformed = transform_features(raw.holdout, raw.state)
    for frame in (fitted, transformed):
        assert not [c for c in frame.columns if c.endswith("_community_id")]
    assert "community_id" not in pd.read_parquet(raw.state / "entity_features.parquet").columns


def test_unseen_entity_gets_scoring_fallback(raw):
    out = transform_features(raw.holdout, raw.state)
    unseen = out[out["card1"].isin(raw.unseen_cards)]
    assert len(unseen) > 0
    assert (unseen["card_entity_id_degree"] == 0).all()
    assert (unseen["card_entity_id_component_size"] == 1).all()
    assert (unseen["card_entity_id_clustering_coeff"] == 0.0).all()


def test_rows_without_a_fingerprint_stay_missing(raw):
    out = transform_features(raw.holdout, raw.state)
    no_signal = out["device_fingerprint"].isna()
    assert no_signal.any()
    assert out.loc[no_signal, "device_fingerprint_degree"].isna().all()


def test_fitted_fingerprint_set_is_applied(raw):
    import json

    capped = json.loads((raw.state / "high_frequency_fingerprints.json").read_text())
    assert capped == ["device:windows|browser:chrome_63_0"]
    out = transform_features(raw.holdout, raw.state)
    fingerprints = out["DeviceInfo"].eq("Windows") & out["id_31"].eq("chrome 63.0")
    assert 0 < fingerprints.sum() < 1000  # too few to be capped by counting the holdout
    assert out.loc[fingerprints, "device_fingerprint"].isna().all()


def test_transform_output_has_no_label_and_keeps_segment(raw):
    out = transform_features(raw.holdout, raw.state)
    assert "isFraud" not in out.columns
    assert "card6" in out.columns
    assert len(out) == len(pd.read_csv(raw.holdout / "train_transaction.csv"))


def test_fit_matches_one_pass_features_on_training_rows(raw, tmp_path):
    fitted = fit_features(raw.train, tmp_path)
    reference = build_features(raw.train)
    reference = reference.drop(columns=[c for c in reference.columns if c.endswith("_community_id")])
    pd.testing.assert_frame_equal(fitted, reference, check_exact=True)


def test_features_entry_point_writes_both(raw, tmp_path, monkeypatch):
    import sys

    from sentrynet.pipeline import features

    state = tmp_path / "state"
    state.mkdir()
    for action, raw_dir in (("fit", raw.train), ("transform", raw.holdout)):
        out = tmp_path / f"{action}.parquet"
        monkeypatch.setenv("MODELGUARD_RAW_DIR", str(raw_dir))
        monkeypatch.setenv("MODELGUARD_FEATURE_STATE_DIR", str(state))
        monkeypatch.setenv("MODELGUARD_FEATURES_PATH", str(out))
        monkeypatch.setattr(sys, "argv", ["sentrynet-features", action])
        features()
        assert ("isFraud" in pd.read_parquet(out).columns) is (action == "fit")
    assert os.listdir(state)
