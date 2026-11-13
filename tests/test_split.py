from fraudgraph.data.split import temporal_split

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def toy_df() -> pd.DataFrame:
    # 2 transactions par pas de temps (1 à 49), dont une non étiquetée
    steps = np.repeat(np.arange(1, 50), 2)
    y = np.tile([1.0, np.nan], 49)
    return pd.DataFrame({"txId": range(len(steps)), "time_step": steps, "y": y})


def test_no_unknown(toy_df):
    steps = np.repeat(np.arange(1, 50), 2)
    y = np.tile([1.0, np.nan], 49)
    return pd.DataFrame({"txId": range(len(steps)), "time_step": steps, "y": y})


def test_no_unknown(toy_df):
    for part in temporal_split(toy_df, val_start=28).values():
        assert part["y"].notna().all()


def test_boundaries(toy_df):
    s = temporal_split(toy_df, train_end=34, val_start=28)
    assert s["train"]["time_step"].between(1, 27).all()
    assert s["val"]["time_step"].between(28, 34).all()
    assert s["test"]["time_step"].between(35, 49).all()


def test_no_overlap_and_nothing_lost(toy_df):
    s = temporal_split(toy_df, val_start=28)
    sets = [set(p["time_step"]) for p in s.values()]
    assert all(a.isdisjoint(b) for i, a in enumerate(sets) for b in sets[i + 1:])
    assert sum(len(p) for p in s.values()) == toy_df["y"].notna().sum()

def test_without_val(toy_df):
    assert set(temporal_split(toy_df)) == {"train", "test"}
