import numpy as np
import pandas as pd
import pytest

from fraudgraph.data.data import FEATURE_COLS
from fraudgraph.features.features import SignedLog1p, select_features
from fraudgraph.models.evaluate import best_threshold, compute_metrics
from fraudgraph.models.registry import MODELS
from fraudgraph.models.train import run_experiment


def test_compute_metrics_hand_example():
    y_true = [1, 1, 0, 0]
    y_score = [0.9, 0.4, 0.6, 0.1]  # au seuil 0.5 : 1 VP, 1 FN, 1 FP, 1 VN
    m = compute_metrics(y_true, y_score, threshold=0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["prevalence"] == pytest.approx(0.5)


def test_best_threshold_separable():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.7, 0.8]
    t = best_threshold(y_true, y_score)
    assert compute_metrics(y_true, y_score, t)["f1"] == 1.0


def test_signed_log1p_keeps_sign_and_order():
    x = np.array([[-10.0], [-1.0], [0.0], [1.0], [100.0]])
    out = SignedLog1p().fit_transform(x).ravel()
    assert np.all(np.diff(out) > 0)
    assert out[2] == 0 and np.all(np.sign(out) == np.sign(x.ravel()))


def test_select_features():
    assert len(select_features("local")) == 93
    assert select_features("all") == FEATURE_COLS
    with pytest.raises(ValueError):
        select_features("graph")


@pytest.fixture
def toy_nodes() -> pd.DataFrame:
    # Données synthétiques : local_0 porte le signal, quelques non étiquetés.
    rng = np.random.default_rng(0)
    n = 49 * 40
    y = (rng.random(n) < 0.2).astype(float)
    X = rng.normal(size=(n, len(FEATURE_COLS))).astype("float32")
    X[:, 0] += 3 * y
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    df.insert(0, "txId", range(n))
    df.insert(1, "time_step", np.repeat(np.arange(1, 50), 40))
    y[::10] = np.nan
    df["y"] = y
    return df


@pytest.mark.parametrize("model", sorted(MODELS))
def test_run_experiment_end_to_end(toy_nodes, model):
    params = {"n_estimators": 20} if model == "rf" else {}
    res = run_experiment(toy_nodes, model, "local", params=params)
    assert res["test"]["f1"] > 0.8  # le signal est facile à trouver
    assert {r["time_step"] for r in res["test_by_timestep"]} == set(range(35, 50))
