"""Registre des modèles : un nom -> une fonction qui construit un estimateur sklearn neuf."""

from collections.abc import Callable

from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from fraudgraph.features.features import SignedLog1p


def logreg(seed: int = 42, **params) -> Pipeline:
    # Log signé contre les queues lourdes, puis re-standardisation (ajustée sur le train seulement).
    return make_pipeline(
        SignedLog1p(),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed, **params),
    )


def random_forest(seed: int = 42, **params) -> RandomForestClassifier:
    # Les arbres sont insensibles à l'échelle : aucun prétraitement.
    defaults = {"n_estimators": 300, "class_weight": "balanced", "n_jobs": -1}
    return RandomForestClassifier(random_state=seed, **(defaults | params))


MODELS: dict[str, Callable[..., ClassifierMixin | Pipeline]] = {
    "logreg": logreg,
    "rf": random_forest,
}


def build_model(name: str, seed: int = 42, **params):
    if name not in MODELS:
        raise ValueError(f"modèle inconnu : {name!r}, disponibles : {sorted(MODELS)}")
    return MODELS[name](seed=seed, **params)
