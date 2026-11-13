from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from fraudgraph.data.data import AGG_COLS, LOCAL_COLS

FeatureSet = Literal["local", "all"]


def select_features(feature_set: FeatureSet) -> list[str]:
    """Colonnes de caractéristiques à utiliser pour un jeu donné."""
    if feature_set == "local":
        return list(LOCAL_COLS)
    if feature_set == "all":
        return LOCAL_COLS + AGG_COLS
    raise ValueError(f"feature_set inconnu : {feature_set!r} (attendu 'local' ou 'all')")


class SignedLog1p(BaseEstimator, TransformerMixin):
    """sign(x) * log(1 + |x|) : écrase les queues lourdes en gardant le signe et l'ordre.

    Sans paramètre appris : fit ne fait rien, pas de risque de fuite.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.log1p(np.abs(X))
