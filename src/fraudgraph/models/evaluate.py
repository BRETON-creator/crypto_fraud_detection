"""Métriques. Tout prend des tableaux (y_true, y_score), pas un modèle :
réutilisable tel quel pour un futur GNN."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_score, threshold: float = 0.5) -> dict[str, float]:
    """Métriques sur la classe illicite (positive = 1)."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        # PR-AUC d'un modèle aléatoire = part de positifs : le point de comparaison.
        "prevalence": float(y_true.mean()),
        "n": int(len(y_true)),
        "n_illicit": int(y_true.sum()),
    }


def best_threshold(y_true, y_score) -> float:
    """Seuil qui maximise le F1. À appeler sur la VALIDATION, jamais sur le test."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # precision/recall ont un élément de plus que thresholds (le point final sans seuil).
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[np.argmax(f1)])


def metrics_by_timestep(time_step, y_true, y_score, threshold: float) -> pd.DataFrame:
    df = pd.DataFrame({"time_step": np.asarray(time_step), "y": np.asarray(y_true), "s": np.asarray(y_score)})
    rows = []
    for step, g in df.groupby("time_step"):
        y_pred = g["s"] >= threshold
        rows.append({
            "time_step": int(step),
            "n_illicit": int(g["y"].sum()),
            "precision": precision_score(g["y"], y_pred, zero_division=0),
            "recall": recall_score(g["y"], y_pred, zero_division=0),
            "f1": f1_score(g["y"], y_pred, zero_division=0),
        })
    return pd.DataFrame(rows)
