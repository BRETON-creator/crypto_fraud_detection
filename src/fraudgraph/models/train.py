"""Une expérience = un modèle + un jeu de caractéristiques, évalué selon le protocole temporel.

Protocole :
1. fit sur train (1..val_start-1), score sur val (val_start..train_end) -> choix du seuil
2. re-fit sur train+val (1..train_end) avec les mêmes paramètres
3. évaluation unique sur le test (train_end+1..49) avec le seuil choisi en 1.

Usage :
    uv run python -m fraudgraph.models.train --model rf --features all
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from fraudgraph.data.data import load_elliptic
from fraudgraph.data.split import temporal_split
from fraudgraph.features.features import FeatureSet, select_features
from fraudgraph.models.evaluate import best_threshold, compute_metrics, metrics_by_timestep
from fraudgraph.models.registry import build_model

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = ROOT_DIR / "data/raw/elliptic"
DEFAULT_OUT_DIR = ROOT_DIR / "runs"


def run_experiment(
    nodes: pd.DataFrame,
    model: str,
    feature_set: FeatureSet,
    params: dict | None = None,
    train_end: int = 34,
    val_start: int = 28,
    seed: int = 42,
) -> dict:
    params = params or {}
    cols = select_features(feature_set)
    s = temporal_split(nodes, train_end=train_end, val_start=val_start)

    # 1. Validation : choix du seuil
    clf = build_model(model, seed=seed, **params)
    clf.fit(s["train"][cols], s["train"]["y"])
    val_score = clf.predict_proba(s["val"][cols])[:, 1]
    threshold = best_threshold(s["val"]["y"], val_score)

    # 2. Re-fit sur toute la période d'entraînement
    full_train = pd.concat([s["train"], s["val"]])
    clf = build_model(model, seed=seed, **params)
    t0 = time.perf_counter()
    clf.fit(full_train[cols], full_train["y"])
    fit_seconds = time.perf_counter() - t0

    # 3. Test, une seule fois
    test_score = clf.predict_proba(s["test"][cols])[:, 1]

    return {
        "model": model,
        "feature_set": feature_set,
        "params": params,
        "seed": seed,
        "split": {"train": f"1-{val_start - 1}", "val": f"{val_start}-{train_end}", "test": f"{train_end + 1}-"},
        "fit_seconds": round(fit_seconds, 2),
        "val": compute_metrics(s["val"]["y"], val_score, threshold),
        "test": compute_metrics(s["test"]["y"], test_score, threshold),
        "test_at_0.5": compute_metrics(s["test"]["y"], test_score, 0.5),
        "test_by_timestep": metrics_by_timestep(
            s["test"]["time_step"], s["test"]["y"], test_score, threshold
        ).to_dict(orient="records"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="+", default=["logreg", "rf"])
    p.add_argument("--features", nargs="+", default=["local", "all"], choices=["local", "all"])
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    nodes, _ = load_elliptic(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    rows = []
    for model in args.model:
        for fs in args.features:
            res = run_experiment(nodes, model, fs, seed=args.seed)
            (args.out_dir / f"{stamp}_{model}_{fs}.json").write_text(json.dumps(res, indent=2))
            rows.append({"model": model, "features": fs, "threshold": res["test"]["threshold"],
                         **{f"val_{k}": res["val"][k] for k in ("f1", "pr_auc")},
                         **{f"test_{k}": res["test"][k] for k in ("precision", "recall", "f1", "pr_auc")}})

    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nrésultats détaillés : {args.out_dir}")


if __name__ == "__main__":
    main()
