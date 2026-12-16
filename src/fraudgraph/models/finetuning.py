"""Recherche d'hyperparamètres avec Optuna, suivie dans MLflow.

Usage :
    uv run python -m fraudgraph.models.finetuning --model rf --features all --n-trials 30
"""

import argparse

import mlflow
import optuna
from sklearn.metrics import average_precision_score

from fraudgraph.config import DATA_DIR, MLFLOW_TRACKING_URI, OPTUNA_STORAGE
from fraudgraph.data.data import load_elliptic
from fraudgraph.data.split import temporal_split
from fraudgraph.features.features import select_features
from fraudgraph.models.registry import build_model
from fraudgraph.models.train import (
    log_hyperparams, log_results, run_experiment, trusted_types_for,
)

# Search space
def suggest_params(trial, model: str) -> dict:
    if model == "rf":
        return {
            "max_depth":        trial.suggest_int("max_depth", 4, 40),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
            "max_features":     trial.suggest_float("max_features", 0.05, 0.8),
        }
    if model == "logreg":
        return {"C": trial.suggest_float("C", 1e-4, 1e2, log=True)}
    raise ValueError(f"pas d'espace de recherche pour {model!r}")


# Objective
def make_objective(split, cols, model, seed):
    def objective(trial):
        params = suggest_params(trial, model)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            clf = build_model(model, seed=seed, **params)
            clf.fit(split["train"][cols], split["train"]["y"])
            score = clf.predict_proba(split["val"][cols])[:, 1]
            val_pr_auc = average_precision_score(split["val"]["y"], score)
            mlflow.log_metric("val_pr_auc", val_pr_auc)
        return val_pr_auc          # never a test metric
    return objective


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default='rf', choices=["rf","logreg"])
    p.add_argument("--features", default="all",choices=["all","local"])
    p.add_argument("--n-trials", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    
    nodes,_ = load_elliptic(DATA_DIR)
    cols = select_features(args.features)
    
    split = temporal_split(nodes, train_end=34, val_start=28)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("elliptic-tuning")
    name = f"{args.model}_{args.features}"
    
    with mlflow.start_run(run_name=f"optuna-{name}"):

        study = optuna.create_study(
            study_name=name,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=args.seed),
            storage=OPTUNA_STORAGE,
            load_if_exists=True,
        )
        study.optimize(make_objective(split, cols, args.model, args.seed), n_trials=args.n_trials)

   
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_pr_auc", study.best_value)
        ax = optuna.visualization.matplotlib.plot_optimization_history(study)
        mlflow.log_figure(ax.figure, "optimization_history.png")

        with mlflow.start_run(run_name="final", nested=True):
            res, clf = run_experiment(nodes, args.model, args.features,
                                      params=study.best_params, seed=args.seed)
            log_results(res)
            log_hyperparams(clf)
            mlflow.sklearn.log_model(clf, name="model",
                                     skops_trusted_types=trusted_types_for(clf))
            print(res["test"])
            
if __name__ == "__main__":
    main()