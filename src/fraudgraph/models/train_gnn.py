"""Entraînement full-batch d'un GNN (GCN ou GraphSAGE) sur Elliptic.

Protocole :
1. le graphe ENTIER passe dans le modèle à chaque epoch (y compris les nœuds
   unknown et ceux du test : ils transmettent leurs features aux voisins) ;
2. la loss n'est calculée que sur les nœuds de train_mask ;
3. on garde les poids de l'epoch qui a la meilleure PR-AUC sur val_mask ;
4. seuil choisi sur val, puis évaluation unique sur test.

Pas de fuite : dans Elliptic, aucune arête ne relie deux time steps différents,
donc un nœud du test n'échange jamais d'info avec un nœud du train.

Usage :
    uv run python -m fraudgraph.models.train_gnn --model gcn --features all
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch_geometric.data import Data
import mlflow

from fraudgraph.config import DATA_DIR, MLFLOW_TRACKING_URI
from fraudgraph.data.data import LOCAL_COLS, load_elliptic
from fraudgraph.data.graph import build_pyg_graph
from fraudgraph.data.split import temporal_split
from fraudgraph.models.evaluate import best_threshold, compute_metrics, metrics_by_timestep
from fraudgraph.models.gnn import GNN_MODELS



def preprocess_features(data: Data, features: str) -> None:
    """Sélection des colonnes + normalisation, en place.

    Même traitement que la logreg : log signé contre les queues lourdes, puis
    standardisation avec moyenne/écart-type calculés sur les nœuds de TRAIN
    uniquement (sinon le test « fuit » dans la normalisation).
    """
    if features == "local":
        # graph.py met LOCAL_COLS en premier dans x, puis AGG_COLS
        data.x = data.x[:, : len(LOCAL_COLS)]

    x = torch.sign(data.x) * torch.log1p(data.x.abs())
    mu = x[data.train_mask].mean(dim=0)
    sd = x[data.train_mask].std(dim=0) + 1e-6  # +eps : évite /0 sur une colonne constante
    data.x = (x - mu) / sd


@torch.no_grad()  # pas de calcul de gradient en évaluation : plus rapide, moins de mémoire
def predict_scores(model: torch.nn.Module, data: Data) -> np.ndarray:
    """Probabilité d'être illicite, pour TOUS les nœuds."""
    model.eval()  # désactive le dropout
    logits = model(data.x, data.edge_index)
    return torch.sigmoid(logits).cpu().numpy()  # .cpu() : numpy ne lit que la mémoire CPU


def train(
    data: Data,
    model_name: str = "gcn",
    hidden_dim: int = 128,
    dropout: float = 0.5,
    lr: float = 0.01,
    weight_decay: float = 5e-4,
    epochs: int = 300,
    eval_every: int = 10,
) -> torch.nn.Module:
    model = GNN_MODELS[model_name](data.num_features, hidden_dim, dropout).to(data.x.device)  # poids sur le même device que les données
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Déséquilibre (~10 % d'illicites) : on pondère les positifs dans la loss.
    y_train = data.y[data.train_mask].float()
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # = sigmoid + BCE, numériquement stable

    y_val = data.y[data.val_mask].cpu().numpy()
    val_mask = data.val_mask.cpu().numpy()
    best_pr_auc, best_state, best_epoch = -1.0, None, 0

    for epoch in range(1, epochs + 1):
        # --- une étape d'entraînement ---
        model.train()                                   # active le dropout
        optimizer.zero_grad()                           # remet les gradients à 0
        logits = model(data.x, data.edge_index)         # forward sur TOUT le graphe : [N]
        loss = loss_fn(logits[data.train_mask], y_train)  # loss sur les nœuds de train seulement
        loss.backward()                                 # calcule les gradients
        optimizer.step()                                # met à jour les poids

        mlflow.log_metric("train/loss", loss.item(), step=epoch)        # à chaque epoch
        # --- suivi sur la validation (early stopping) ---
        if epoch % eval_every == 0:
            scores = predict_scores(model, data)
            pr_auc = average_precision_score(y_val, scores[val_mask])
            if pr_auc > best_pr_auc:
                best_pr_auc, best_epoch = pr_auc, epoch
                best_state = copy.deepcopy(model.state_dict())  # copie, sinon la suite l'écrase
            mlflow.log_metric("val/pr_auc_epoch", pr_auc, step=epoch)
            print(f"epoch {epoch:4d} | loss {loss.item():.4f} | val PR-AUC {pr_auc:.4f}")

    print(f"\nmeilleure epoch : {best_epoch} (val PR-AUC {best_pr_auc:.4f})")
    model.load_state_dict(best_state)
    return model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gcn", choices=list(GNN_MODELS))
    p.add_argument("--features", default="all", choices=["local", "all"])
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)  # init des poids + dropout reproductibles

    # 1. Données -> graphe PyG
    nodes, edges = load_elliptic(args.data_dir)
    split = temporal_split(nodes, train_end=34, val_start=28)
    data = build_pyg_graph(nodes, edges, split)
    preprocess_features(data, args.features)

    # GPU si disponible : tout le graphe (x, edge_index, masques...) est copié en mémoire GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)
    print(data, "| device :", device)


    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("elliptic-gnn")
    with mlflow.start_run(run_name=f"{args.model}_{args.features}"):
        mlflow.log_params(vars(args) | {"device": str(device), "dropout": 0.5, "weight_decay": 5e-4})
        # 2. Entraînement
        model = train(data, args.model, hidden_dim=args.hidden, lr=args.lr, epochs=args.epochs)

        # 3. Évaluation (mêmes fonctions que pour le RF)
        scores = predict_scores(model, data)
        data = data.cpu()  # retour sur CPU pour l'évaluation avec numpy / sklearn
        y = data.y.numpy()
        val, test = data.val_mask.numpy(), data.test_mask.numpy()

        threshold = best_threshold(y[val], scores[val])  # seuil choisi sur la VALIDATION
        res = pd.DataFrame({
            "val": compute_metrics(y[val], scores[val], threshold),
            "test": compute_metrics(y[test], scores[test], threshold),
        })
        mlflow.log_metrics({f"val/{k}": v for k, v in res["val"].items()}
                       | {f"test/{k}": v for k, v in res["test"].items()})
        mlflow.pytorch.log_model(model, name="model")
        print(f"\n{args.model} / {args.features}\n{res.round(3).to_string()}")
        print("\n" + metrics_by_timestep(
            data.time_step.numpy()[test], y[test], scores[test], threshold
        ).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
