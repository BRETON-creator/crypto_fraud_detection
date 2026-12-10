# crypto-fraud-detection

Détection de transactions Bitcoin illicites sur le jeu de données [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (Weber et al., 2019), en comparant des modèles tabulaires (régression logistique, Random Forest) à des réseaux de neurones sur graphe (GCN, GraphSAGE). Les expériences sont suivies dans MLflow et les hyperparamètres optimisés avec Optuna.

Le repo s'appelle `crypto-fraud-detection`, mais le package Python qu'il contient s'appelle `fraudgraph` (nom déclaré dans `pyproject.toml`, code dans `src/fraudgraph/`). C'est pourquoi les imports s'écrivent `from fraudgraph... import ...` et les commandes `python -m fraudgraph...`.

## Le jeu de données

| Fichier | Contenu |
|---|---|
| `elliptic_txs_features.csv` | ~203 000 transactions (nœuds) : `txId`, `time_step` (1 à 49), puis 165 features anonymisées, sans en-tête |
| `elliptic_txs_classes.csv` | Étiquette par transaction : `1` = illicite, `2` = licite, `unknown` (environ 77 % des nœuds) |
| `elliptic_txs_edgelist.csv` | ~234 000 arêtes `txId1 → txId2` (flux de bitcoins) |

Ce qu'il faut savoir :

- **Features.** Dans le code, les 165 features (hors `time_step`) sont nommées `local_0 … local_92` (93 features propres à la transaction) et `agg_0 … agg_71` (72 features qui agrègent les voisins directs). Voir `fraudgraph/data/data.py`.
- **Graphe découpé par pas de temps.** Une arête ne relie jamais deux pas de temps différents : le graphe est en fait 49 sous-graphes indépendants. On peut donc passer tout le graphe dans un GNN sans que le test « fuie » dans l'entraînement.
- **Déséquilibre.** Environ 10 % des transactions étiquetées sont illicites. L'exactitude globale n'a pas de sens : on mesure précision, rappel, F1 sur la classe illicite et PR-AUC.
- **Rupture vers le pas 43.** La fermeture d'un dark market fait chuter tous les modèles du papier d'origine sur les derniers pas de temps.

## Architecture du code

```
crypto-fraud-detection/
├── pyproject.toml             package "fraudgraph", dépendances, index PyTorch CUDA
├── uv.lock
├── .python-version            3.12
├── src/fraudgraph/            
│   ├── data/
│   │   ├── data.py            load_elliptic() : lit les 3 CSV, nomme les colonnes, y ∈ {1, 0, NaN}
│   │   ├── split.py           temporal_split() : découpage train / val / test par pas de temps
│   │   └── graph.py           build_pyg_graph() : DataFrame -> objet torch_geometric Data + masques
│   ├── features/
│   │   └── features.py        select_features("local" | "all"), transformeur SignedLog1p
│   ├── models/
│   │   ├── registry.py        build_model("logreg" | "rf") : estimateurs sklearn
│   │   ├── evaluate.py        compute_metrics, best_threshold, metrics_by_timestep
│   │   ├── train.py           CLI : baselines tabulaires + log MLflow
│   │   ├── gnn.py             GCN et GraphSAGE à 2 couches
│   │   ├── train_gnn.py       CLI : entraînement full-batch des GNN + log MLflow
│   │   └── finetuning.py      CLI : recherche Optuna, chaque essai = sous-run MLflow
│   ├── serving/               (vide)
│   └── monitoring/            (vide)
├── notebooks/
│   ├── data_exploration.ipynb classes, dimension temporelle, features, structure du graphe, homophilie
│   └── test_simple_model.ipynb premiers essais de modèles
├── tests/
│   ├── test_split.py          découpage temporel
│   ├── test_models.py         métriques, features, pipeline de bout en bout sur données synthétiques
│   └── test_import.py
├── dags/ k8s/ infra/ docs/    dossiers réservés (vides pour l'instant)
│
│   ── générés localement, ignorés par git ──
├── data/raw/elliptic/         les 3 CSV Kaggle
├── runs/                      JSON détaillés de train.py
├── mlflow.db, mlartifacts/    stockage du serveur MLflow local
└── optuna.db                  études Optuna
```

### Flux de données

```
CSV bruts ──load_elliptic──> nodes (DataFrame) + edges
                                 │
                        temporal_split ──> {train, val, test} (étiquetés uniquement)
                                 │
          ┌──────────────────────┴───────────────────────┐
   modèles tabulaires                              modèles de graphe
   select_features ──> build_model               build_pyg_graph ──> preprocess_features
   (logreg, rf)                                  (GCN, GraphSAGE)
          └──────────────────────┬───────────────────────┘
                     evaluate (seuil choisi sur val)
                                 │
                       MLflow (+ JSON dans runs/)
```

### Découpage temporel

On ne mélange jamais les pas de temps au hasard : le modèle verrait le futur. `temporal_split(df, train_end=34, val_start=28)` retire les transactions `unknown` et renvoie :

| Partie | Pas de temps |
|---|---|
| train | 1 à 27 |
| val | 28 à 34 |
| test | 35 à 49 |

Sans `val_start`, on obtient seulement `train` (1 à `train_end`) et `test`.

### Protocole d'évaluation

Les deux familles de modèles partagent les fonctions de `models/evaluate.py`, qui prennent des tableaux `(y_true, y_score)` et non un modèle.

**Modèles tabulaires** (`train.run_experiment`) :
1. entraînement sur train, scores sur val, puis choix du seuil qui maximise le F1 sur val (`best_threshold`) ;
2. réentraînement sur train + val avec les mêmes paramètres ;
3. évaluation unique sur le test avec ce seuil, au global et par pas de temps (`metrics_by_timestep`). Le F1 au seuil 0,5 est aussi rapporté.

**GNN** (`train_gnn.py`) :
1. le graphe entier passe dans le modèle à chaque epoch, y compris les nœuds `unknown` et ceux du test, qui transmettent leurs features à leurs voisins ;
2. la perte (BCE pondérée par `pos_weight` contre le déséquilibre) n'est calculée que sur `train_mask` ;
3. on garde les poids de l'epoch qui a la meilleure PR-AUC sur val (évaluée toutes les 10 epochs) ;
4. seuil choisi sur val, puis évaluation unique sur le test.

### Prétraitement

- **Régression logistique** : pipeline `SignedLog1p` (`sign(x)·log(1+|x|)`, pour écraser les queues lourdes) → `StandardScaler` → `LogisticRegression(class_weight="balanced")`.
- **Random Forest** : aucune normalisation (les arbres y sont insensibles), 300 arbres, `class_weight="balanced"`.
- **GNN** : même log signé, puis standardisation avec la moyenne et l'écart-type des seuls nœuds de train. En mode `local`, seules les 93 premières colonnes de `x` sont gardées.

### Modèles de graphe

Les deux modèles de `gnn.py` ont la même forme : `Conv(in, 128) → ReLU → Dropout(0.5) → Conv(128, 1)`, avec un logit par nœud. Avec deux couches, chaque nœud voit ses voisins à 2 sauts.

- **GCN** : moyenne normalisée des voisins et du nœud lui-même, avec un seul jeu de poids.
- **GraphSAGE** (agrégation `mean`) : poids séparés pour le nœud et pour la moyenne de ses voisins. Il est inductif, c'est-à-dire applicable à des nœuds jamais vus.

Le graphe est rendu non orienté (`to_undirected`) dans `build_pyg_graph`. Les étiquettes `unknown` y valent `-1`.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/) et Python 3.12.

```bash
uv sync                   
uv sync --group notebook   # pour les notebooks (jupyter, matplotlib)
```

`torch` est installé depuis l'index PyTorch CUDA 13.2 (voir `[tool.uv.sources]` dans `pyproject.toml`). Les scripts GNN utilisent le GPU s'il est disponible, sinon le CPU.

### Données

Télécharge les trois CSV depuis [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) et place-les ici (le dossier `data/` est ignoré par git) :

```
data/raw/elliptic/
├── elliptic_txs_classes.csv
├── elliptic_txs_edgelist.csv
└── elliptic_txs_features.csv
```

### Serveur MLflow

`train.py` et `finetuning.py` envoient leurs runs à `http://localhost:5000`. Lance d'abord un serveur local depuis la racine du repo :

```bash
uv run mlflow server --port 5000
```

Il stocke les runs dans `mlflow.db` et les artefacts dans `mlartifacts/`, tous deux ignorés par git. L'interface est sur http://localhost:5000.

`train_gnn.py` ne fixe pas d'URI de tracking. Pour que ses runs arrivent sur le même serveur, définis la variable d'environnement avant de le lancer :

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000          # bash
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"        # PowerShell
```

## Utilisation

### Baselines tabulaires

```bash
# par défaut : logreg et rf, chacun avec les features "local" puis "all" (4 runs)
uv run python -m fraudgraph.models.train

# un seul modèle / jeu de features
uv run python -m fraudgraph.models.train --model rf --features all
```

Options : `--model` (`logreg`, `rf`, plusieurs possibles), `--features` (`local`, `all`), `--data-dir`, `--out-dir`, `--seed`.

Chaque configuration crée un run dans l'expérience MLflow `elliptic-baselines` (paramètres et modèle sklearn sérialisé avec skops) et écrit un JSON détaillé dans `runs/<horodatage>_<modèle>_<features>.json` : métriques val et test, test au seuil 0,5, métriques par pas de temps. Un tableau récapitulatif s'affiche à la fin.

### GNN

```bash
uv run python -m fraudgraph.models.train_gnn --model sage --features all
```

Options : `--model` (`gcn`, `sage`), `--features`, `--epochs` (300), `--lr` (0.01), `--hidden` (128), `--data-dir`, `--seed`.

Expérience MLflow `elliptic-gnn` : courbe `train/loss` à chaque epoch, `val/pr_auc_epoch` toutes les 10 epochs, métriques finales `val/*` et `test/*`, et le modèle PyTorch. Le F1 par pas de temps du test s'affiche dans la console.

### Optimisation d'hyperparamètres (Optuna)

```bash
uv run python -m fraudgraph.models.finetuning --model rf --features all --n-trials 30
```

Options : `--model` (`rf`, `logreg`), `--features`, `--n-trials` (30), `--seed`.

- Espaces de recherche : `max_depth`, `min_samples_leaf` et `max_features` pour le RF, `C` pour la logreg.
- L'objectif est la **PR-AUC sur val**, jamais une métrique du test.
- L'étude est persistée dans `optuna.db` (SQLite) sous le nom `<modèle>_<features>`. Relancer la commande ajoute des essais à l'étude existante.
- Dans MLflow (expérience `elliptic-tuning`), un run parent `optuna-<nom>` contient un sous-run par essai, les meilleurs paramètres, le graphique d'historique d'optimisation, et un sous-run `final` réentraîné avec les meilleurs paramètres selon le protocole complet.

Le graphique d'historique a besoin de matplotlib, donc du groupe `notebook` (`uv sync --group notebook`).

### Tests

```bash
uv run pytest
```

- `test_split.py` : pas d'`unknown` dans les parties, bornes des pas de temps, aucun recouvrement ni perte.
- `test_models.py` : métriques sur un exemple calculé à la main, choix du seuil, `SignedLog1p`, `select_features`, et `run_experiment` de bout en bout sur des données synthétiques pour chaque modèle du registre.

## Ajouter un modèle tabulaire

1. Écris une fonction `mon_modele(seed=42, **params)` qui renvoie un estimateur sklearn dans `models/registry.py`, puis ajoute-la au dictionnaire `MODELS`.
2. Elle devient disponible via `--model mon_modele` dans `train.py`, et le test de bout en bout la couvre automatiquement.
3. Pour l'optimiser avec Optuna, ajoute son espace de recherche dans `suggest_params` (`finetuning.py`) et son nom dans les `choices` de `--model`.
