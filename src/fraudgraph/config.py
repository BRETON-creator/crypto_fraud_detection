"""Configuration du projet, lue depuis les variables d'environnement.

Ordre de priorité :
1. variables déjà définies (Docker Compose `environment:`, shell, Kubernetes...) ;
2. fichier `.env` à la racine du projet (usage local) ;
3. valeurs par défaut ci-dessous.

Les chemins relatifs sont résolus depuis la racine du projet ; un chemin
absolu (ex. `/data/raw/elliptic` dans un conteneur) est pris tel quel.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]

# override=False : une variable déjà définie (ex. par Docker) n'est jamais écrasée par .env
load_dotenv(ROOT_DIR / ".env", override=False)

DATA_DIR = ROOT_DIR / os.getenv("DATA_DIR", "data/raw/elliptic")
RUNS_DIR = ROOT_DIR / os.getenv("RUNS_DIR", "runs")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
OPTUNA_STORAGE = os.getenv("OPTUNA_STORAGE", "sqlite:///optuna.db")
