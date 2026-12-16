"""Prépare les données avant l'entraînement (service `data` de Docker Compose).

1. crée le bucket S3 s'il n'existe pas ;
2. `dvc pull` ;
3. si le pull échoue (stockage vide), télécharge les CSV depuis la source publique
   et vérifie que leur empreinte est bien celle enregistrée dans git ;
4. `dvc push`, pour que le prochain pull trouve les données.

Usage :
    python -m fraudgraph.data.bootstrap --remote seaweed-docker
"""

import argparse
import os
import subprocess
import sys

import s3fs

from fraudgraph.config import DATA_DIR, ROOT_DIR
from fraudgraph.data.download import SHA256, ensure_elliptic, is_valid

DVC_FILE = DATA_DIR.with_suffix(".dvc")


def dvc(*args: str) -> bool:
    """Lance une commande DVC ; renvoie True si elle réussit."""
    print(f"$ dvc {' '.join(args)}", flush=True)
    return subprocess.run([sys.executable, "-m", "dvc", *args], cwd=ROOT_DIR).returncode == 0


def ensure_bucket(bucket: str, endpoint: str) -> None:
    # les clés viennent de AWS_ACCESS_KEY_ID et AWS_SECRET_ACCESS_KEY
    fs = s3fs.S3FileSystem(endpoint_url=endpoint)
    if bucket not in fs.ls(""):
        fs.mkdir(bucket)
        print(f"bucket créé : {bucket}", flush=True)


def fill_from_public_source() -> None:
    """Télécharge les CSV manquants, sans jamais écraser un fichier modifié localement."""
    modified = [n for n in SHA256 if (DATA_DIR / n).exists() and not is_valid(DATA_DIR / n)]
    if modified:
        sys.exit(
            f"Fichiers différents de la version publique : {', '.join(modified)}. "
            "Rien n'a été écrasé. Lance `dvc add` pour garder cette version, "
            "ou supprime ces fichiers pour les télécharger à nouveau."
        )
    ensure_elliptic()

    expected = DVC_FILE.read_bytes()
    if not dvc("add", str(DATA_DIR)):
        sys.exit("dvc add a échoué.")
    if DVC_FILE.read_bytes().split() != expected.split():  # split : ignore LF / CRLF
        DVC_FILE.write_bytes(expected)
        sys.exit(f"Les données téléchargées ne correspondent pas à {DVC_FILE.name}.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--remote", default="seaweed", help="remote DVC à utiliser")
    p.add_argument("--bucket", default="dvc")
    args = p.parse_args()

    if not DVC_FILE.exists():
        sys.exit(f"{DVC_FILE} est introuvable : il doit être versionné dans git.")

    ensure_bucket(args.bucket, os.getenv("DVC_S3_ENDPOINT", "http://localhost:8333"))

    if not dvc("pull", "--remote", args.remote):
        print("Pull impossible : passage par la source publique.", flush=True)
        fill_from_public_source()

    if not dvc("push", "--remote", args.remote):
        sys.exit("dvc push a échoué.")
    print("Données prêtes.", flush=True)


if __name__ == "__main__":
    main()
