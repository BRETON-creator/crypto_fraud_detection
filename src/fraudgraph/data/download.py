"""Téléchargement du jeu Elliptic depuis le miroir PyTorch Geometric.

Source officielle : https://www.kaggle.com/datasets/ellipticco/elliptic-data-set
Miroir utilisé    : https://data.pyg.org/datasets/elliptic (fichiers identiques, vérifiés par sha256)

Usage :
    uv run python -m fraudgraph.data.download
"""



from fraudgraph.config import DATA_DIR, ROOT_DIR
from torch_geometric.data import download_url, extract_zip
from pathlib import Path
import hashlib

MIRROR_URL = "https://data.pyg.org/datasets/elliptic"
SHA256 = {
    "elliptic_txs_classes.csv": "93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493",
    "elliptic_txs_edgelist.csv": "a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e",
    "elliptic_txs_features.csv": "fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0",
}
def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Hash calculé par blocs de 1 Mo : le fichier de features fait 690 Mo."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()

def is_valid(path: Path) -> bool:
    return path.exists() and sha256(path) == SHA256[path.name]

def ensure_elliptic(data_dir: Path = DATA_DIR) -> Path:
    """Garantit que les 3 CSV sont dans data_dir avec le bon hash ; télécharge ceux qui manquent."""
    data_dir.mkdir(parents=True, exist_ok=True)

    for name in SHA256:
        csv = data_dir / name
        if is_valid(csv):
            print(f"ok          {name}")
            continue

        print(f"téléchargement {name}")
        zip_path = Path(download_url(f"{MIRROR_URL}/{name}.zip", str(data_dir), log=False))
        extract_zip(str(zip_path), str(data_dir), log=False)

        if not is_valid(csv):
            raise RuntimeError(
                f"{name} : hash sha256 inattendu. Le miroir a peut-être changé. "
                f"Télécharge les CSV depuis Kaggle et place-les dans {data_dir}."
            )
        print(f"ok          {name}")

    return data_dir


if __name__ == "__main__":
    ensure_elliptic()