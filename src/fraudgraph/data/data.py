from pathlib import Path
import pandas as pd

LOCAL_COLS = [f"local_{i}" for i in range(93)]
AGG_COLS = [f"agg_{i}" for i in range(72)]
FEATURE_COLS = LOCAL_COLS + AGG_COLS

def load_elliptic(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]: 
    n_local, n_agg = 93, 72
    
    DATA_DIR = data_dir
   
    features = pd.read_csv( DATA_DIR / "elliptic_txs_features.csv", header=None, names=["txId", "time_step", *FEATURE_COLS], dtype={c: "float32" for c in FEATURE_COLS},)
    classes = pd.read_csv(DATA_DIR / "elliptic_txs_classes.csv")
    edges = pd.read_csv(DATA_DIR / "elliptic_txs_edgelist.csv")

    classes["y"] = classes["class"].map({"1": 1, "2": 0})  # "unknown" -> NaN automatiquement
    df = features.merge(classes[["txId", "y"]], on="txId", how="left")

    return df,edges
    # -> (nodes avec txId, time_step, features, y ∈ {0, 1, NaN}), edges


if __name__ == "__main__":
    ROOT_DIR = Path(__file__).resolve().parents[3]
    DATA_DIR = ROOT_DIR / "data/raw/elliptic/"
    nodes, edges = load_elliptic(DATA_DIR)
    print(len(nodes))
    print(edges.head(10))