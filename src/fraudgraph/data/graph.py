import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected
from fraudgraph.data.data import FEATURE_COLS

def build_pyg_graph(
    df: pd.DataFrame,
    edges: pd.DataFrame,
    split: dict[str, pd.DataFrame],
    undirected: bool = True,
    standardize: bool = True,
) -> Data:
    N = len(df)
    
    tx2idx  = pd.Series(np.arange(N), index=df['txId'].to_numpy()) # edge_index only hold indices in the range { 0, ..., num_nodes - 1}
    src = tx2idx.loc[edges["txId1"]].to_numpy()
    dst = tx2idx.loc[edges["txId2"]].to_numpy()
    edge_index = torch.from_numpy(np.stack([src, dst], axis=0))   # (2, E)
    if undirected:
        edge_index = to_undirected(edge_index, num_nodes=N) # ajoute le transition (j,i) pour toutes transactions (i,j) d'origine
    
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    
    # if standardize:
    #     # Statistiques calculées sur la période d'entraînement uniquement
    #     # (les nœuds non labellisés de cette période sont utilisables)
    #     t_max_train = split["train"]["time_step"].max()
    #     ref = X[df["time_step"].to_numpy() <= t_max_train]
    #     mu, sd = ref.mean(0), ref.std(0) + 1e-6
    #     X = (X - mu) / sd
    # x = torch.from_numpy(X)
    
    
    x = torch.from_numpy(X)

    y = torch.from_numpy(df["y"].fillna(-1).to_numpy()).long()
    data = Data(x=x, edge_index=edge_index, y=y)
    data.time_step = torch.from_numpy(df["time_step"].to_numpy()).long()
    

    for name, part in split.items():
        idx = tx2idx.loc[part["txId"]].to_numpy()
        m = torch.zeros(N, dtype=torch.bool)
        m[torch.from_numpy(idx)] = True
        data[f"{name}_mask"] = m
    
    data.validate(raise_on_error=True) #Validates the correctness of the data. (notamment le contenu et format de edge_index)
    return data