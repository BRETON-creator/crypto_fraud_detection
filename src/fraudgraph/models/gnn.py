"""Deux GNN classiques à 2 couches pour la classification de nœuds.

Même schéma pour les deux :
    x -> Conv(in, hidden) -> ReLU -> Dropout -> Conv(hidden, 1) -> 1 logit par nœud

Une couche de convolution = chaque nœud agrège les features de ses voisins.
Avec 2 couches, un nœud « voit » donc ses voisins à 2 sauts.
"""

import torch
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv


class GCN(nn.Module):
    """
    GCNConv calcule  H' = D^-1/2 (A + I) D^-1/2 · H · W
    -> moyenne pondérée des voisins ET du nœud lui-même (self-loop ajoutée
       automatiquement), puis une projection linéaire W.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, 1)  # 1 sortie = logit de la classe "illicite"
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)  # [N, hidden]
        h = torch.relu(h)
        # F.dropout s'active seulement en model.train(), pas en model.eval()
        h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)  # [N, 1]
        return h.squeeze(-1)  # [N] : logits (pas de sigmoid, la loss s'en charge)


class GraphSAGE(nn.Module):
    """GraphSAGE (Hamilton et al., 2017), agrégation "mean".

    SAGEConv calcule  h'_i = W1 · h_i  +  W2 · mean_{j voisin de i}(h_j)
    -> le nœud lui-même et ses voisins ont des poids SÉPARÉS : le modèle peut
       apprendre à donner plus d'importance aux propres features du nœud.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim, aggr="mean")
        self.conv2 = SAGEConv(hidden_dim, 1, aggr="mean")
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = torch.relu(h)
        h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        return h.squeeze(-1)


GNN_MODELS = {"gcn": GCN, "sage": GraphSAGE}
