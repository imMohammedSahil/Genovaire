"""Deep learning baselines: 4-Layer MLP, PathDNN, and Pathway/PPI-GCN."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPBaseline(nn.Module):
    """Standard 4-layer dense MLP over (X_mut) or concatenated (X_mut, M_obs)."""

    def __init__(self, n_genes: int, n_classes: int, hidden_dim: int = 256, use_mask_input: bool = False, dropout: float = 0.3):
        super().__init__()
        in_dim = n_genes * 2 if use_mask_input else n_genes
        self.use_mask_input = use_mask_input
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, x_mut: torch.Tensor, m_obs: torch.Tensor | None = None) -> torch.Tensor:
        inp = torch.cat([x_mut, m_obs], dim=-1) if (self.use_mask_input and m_obs is not None) else x_mut
        return self.net(inp)


class PathDNNBaseline(nn.Module):
    """Pathway-informed sparse neural network masked by incidence matrix H (G x P)."""

    def __init__(self, H: torch.Tensor, n_classes: int, hidden_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        n_genes, n_pathways = H.shape
        self.register_buffer("H_mask", H.float())  # (G, P)
        self.gene_to_path_weight = nn.Parameter(torch.randn(n_genes, n_pathways) * 0.05)
        self.path_bias = nn.Parameter(torch.zeros(n_pathways))
        self.head = nn.Sequential(
            nn.BatchNorm1d(n_pathways),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_pathways, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x_mut: torch.Tensor, m_obs: torch.Tensor | None = None) -> torch.Tensor:
        masked_w = self.gene_to_path_weight * self.H_mask
        path_act = x_mut @ masked_w + self.path_bias
        return self.head(path_act)


class GeneGraphGCNBaseline(nn.Module):
    """2-layer Graph Convolutional Network over co-pathway gene adjacency A_hat."""

    def __init__(self, H: torch.Tensor, n_classes: int, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        n_genes = H.shape[0]
        # Build normalized co-pathway adjacency: A = (H @ H.T > 0) + I
        adj = ((H @ H.T) > 0).float() + torch.eye(n_genes)
        adj = (adj > 0).float()
        deg_inv_sqrt = adj.sum(dim=1).pow(-0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
        a_norm = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
        self.register_buffer("A_norm", a_norm)

        self.gcn1 = nn.Linear(2, hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x_mut: torch.Tensor, m_obs: torch.Tensor) -> torch.Tensor:
        # Node features per sample: (B, G, 2) = [mutation, observation_mask]
        h = torch.stack([x_mut, m_obs], dim=-1)
        h = torch.einsum("ij,bjk->bik", self.A_norm, self.gcn1(h))
        h = F.gelu(h)
        h = self.dropout(h)
        h = torch.einsum("ij,bjk->bik", self.A_norm, self.gcn2(h))
        h = F.gelu(h)
        # Masked mean pooling over observed genes
        denom = m_obs.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h * m_obs.unsqueeze(-1)).sum(dim=1) / denom
        return self.head(pooled)
