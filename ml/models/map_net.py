"""MAP-Net: Missingness-Aware Pathway-Informed Attention Network."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAPNet(nn.Module):
    """Missingness-Aware Pathway-Informed Attention Network.

    Key mechanisms addressing Gaps 1 & 3:
    1. Dual Gene + Mask Tokenization: unobserved genes (M_obs == 0) are masked out
       of attention keys/values rather than treated as wild-type (0).
    2. Bipartite Gene -> Pathway Masked Cross-Attention: aggregates observed gene tokens
       into P curated Reactome/KEGG pathway tokens using incidence matrix H.
    3. Unannotated Variant Residual Skip: retains signal from genes outside curated pathways.
    """

    def __init__(
        self,
        H: torch.Tensor,
        n_classes: int,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.25,
        use_masking: bool = True,
        use_pathway_attn: bool = True,
        use_residual_skip: bool = True,
    ):
        super().__init__()
        n_genes, n_pathways = H.shape
        self.n_genes = n_genes
        self.n_pathways = n_pathways
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.use_masking = use_masking
        self.use_pathway_attn = use_pathway_attn
        self.use_residual_skip = use_residual_skip

        self.register_buffer("H_mask", H.float())  # (G, P)
        unannotated = (H.sum(dim=1) == 0).float()
        self.register_buffer("unannotated_mask", unannotated)  # (G,)

        # Gene & Pathway embeddings
        self.gene_emb = nn.Parameter(torch.randn(n_genes, d_model) * 0.02)
        self.pathway_queries = nn.Parameter(torch.randn(n_pathways, d_model) * 0.02)
        self.mut_proj = nn.Linear(1, d_model)
        self.token_norm = nn.LayerNorm(d_model)

        # Cross-attention projections (Pathway Q -> Gene K, V)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        # Residual skip for unannotated / pan-gene signal
        self.skip_net = nn.Sequential(
            nn.Linear(n_genes * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Pathway pooling & classification head
        self.path_score_proj = nn.Linear(d_model, 1)
        head_in = (n_pathways + d_model) if use_pathway_attn else d_model
        if use_pathway_attn and use_residual_skip:
            head_in = n_pathways + d_model
        elif use_pathway_attn:
            head_in = n_pathways
        else:
            head_in = d_model

        self.classifier = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_classes),
        )

    def forward(
        self,
        x_mut: torch.Tensor,
        m_obs: torch.Tensor,
        return_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]] | torch.Tensor:
        B = x_mut.shape[0]
        feats = []
        aux: Dict[str, torch.Tensor] = {}

        if self.use_pathway_attn:
            # Gene tokens: (B, G, d_model)
            tokens = self.gene_emb.unsqueeze(0) + self.mut_proj(x_mut.unsqueeze(-1))
            tokens = self.token_norm(tokens)

            Q = self.q_proj(self.pathway_queries).unsqueeze(0).expand(B, -1, -1)  # (B, P, d)
            K = self.k_proj(tokens)  # (B, G, d)
            V = self.v_proj(tokens)  # (B, G, d)

            # Reshape for multi-head attention: (B, H, P/G, d_head)
            Q = Q.view(B, self.n_pathways, self.n_heads, self.d_head).transpose(1, 2)
            K = K.view(B, self.n_genes, self.n_heads, self.d_head).transpose(1, 2)
            V = V.view(B, self.n_genes, self.n_heads, self.d_head).transpose(1, 2)

            scores = (Q @ K.transpose(-2, -1)) / (self.d_head ** 0.5)  # (B, H, P, G)

            # Bipartite pathway mask: H_mask.T is (P, G)
            bipartite = self.H_mask.t().unsqueeze(0).unsqueeze(0)  # (1, 1, P, G)
            if self.use_masking:
                obs_mask = m_obs.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, G)
                valid = (bipartite * obs_mask) > 0
            else:
                valid = bipartite.expand(B, 1, -1, -1) > 0

            # Guard against all-masked pathways for a sample
            has_any = valid.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~valid, -1e4)
            attn = torch.softmax(scores, dim=-1) * has_any.float()
            attn = self.attn_drop(attn)

            path_ctx = (attn @ V).transpose(1, 2).contiguous().view(B, self.n_pathways, self.d_model)
            path_ctx = self.out_proj(path_ctx)
            path_activations = self.path_score_proj(path_ctx).squeeze(-1)  # (B, P)
            feats.append(path_activations)
            aux["pathway_activations"] = path_activations
            aux["gene_to_pathway_attn"] = attn.mean(dim=1)  # (B, P, G)

        if self.use_residual_skip or not self.use_pathway_attn:
            skip_in = torch.cat([x_mut, m_obs if self.use_masking else torch.ones_like(m_obs)], dim=-1)
            skip_feat = self.skip_net(skip_in)
            feats.append(skip_feat)

        logits = self.classifier(torch.cat(feats, dim=-1))
        if return_attentions:
            return logits, aux
        return logits
