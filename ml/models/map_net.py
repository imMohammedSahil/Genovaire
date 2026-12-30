"""MAP-Net: Missingness-Aware Pathway-Informed Attention Network."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MAPNet(nn.Module):
    """Missingness-Aware Pathway-Informed Attention Network (v1 & v2).

    v1 mechanisms:
    1. Dual Gene + Mask Tokenization: unobserved genes (M_obs == 0) are masked out
       of attention keys/values rather than treated as wild-type (0).
    2. Bipartite Gene -> Pathway Masked Cross-Attention: aggregates observed gene tokens
       into P curated Reactome/KEGG pathway tokens using incidence matrix H.
    3. Unannotated Variant Residual Skip: retains signal from genes outside curated pathways.

    v2 upgrades (all backward-compatible flags defaulting to v1 behavior):
    4. `keep_pathway_dim=True`: preserves full d_model pathway token embeddings instead of
       collapsing each pathway to a single scalar before classification.
    5. `use_pathway_self_attn=True`: adds Pathway-to-Pathway Multi-Head Self-Attention
       (Pre-LN residual block) to model inter-pathway crosstalk.
    6. `use_cna=True`, `use_sv=True`: fuses CNA and SV somatic alteration channels with
       separate observation masks (`m_cna`, `m_sv`) and learned unobserved-modality tokens.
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
        keep_pathway_dim: bool = False,
        use_pathway_self_attn: bool = False,
        use_cna: bool = False,
        use_sv: bool = False,
        sv_in_skip: bool = False,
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
        self.keep_pathway_dim = keep_pathway_dim
        self.use_pathway_self_attn = use_pathway_self_attn
        self.use_cna = use_cna
        self.use_sv = use_sv
        self.sv_in_skip = sv_in_skip

        self.register_buffer("H_mask", H.float())  # (G, P)
        unannotated = (H.sum(dim=1) == 0).float()
        self.register_buffer("unannotated_mask", unannotated)  # (G,)

        # Gene & Pathway embeddings
        self.gene_emb = nn.Parameter(torch.randn(n_genes, d_model) * 0.02)
        self.pathway_queries = nn.Parameter(torch.randn(n_pathways, d_model) * 0.02)
        self.mut_proj = nn.Linear(1, d_model)
        # Only register mut_unobs_emb for multimodal v2 so v1 state_dicts load strictly
        if self.use_cna or self.use_sv:
            self.mut_unobs_emb = nn.Parameter(torch.zeros(d_model))
        else:
            self.mut_unobs_emb = None

        # Optional CNA & SV modality encoders with separate unobserved tokens
        if self.use_cna:
            self.cna_proj = nn.Linear(1, d_model)
            self.cna_unobs_emb = nn.Parameter(torch.zeros(d_model))
        if self.use_sv:
            self.sv_proj = nn.Linear(1, d_model)
            self.sv_unobs_emb = nn.Parameter(torch.zeros(d_model))

        self.token_norm = nn.LayerNorm(d_model)

        # Cross-attention projections (Pathway Q -> Gene K, V)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        # Optional Pathway-to-Pathway Self-Attention block (Pre-LN)
        if self.use_pathway_self_attn:
            self.p2p_norm1 = nn.LayerNorm(d_model)
            self.p2p_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.p2p_norm2 = nn.LayerNorm(d_model)
            self.p2p_ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )

        # Residual skip for unannotated / pan-gene signal
        n_modalities = 1 + int(self.use_cna) + int(self.use_sv and self.sv_in_skip)
        self.skip_net = nn.Sequential(
            nn.Linear(n_genes * 2 * n_modalities, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Pathway pooling & classification head
        self.path_score_proj = nn.Linear(d_model, 1)
        if self.keep_pathway_dim:
            self.path_pool_gate = nn.Linear(d_model, 1)
            self.path_pool_norm = nn.LayerNorm(d_model)
            path_feat_dim = d_model + n_pathways  # rich pooled token + per-pathway activation
        else:
            path_feat_dim = n_pathways

        if use_pathway_attn and use_residual_skip:
            head_in = path_feat_dim + d_model
        elif use_pathway_attn:
            head_in = path_feat_dim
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

    def _encode_modality(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        proj: nn.Linear,
        unobs_emb: Optional[nn.Parameter],
    ) -> torch.Tensor:
        if unobs_emb is None:
            return proj(x.unsqueeze(-1))
        eff_m = m if self.use_masking else torch.ones_like(m)
        eff_m_3d = eff_m.unsqueeze(-1)
        obs_tok = proj((x * eff_m).unsqueeze(-1)) * eff_m_3d
        unobs_tok = unobs_emb.view(1, 1, -1) * (1.0 - eff_m_3d)
        return obs_tok + unobs_tok

    def forward(
        self,
        x_mut: torch.Tensor,
        m_obs: torch.Tensor,
        return_attentions: bool = False,
        x_cna: Optional[torch.Tensor] = None,
        m_cna: Optional[torch.Tensor] = None,
        x_sv: Optional[torch.Tensor] = None,
        m_sv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]] | torch.Tensor:
        B = x_mut.shape[0]
        feats = []
        aux: Dict[str, torch.Tensor] = {}

        # Fallback masks if modality enabled without explicit mask tensor passed
        if self.use_cna:
            if x_cna is None:
                x_cna = torch.zeros_like(x_mut)
            if m_cna is None:
                m_cna = torch.zeros_like(m_obs)
        if self.use_sv:
            if x_sv is None:
                x_sv = torch.zeros_like(x_mut)
            if m_sv is None:
                m_sv = torch.zeros_like(m_obs)

        if self.use_pathway_attn:
            # Dual/multi-modal gene tokens: (B, G, d_model)
            tokens = self.gene_emb.unsqueeze(0) + self._encode_modality(
                x_mut, m_obs, self.mut_proj, self.mut_unobs_emb
            )
            any_obs = m_obs > 0
            if self.use_cna:
                tokens = tokens + self._encode_modality(x_cna, m_cna, self.cna_proj, self.cna_unobs_emb)
                any_obs = any_obs | (m_cna > 0)
            if self.use_sv:
                tokens = tokens + self._encode_modality(x_sv, m_sv, self.sv_proj, self.sv_unobs_emb)
                any_obs = any_obs | (m_sv > 0)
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
                obs_mask = any_obs.float().unsqueeze(1).unsqueeze(1)  # (B, 1, 1, G)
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

            # Optional Pathway-to-Pathway Self-Attention
            if self.use_pathway_self_attn:
                p_norm = self.p2p_norm1(path_ctx)
                p_sa, p2p_weights = self.p2p_attn(
                    p_norm, p_norm, p_norm, need_weights=return_attentions, average_attn_weights=True
                )
                path_ctx = path_ctx + p_sa
                path_ctx = path_ctx + self.p2p_ffn(self.p2p_norm2(path_ctx))
                if return_attentions and p2p_weights is not None:
                    aux["pathway_to_pathway_attn"] = p2p_weights  # (B, P, P)

            path_activations = self.path_score_proj(path_ctx).squeeze(-1)  # (B, P)
            if self.keep_pathway_dim:
                gate_w = torch.softmax(self.path_pool_gate(path_ctx), dim=1)  # (B, P, 1)
                pooled = self.path_pool_norm((gate_w * path_ctx).sum(dim=1))  # (B, d_model)
                feats.append(torch.cat([pooled, path_activations], dim=-1))
                aux["pathway_tokens"] = path_ctx
            else:
                feats.append(path_activations)

            aux["pathway_activations"] = path_activations
            aux["gene_to_pathway_attn"] = attn.mean(dim=1)  # (B, P, G)

        if self.use_residual_skip or not self.use_pathway_attn:
            skip_parts = [x_mut, m_obs if self.use_masking else torch.ones_like(m_obs)]
            if self.use_cna:
                skip_parts.extend([x_cna, m_cna if self.use_masking else torch.ones_like(m_cna)])
            if self.use_sv and self.sv_in_skip:
                skip_parts.extend([x_sv, m_sv if self.use_masking else torch.ones_like(m_sv)])
            skip_feat = self.skip_net(torch.cat(skip_parts, dim=-1))
            feats.append(skip_feat)

        logits = self.classifier(torch.cat(feats, dim=-1))
        if return_attentions:
            return logits, aux
        return logits
