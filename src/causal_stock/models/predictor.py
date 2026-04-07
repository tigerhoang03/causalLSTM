from __future__ import annotations

import torch

from causal_stock.causal.graph import StructuralMaskLayer, causal_gap_penalty, graph_message_embedding


class CausalStockPredictor(torch.nn.Module):
    def __init__(
        self,
        n_tickers: int,
        temporal_input_dim: int,
        temporal_hidden_dim: int,
        sentiment_input_dim: int,
        sentiment_hidden_dim: int,
        graph_hidden_dim: int,
        structural_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.temporal = torch.nn.LSTM(
            input_size=temporal_input_dim,
            hidden_size=temporal_hidden_dim,
            batch_first=True,
        )
        self.temporal_proj = torch.nn.Linear(temporal_hidden_dim, structural_dim)

        self.sent_mlp = torch.nn.Sequential(
            torch.nn.Linear(sentiment_input_dim, sentiment_hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(sentiment_hidden_dim, structural_dim),
        )

        self.confound_mlp = torch.nn.Sequential(
            torch.nn.Linear(3, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, structural_dim),
        )

        self.ticker_embedding = torch.nn.Embedding(n_tickers, graph_hidden_dim)
        self.graph_proj = torch.nn.Linear(graph_hidden_dim, structural_dim)

        self.structural = StructuralMaskLayer(structural_dim)

        self.head = torch.nn.Sequential(
            torch.nn.Linear(structural_dim * 2, structural_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(structural_dim, 1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        x_sent: torch.Tensor,
        x_confound: torch.Tensor,
        ticker_idx: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_seq, _ = self.temporal(x_seq)
        temporal_feat = self.temporal_proj(h_seq[:, -1, :])

        sent_feat = self.sent_mlp(x_sent)
        conf_feat = self.confound_mlp(x_confound)

        graph_raw = graph_message_embedding(ticker_idx, self.ticker_embedding, adjacency)
        graph_feat = self.graph_proj(graph_raw)

        latent_stack = torch.stack([temporal_feat, sent_feat, conf_feat, graph_feat], dim=1)
        structural_feat = self.structural(latent_stack)

        fused = torch.cat([temporal_feat, structural_feat], dim=1)
        logits = self.head(fused).squeeze(-1)

        # Counterfactual-like perturbation for diagnostic penalty.
        x_sent_cf = x_sent.clone()
        x_sent_cf[:, 0], x_sent_cf[:, 2] = x_sent[:, 2], x_sent[:, 0]
        sent_feat_cf = self.sent_mlp(x_sent_cf)
        latent_stack_cf = torch.stack([temporal_feat, sent_feat_cf, conf_feat, graph_feat], dim=1)
        structural_feat_cf = self.structural(latent_stack_cf)
        fused_cf = torch.cat([temporal_feat, structural_feat_cf], dim=1)
        logits_cf = self.head(fused_cf).squeeze(-1)

        gap = causal_gap_penalty(logits, logits_cf)
        return logits, gap
