from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch


@dataclass
class TickerGraph:
    tickers: list[str]
    adjacency: np.ndarray


def build_ticker_adjacency(graph_edges_df: pd.DataFrame, tickers: list[str]) -> TickerGraph:
    idx = {t: i for i, t in enumerate(tickers)}
    adj = np.eye(len(tickers), dtype=np.float32)

    for _, r in graph_edges_df.iterrows():
        src = r["src_ticker"]
        dst = r["dst_ticker"]
        if src in idx and dst in idx:
            adj[idx[src], idx[dst]] = float(r.get("weight", 1.0))

    # Row-normalize for simple message passing.
    row_sum = adj.sum(axis=1, keepdims=True) + 1e-6
    adj = adj / row_sum
    return TickerGraph(tickers=tickers, adjacency=adj)


class StructuralMaskLayer(torch.nn.Module):
    """Adjacency-constrained transform among latent factors.

    Latent factors expected as [temporal, sentiment, confounder, graph].
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        # Allowed edges between 4 latent groups.
        # market/confounder -> all, sentiment -> temporal/graph, graph -> temporal.
        mask = torch.tensor(
            [
                [1, 0, 1, 0],
                [1, 1, 1, 1],
                [1, 1, 1, 1],
                [1, 0, 1, 1],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("mask", mask)
        self.weight = torch.nn.Parameter(torch.randn(4, 4) * 0.1)
        self.bias = torch.nn.Parameter(torch.zeros(4))
        self.proj = torch.nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, 4, dim]
        constrained = self.weight * self.mask
        mixed = torch.einsum("bij,jk->bik", x, constrained) + self.bias
        mixed = torch.relu(mixed)
        out = self.proj(mixed.reshape(x.shape[0], -1))
        return out


def graph_message_embedding(
    ticker_indices: torch.Tensor,
    ticker_embeddings: torch.nn.Embedding,
    adjacency: torch.Tensor,
) -> torch.Tensor:
    """Single-step graph message passing using fixed adjacency."""
    all_emb = ticker_embeddings.weight
    propagated = adjacency @ all_emb
    return propagated[ticker_indices]


def causal_gap_penalty(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Prototype identifiability-inspired regularizer.

    Encourages stability of predicted effects under constrained perturbation.
    """
    pa = torch.sigmoid(logits_a)
    pb = torch.sigmoid(logits_b)
    return torch.mean(torch.abs(pa - pb))
