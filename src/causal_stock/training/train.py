from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from causal_stock.causal.graph import build_ticker_adjacency
from causal_stock.config import load_config
from causal_stock.data.ingestion import load_or_mock_data
from causal_stock.features.market import build_market_features, build_sequences
from causal_stock.features.sentiment import build_daily_sentiment_features
from causal_stock.models.predictor import CausalStockPredictor


def _split_idx(dates: np.ndarray, train_end: str, valid_end: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = pd.to_datetime(dates)
    tr = d <= pd.Timestamp(train_end)
    va = (d > pd.Timestamp(train_end)) & (d <= pd.Timestamp(valid_end))
    te = d > pd.Timestamp(valid_end)
    return tr, va, te


def _build_loader(payload: dict[str, np.ndarray], idx: np.ndarray, batch_size: int, ticker_to_idx: dict[str, int]) -> DataLoader:
    x_seq = torch.tensor(payload["x_seq"][idx], dtype=torch.float32)
    x_sent = torch.tensor(payload["x_sent"][idx], dtype=torch.float32)
    x_conf = torch.tensor(payload["x_confound"][idx], dtype=torch.float32)
    y = torch.tensor(payload["y"][idx], dtype=torch.float32)
    tk = torch.tensor([ticker_to_idx[t] for t in payload["tickers"][idx]], dtype=torch.long)

    ds = TensorDataset(x_seq, x_sent, x_conf, tk, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)


def _evaluate(model: CausalStockPredictor, loader: DataLoader, adjacency: torch.Tensor, device: torch.device) -> dict[str, float]:
    model.eval()
    ys: list[float] = []
    ps: list[float] = []
    with torch.no_grad():
        for x_seq, x_sent, x_conf, tk, y in loader:
            x_seq = x_seq.to(device)
            x_sent = x_sent.to(device)
            x_conf = x_conf.to(device)
            tk = tk.to(device)
            y = y.to(device)

            logits, _ = model(x_seq, x_sent, x_conf, tk, adjacency)
            prob = torch.sigmoid(logits)
            ys.extend(y.cpu().numpy().tolist())
            ps.extend(prob.cpu().numpy().tolist())

    y_true = np.array(ys)
    y_prob = np.array(ps)
    y_pred = (y_prob >= 0.5).astype(int)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        out["roc_auc"] = float("nan")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config).raw
    torch.manual_seed(cfg["project"]["seed"])
    np.random.seed(cfg["project"]["seed"])

    market_df, news_df, graph_df = load_or_mock_data(
        market_csv=cfg["data"]["market_csv"],
        news_csv=cfg["data"]["news_csv"],
        graph_edges_csv=cfg["data"]["graph_edges_csv"],
        use_mock_if_missing=cfg["data"]["use_mock_if_missing"],
    )

    market_feat = build_market_features(market_df)
    sent_feat = build_daily_sentiment_features(news_df)

    merged = market_feat.merge(sent_feat, on=["date", "ticker"], how="left")
    merged[["sent_pos", "sent_neu", "sent_neg", "news_count", "news_count_log1p", "sent_imbalance"]] = merged[
        ["sent_pos", "sent_neu", "sent_neg", "news_count", "news_count_log1p", "sent_imbalance"]
    ].fillna(0.0)

    market_feature_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "return_1d",
        "range_pct",
        "volatility_5d",
    ]
    sentiment_feature_cols = ["sent_pos", "sent_neu", "sent_neg", "news_count_log1p", "sent_imbalance", "news_count"]

    payload = build_sequences(
        merged_df=merged,
        sequence_length=cfg["data"]["sequence_length"],
        market_feature_cols=market_feature_cols,
        sentiment_feature_cols=sentiment_feature_cols,
    )

    tr_idx, va_idx, te_idx = _split_idx(
        payload["dates"],
        cfg["data"]["split"]["train_end"],
        cfg["data"]["split"]["valid_end"],
    )

    tickers = sorted(set(payload["tickers"].tolist()))
    ticker_to_idx = {t: i for i, t in enumerate(tickers)}
    graph = build_ticker_adjacency(graph_df, tickers)

    train_loader = _build_loader(payload, tr_idx, cfg["training"]["batch_size"], ticker_to_idx)
    valid_loader = _build_loader(payload, va_idx, cfg["training"]["batch_size"], ticker_to_idx)
    test_loader = _build_loader(payload, te_idx, cfg["training"]["batch_size"], ticker_to_idx)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CausalStockPredictor(
        n_tickers=len(tickers),
        temporal_input_dim=cfg["model"]["temporal_input_dim"],
        temporal_hidden_dim=cfg["model"]["temporal_hidden_dim"],
        sentiment_input_dim=cfg["model"]["sentiment_input_dim"],
        sentiment_hidden_dim=cfg["model"]["sentiment_hidden_dim"],
        graph_hidden_dim=cfg["model"]["graph_hidden_dim"],
        structural_dim=cfg["model"]["structural_dim"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    adjacency = torch.tensor(graph.adjacency, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    bce = torch.nn.BCEWithLogitsLoss()

    best_valid_f1 = -1.0
    artifacts = Path(cfg["project"]["artifact_dir"])
    artifacts.mkdir(parents=True, exist_ok=True)
    model_path = artifacts / "model.pt"

    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        for x_seq, x_sent, x_conf, tk, y in train_loader:
            x_seq = x_seq.to(device)
            x_sent = x_sent.to(device)
            x_conf = x_conf.to(device)
            tk = tk.to(device)
            y = y.to(device)

            logits, gap = model(x_seq, x_sent, x_conf, tk, adjacency)
            loss = bce(logits, y) + cfg["training"]["causal_gap_weight"] * gap

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        valid_metrics = _evaluate(model, valid_loader, adjacency, device)
        if valid_metrics["f1"] > best_valid_f1:
            best_valid_f1 = valid_metrics["f1"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "tickers": tickers,
                    "config": cfg,
                },
                model_path,
            )

        print(f"epoch={epoch+1} valid={valid_metrics}")

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics = _evaluate(model, test_loader, adjacency, device)

    summary = {
        "best_valid_f1": best_valid_f1,
        "test": test_metrics,
        "n_train": int(tr_idx.sum()),
        "n_valid": int(va_idx.sum()),
        "n_test": int(te_idx.sum()),
        "data_mode": "mock" if cfg["data"]["use_mock_if_missing"] else "real",
    }
    with (artifacts / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("train_summary:", summary)


if __name__ == "__main__":
    main()
