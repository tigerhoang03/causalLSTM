from __future__ import annotations

import numpy as np
import pandas as pd


def build_market_features(market_df: pd.DataFrame) -> pd.DataFrame:
    df = market_df.copy().sort_values(["ticker", "date"])

    df["return_1d"] = df.groupby("ticker")["close"].pct_change().fillna(0.0)
    df["range_pct"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
    df["range_pct"] = df["range_pct"].fillna(0.0)

    df["volatility_5d"] = (
        df.groupby("ticker")["return_1d"].rolling(5).std().reset_index(level=0, drop=True).fillna(0.0)
    )
    df["volume_z_20d"] = (
        df.groupby("ticker")["volume"]
        .transform(lambda s: (s - s.rolling(20).mean()) / (s.rolling(20).std() + 1e-6))
        .fillna(0.0)
    )

    # Binary target: next-day up/down.
    next_close = df.groupby("ticker")["close"].shift(-1)
    df["target_up"] = (next_close > df["close"]).astype(int)

    return df


def build_sequences(
    merged_df: pd.DataFrame,
    sequence_length: int,
    market_feature_cols: list[str],
    sentiment_feature_cols: list[str],
) -> dict[str, np.ndarray]:
    rows = []
    for ticker, g in merged_df.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        if len(g) <= sequence_length:
            continue

        for i in range(sequence_length, len(g) - 1):
            seq_slice = g.iloc[i - sequence_length : i]
            current = g.iloc[i]

            if current["target_up"] not in (0, 1):
                continue

            rows.append(
                {
                    "ticker": ticker,
                    "date": current["date"],
                    "x_seq": seq_slice[market_feature_cols].to_numpy(dtype=np.float32),
                    "x_sent": current[sentiment_feature_cols].to_numpy(dtype=np.float32),
                    "x_confound": current[["market_return", "vix", "sector_return"]].to_numpy(dtype=np.float32),
                    "y": np.float32(current["target_up"]),
                }
            )

    n = len(rows)
    if n == 0:
        raise ValueError("No sequences built. Check data coverage and sequence length.")

    x_seq = np.stack([r["x_seq"] for r in rows], axis=0)
    x_sent = np.stack([r["x_sent"] for r in rows], axis=0)
    x_confound = np.stack([r["x_confound"] for r in rows], axis=0)
    y = np.array([r["y"] for r in rows], dtype=np.float32)
    dates = np.array([r["date"] for r in rows])
    tickers = np.array([r["ticker"] for r in rows])

    return {
        "x_seq": x_seq,
        "x_sent": x_sent,
        "x_confound": x_confound,
        "y": y,
        "dates": dates,
        "tickers": tickers,
    }
