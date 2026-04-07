from __future__ import annotations

import numpy as np
import pandas as pd


def score_headline_placeholder(headline: str) -> tuple[float, float, float]:
    """Placeholder FinBERT-like scorer.

    Replace with real FinBERT inference over headline text.
    """
    h = headline.lower()
    pos_terms = ["beats", "approval", "gains", "launch"]
    neg_terms = ["downgrade", "cut", "uncertainty", "lawsuit"]

    pos = float(any(t in h for t in pos_terms))
    neg = float(any(t in h for t in neg_terms))
    neu = max(0.0, 1.0 - max(pos, neg))

    # Smooth into pseudo-probabilities.
    vec = np.array([pos + 0.1, neu + 0.1, neg + 0.1], dtype=float)
    vec = vec / vec.sum()
    return float(vec[0]), float(vec[1]), float(vec[2])


def build_daily_sentiment_features(news_df: pd.DataFrame) -> pd.DataFrame:
    if news_df.empty:
        return pd.DataFrame(columns=["date", "ticker", "sent_pos", "sent_neu", "sent_neg", "news_count"])

    df = news_df.copy()
    scores = df["headline"].fillna("").map(score_headline_placeholder)
    df[["sent_pos", "sent_neu", "sent_neg"]] = pd.DataFrame(scores.tolist(), index=df.index)

    agg = (
        df.groupby(["date", "ticker"], as_index=False)
        .agg(
            sent_pos=("sent_pos", "mean"),
            sent_neu=("sent_neu", "mean"),
            sent_neg=("sent_neg", "mean"),
            news_count=("headline", "count"),
        )
        .sort_values(["ticker", "date"])
    )

    agg["news_count_log1p"] = np.log1p(agg["news_count"])
    agg["sent_imbalance"] = agg["sent_pos"] - agg["sent_neg"]
    return agg
