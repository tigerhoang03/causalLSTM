from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from causal_stock.data.schemas import GRAPH_COLUMNS, MARKET_COLUMNS, NEWS_COLUMNS


def download_market_data_api(start_date: str, end_date: str, tickers: list[str]) -> pd.DataFrame:
    """Placeholder for production connector (e.g., Polygon, AlphaVantage, Bloomberg)."""
    raise NotImplementedError("Hook up real market data API here.")


def download_news_data_api(start_date: str, end_date: str, tickers: list[str]) -> pd.DataFrame:
    """Placeholder for production connector (e.g., Benzinga, RavenPack, Refinitiv)."""
    raise NotImplementedError("Hook up real news data API here.")


def build_ticker_graph_from_external_source(tickers: list[str]) -> pd.DataFrame:
    """Placeholder for external graph source (sector/supply-chain/correlation edges)."""
    raise NotImplementedError("Hook up real ticker-graph construction logic here.")


def _generate_mock_market() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2016-01-01", "2020-12-31", freq="B")
    tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"]
    records: list[dict[str, object]] = []

    for t in tickers:
        px = 100 + np.cumsum(rng.normal(0, 1, len(dates)))
        vol = rng.integers(100_000, 1_000_000, size=len(dates))
        mkt = rng.normal(0, 0.01, len(dates))
        vix = 20 + rng.normal(0, 2, len(dates))
        sec = rng.normal(0, 0.012, len(dates))

        for i, d in enumerate(dates):
            open_px = px[i] * (1 + rng.normal(0, 0.002))
            close_px = px[i]
            high_px = max(open_px, close_px) * (1 + abs(rng.normal(0, 0.003)))
            low_px = min(open_px, close_px) * (1 - abs(rng.normal(0, 0.003)))
            records.append(
                {
                    "date": d,
                    "ticker": t,
                    "open": float(open_px),
                    "high": float(high_px),
                    "low": float(low_px),
                    "close": float(close_px),
                    "volume": int(vol[i]),
                    "market_return": float(mkt[i]),
                    "vix": float(vix[i]),
                    "sector_return": float(sec[i]),
                }
            )

    return pd.DataFrame(records, columns=MARKET_COLUMNS)


def _generate_mock_news() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.date_range("2016-01-01", "2020-12-31", freq="B")
    tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"]
    sample_headlines = [
        "Company beats earnings estimates",
        "Regulatory approval announced",
        "Analyst downgrade on valuation concerns",
        "New product launch gains traction",
        "Guidance cut amid macro uncertainty",
    ]

    rows: list[dict[str, object]] = []
    for d in dates:
        for t in tickers:
            n = rng.integers(0, 4)
            for _ in range(n):
                headline = sample_headlines[int(rng.integers(0, len(sample_headlines)))]
                rows.append(
                    {
                        "timestamp": pd.Timestamp(d) + pd.Timedelta(minutes=int(rng.integers(0, 390))),
                        "date": d,
                        "ticker": t,
                        "headline": headline,
                        "source": "mock_wire",
                    }
                )

    return pd.DataFrame(rows, columns=NEWS_COLUMNS)


def _generate_mock_graph() -> pd.DataFrame:
    tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA"]
    edges = []
    for i, src in enumerate(tickers):
        for j, dst in enumerate(tickers):
            if i == j:
                continue
            weight = 0.5 if (i + j) % 2 == 0 else 0.2
            edges.append({"src_ticker": src, "dst_ticker": dst, "weight": weight})
    return pd.DataFrame(edges, columns=GRAPH_COLUMNS)


def load_or_mock_data(
    market_csv: str | Path,
    news_csv: str | Path,
    graph_edges_csv: str | Path,
    use_mock_if_missing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    market_path = Path(market_csv)
    news_path = Path(news_csv)
    graph_path = Path(graph_edges_csv)

    if market_path.exists() and news_path.exists() and graph_path.exists():
        market_df = pd.read_csv(market_path)
        news_df = pd.read_csv(news_path)
        graph_df = pd.read_csv(graph_path)
    elif use_mock_if_missing:
        market_df = _generate_mock_market()
        news_df = _generate_mock_news()
        graph_df = _generate_mock_graph()
    else:
        raise FileNotFoundError("Missing required data files and mock mode is disabled.")

    return market_df, news_df, graph_df
