# Causal Stock Movement Prototype

Research prototype for **next-day binary movement prediction (up/down)** with three branches:
- temporal market branch (LSTM),
- sentiment branch (FinBERT-ready aggregated features),
- structural/causal branch (graph-constrained latent layer + identifiability diagnostic).

This scaffold implements the **medium-complexity architecture** from `literature_review.md` as a clean `src/` Python project with placeholders for real market/news APIs.

## Project Structure

```text
.
├── requirements.txt
├── README.md
├── configs
│   └── default.yaml
├── scripts
│   ├── run_train.py
│   └── run_evaluate.py
└── src
    └── causal_stock
        ├── __init__.py
        ├── config.py
        ├── data
        │   ├── __init__.py
        │   ├── ingestion.py
        │   └── schemas.py
        ├── features
        │   ├── __init__.py
        │   ├── market.py
        │   └── sentiment.py
        ├── causal
        │   ├── __init__.py
        │   └── graph.py
        ├── models
        │   ├── __init__.py
        │   └── predictor.py
        ├── training
        │   ├── __init__.py
        │   └── train.py
        └── evaluation
            ├── __init__.py
            └── evaluate.py
```

## Quick Start

1. Create environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Train (uses mock data if real data paths are absent):

```bash
python scripts/run_train.py --config configs/default.yaml
```

3. Evaluate:

```bash
python scripts/run_evaluate.py --config configs/default.yaml
```

## Data Inputs (Expected)

- Market panel data: ticker-day OHLCV + benchmark confounders (`market_return`, `vix`, `sector_return`).
- News data: ticker-day aligned headlines/articles with timestamps.
- Optional graph edges: ticker relationships (sector/supply chain/correlation).

The ingestion module provides placeholders for:
- `download_market_data_api(...)`
- `download_news_data_api(...)`
- `build_ticker_graph_from_external_source(...)`

## Model Summary

- **Temporal branch**: LSTM over rolling market windows.
- **Sentiment branch**: MLP over aggregated FinBERT-style sentiment features.
- **Causal/structural layer**:
  - graph-constrained message aggregation from ticker adjacency,
  - structural latent transform with an adjacency mask between latent factors.
- **Fusion head**: binary classifier for next-day movement.

## Identifiability Diagnostic (Prototype)

During training, a lightweight dual-head causal gap diagnostic estimates instability of treatment effect estimates under constrained perturbations. This is not a formal do-calculus solver, but a practical guardrail aligned with the literature review.

## What is Placeholder vs Real

Already scaffolded:
- full code structure,
- train/eval pipeline,
- synthetic fallback data generation,
- model/training loop and metrics,
- graph/structural layers.

Still needed for production-grade research:
- real historical market/news datasets and point-in-time alignment,
- FinBERT embedding extraction on actual text corpus,
- validated ticker relation graph,
- leakage-safe temporal split and backtesting protocol,
- stronger causal identification tests and robustness studies.
