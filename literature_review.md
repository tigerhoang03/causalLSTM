# Literature Review

## Scope note
I found and read all files in `/home/andrew-hoang/Desktop/causalLSTM/papers`.
I could not find a `/notes` directory at `/home/andrew-hoang/Desktop/causalLSTM/notes` or absolute `/notes`.

## 1) The Causal-Neural Connection: Expressiveness, Learnability, and Inference (arXiv:2107.00793v3)

- **Goal**: Show the gap between neural expressiveness and causal learnability, then build a neural causal model (NCM) framework that can both decide identifiability and estimate causal effects.
- **Data used**: Primarily synthetic data generated from known SCMs; experiments report 8 SCM graph patterns (e.g., backdoor/frontdoor/IV-style identifiable and non-identifiable cases), with observational data used to test identifiability decisions and effect estimation.
- **Modeling idea**: Represent structural equations with neural components while enforcing graph-structured constraints. Train two constrained models to minimize/maximize a target causal query under observational fit; if the two values match, declare identifiable.
- **Useful for your project**:
  - Strong conceptual foundation for why sequence models alone do not guarantee valid intervention answers.
  - Practical recipe for identifiability-aware training before effect estimation.
  - Clear separation of tasks: observational fit vs causal query stability.
- **Weak or hard to implement**:
  - Requires causal graph assumptions up front (or separate graph learning).
  - Optimization includes constrained objectives and dual min/max search, which can be unstable and expensive.
  - Reported mostly on synthetic/low-dimensional settings; scaling to high-dimensional financial text/time-series pipelines is nontrivial.

## 2) Relating Graph Neural Networks to Structural Causal Models (arXiv:2109.04173v3)

- **Goal**: Build a theoretical bridge between SCMs and GNNs, then propose an interventional variational graph autoencoder (iVGAE) for causal identification/estimation.
- **Data used**: Simulated SCM benchmarks and the ASIA benchmark graph (real-world-inspired canonical probabilistic benchmark); emphasis is more theoretical than dataset-heavy.
- **Modeling idea**: Encode causal structure as graph inductive bias inside a VAE/GNN pipeline; perform intervention-aware inference through modified variational objectives.
- **Useful for your project**:
  - Good if your project needs explicit graph-structured inductive bias.
  - Useful template for combining generative latent-variable modeling with intervention semantics.
  - Reinforces identifiability framing from the NCM paper in a graph-neural form.
- **Weak or hard to implement**:
  - Heavily theory-oriented; implementation details are limited in the main text.
  - Requires causal graph design and careful intervention encoding in GNN modules.
  - May add significant engineering complexity without clear gains over simpler baselines unless graph structure is truly central.

## 3) Predicting Stock Prices with FinBERT-LSTM: Integrating News Sentiment Analysis (arXiv:2407.16150v1)

- **Goal**: Improve short-term stock closing-price prediction by combining financial-news sentiment (FinBERT) with time-series price modeling (LSTM).
- **Data used**:
  - Financial news: Benzinga articles (2009-02-15 to 2020-06-12), reported total 843,062 records.
  - Market data: NASDAQ-100 stock data plus Yahoo Finance pricing.
  - Split: train/validation/test with per-stock stratified splits (reported 609,113 / 107,490 / 126,459 after staged splitting).
- **Modeling idea**: Convert news into 3 sentiment probabilities (positive/neutral/negative), combine with prior 8-day price history, and feed into a 3-layer LSTM. Compare against price-only LSTM and DNN.
- **Useful for your project**:
  - Directly relevant pipeline for sentiment + sequence forecasting.
  - Concrete feature engineering pattern: daily sentiment aggregation + rolling window price features.
  - Practical baseline metrics and ablation (FinBERT-LSTM vs LSTM vs DNN).
- **Weak or hard to implement**:
  - Mostly predictive, not causal; susceptible to leakage/confounding and regime shifts.
  - The reported gain over price-only LSTM is modest.
  - Evaluation setup details (e.g., strict temporal split handling, ticker leakage controls, transaction-cost relevance) are not deeply documented.

## 4) Explainable Sentiment Analysis for Financial News and Market Prediction (IJAIRI 2025, pp. 486–495)

- **Goal**: Compare BERT/RoBERTa/FinBERT for financial sentiment and relate sentiment scores to next-day market returns with explainability (SHAP/LIME).
- **Data used**:
  - Financial PhraseBank, FiQA-2018, and custom-scraped financial articles (2018–2023).
  - News sources described as Bloomberg/Reuters/Yahoo Finance with S&P 500 movement alignment.
- **Modeling idea**: Transformer-based sentiment classification + regression/correlation to next-day returns; interpret token-level influence using SHAP and local behavior with LIME.
- **Useful for your project**:
  - Good blueprint for explainability layer on top of sentiment models.
  - Useful vocabulary-level diagnostics for debugging domain sentiment behavior.
  - Supports the practical value of finance-domain pretraining (FinBERT).
- **Weak or hard to implement**:
  - Methodological detail is fairly high-level; reproducibility is limited from the paper text alone.
  - Causal claims should be treated carefully (correlation/regression is not intervention-level evidence).
  - Dataset construction and alignment procedures are not deeply specified in the extracted text.

## Cross-paper takeaway for your project

- Use the **causal papers (2107.00793, 2109.04173)** for framework discipline: identifiability, structural assumptions, and intervention semantics.
- Use the **financial papers (2407.16150, IJAIRI 2025)** for practical modeling components: FinBERT sentiment extraction, temporal aggregation, LSTM forecasting, and explainability.
- If your project aims for **causal claims**, do not stop at predictive accuracy; add explicit assumptions/tests for identifiability and robustness.
