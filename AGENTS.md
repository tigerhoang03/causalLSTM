# Project goal
Build a causal stock prediction research prototype that combines causal machine learning, sentiment analysis, and lstm for next day prediction of price movement either being up or down.

# What this project should do
- Ingest market, macro, and news/sentiment data, where news is either  structured or unstructured news.
- Encode causal relationships such as:
  - rate hikes -> bond yields up -> growth stocks pressured
  - oil shock -> inflation pressure -> sector rotation
  - earnings surprise -> implied future cash flow changes -> repricing
- Use papers in /papers as design references combining the research
- Use the same datasets as listed in the papers, if more are needed make sure to confirm first with user before coding
- Prefer interpretable modules over black-box complexity
- Keep code modular and simple
- create a readme that tracks all changes in detail (you can exclude the actual syntactic change of the code, as github will track that) 

# Constraints
- Python project
- Use clear folder structure
- Create reproducible environment
- Add README
- Add tests for data pipeline pieces
- Do not invent claims about paper results; cite which file each design idea came from
- If uncertain, first summarize the papers and propose an architecture before coding
