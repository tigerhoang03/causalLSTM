from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    artifacts = Path("artifacts")
    summary_path = artifacts / "train_summary.json"

    if not summary_path.exists():
        raise FileNotFoundError(
            "No train summary found. Run training first: python scripts/run_train.py --config configs/default.yaml"
        )

    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    print("Loaded training summary")
    print(json.dumps(summary, indent=2))

    # Placeholder for expanded evaluation:
    # - temporal walk-forward backtest
    # - calibration curves
    # - confusion by regime/sector
    # - causal stress tests under intervention proxies


if __name__ == "__main__":
    main()
