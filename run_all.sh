#!/usr/bin/env bash
# Reproduce everything: EDA -> backtest -> final model + predictions -> scorer -> PDF report.
set -euo pipefail
cd "$(dirname "$0")"
python -m src.eda
python -m src.validate
python -m src.train
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m src.report
