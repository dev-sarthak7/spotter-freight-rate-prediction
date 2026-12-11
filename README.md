# Freight Rate Prediction

Predicts `posted_rate` for truckload freight. Trained on Jan-Oct 2025 loads, predicting the
12,000 Nov-Dec 2025 loads in `data/validation.csv`. Built for the Spotter Machine Learning Engineer assessment.

**Report:** [`reports/Freight_Rate_Report.pdf`](reports/Freight_Rate_Report.pdf)
&nbsp;|&nbsp; **Predictions:** [`validation_predictions.csv`](validation_predictions.csv)
&nbsp;|&nbsp; **December chart:** [`scorer_results/candidate_december.png`](scorer_results/candidate_december.png)

## Results

Time-based backtest: train on everything before a cutoff, predict the next two months.
MAPE on clean rows (corrupted labels excluded):

| Model | May-Jun | Jul-Aug | Sep-Oct | Mean | Unseen cities |
|---|---|---|---|---|---|
| Equipment median $/mile | 8.99% | 7.96% | 8.09% | 8.35% | - |
| Lane median $/mile | 6.75% | 4.33% | 3.77% | 4.95% | - |
| Naive LightGBM (all columns, raw labels) | 4.97% | 4.01% | 4.85% | 4.61% | 5.88% |
| LightGBM, cleaned, stable features | 5.70% | 2.27% | 1.89% | 3.29% | - |
| **Final: + recency weighting** | **5.38%** | **2.25%** | **1.80%** | **3.14%** | **2.08%** |

## Key findings

| Finding | Decision |
|---|---|
| Train is Jan-Oct, validation is Nov-Dec | Rolling-origin time split, never random K-fold |
| `quote_signal` flips its link with rate every few weeks; pure noise in Nov-Dec | Dropped |
| `market_index` tracks rates until July, then decouples | Dropped |
| 8 validation cities (12.1% of rows) never appear in training | Geography features instead of city IDs |
| 672 rates (1.4%) are 2-6x off their lane's typical rate | Removed from training |
| Negative (292) and missing (300) weights | Absolute value / equipment median, plus flag columns |

Charts for each finding are in [`reports/figures/`](reports/figures/).

## Setup

Python 3.10+.

```bash
git clone https://github.com/dev-sarthak7/spotter-freight-rate-prediction.git
cd spotter-freight-rate-prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> **macOS:** LightGBM needs OpenMP. Run `brew install libomp` first, or `import lightgbm` fails with
> `Library not loaded: @rpath/libomp.dylib`.

## Run

Everything, in order (about 1-2 minutes):

```bash
bash run_all.sh
```

Or step by step:

| Command | What it does | Output |
|---|---|---|
| `python -m src.eda` | Data-quality audit and feature-stability charts | `reports/eda_summary.md`, `reports/figures/01-05` |
| `python -m src.data` | Self-check of cleaning and features | printed summary |
| `python -m src.validate` | Backtest vs baselines, unseen-city test | `reports/validation_results.csv`, `reports/figures/06_backtest.png` |
| `python -m src.train` | Final model on all clean data, both prediction files | `validation_predictions.csv`, `data/december_chart_inputs.csv` |
| `python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv` | Provided scorer | `scorer_results/candidate_december.png` |
| `python -m src.report` | Builds the PDF from the outputs above | `reports/Freight_Rate_Report.pdf` |

## Project layout

```
data/                  provided CSVs (december_chart_inputs.csv gets its predicted_rate filled)
src/config.py          paths and constants
src/eda.py             exploration and data-quality figures
src/data.py            leak-safe Preprocessor: cleaning, outlier flags, geography features
src/model.py           LightGBM on log(rate) with recency weighting
src/validate.py        rolling-origin backtest, baselines, unseen-city folds
src/train.py           final training and prediction files
src/report.py          PDF report builder
score.py               provided by Spotter, unmodified
```

## Model

LightGBM regressor on `log(posted_rate)`. Freight pricing errors are proportional, and log space
stabilises variance across $150-$9,000 loads. 13 features: equipment, pickup/delivery coordinates,
route miles, straight-line miles, circuity, bearing, weight, two weight-repair flags, and day of week.
Training rows are weighted `0.5 ** (age_days / 120)` so recent prices count more.

All cleaning statistics are fitted on training rows only (`Preprocessor.fit`), so the backtest has
no look-ahead leakage.

## Limitations

- Only 10 months of history, so there are no holiday or yearly seasonal effects (Christmas is predicted like a normal week).
- No forecast of market-level shifts. In the May-Jun fold, rising rates were partly tracked by `market_index`.
- Point estimates only; quantile models would give a price range per load.
