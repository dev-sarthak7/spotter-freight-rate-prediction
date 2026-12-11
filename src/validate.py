"""Time-based backtest of the model against baselines.

Run from the repo root:  python -m src.validate
Writes reports/validation_results.csv and reports/figures/06_backtest.png.

Why a time-based split: train_test.csv covers Jan-Oct 2025 and the loads we must predict
are Nov-Dec 2025. So every fold trains on the past and tests on the next two months,
exactly like production. A random K-fold split is also run for comparison: it mixes all seasons together,
so it neither reflects the time gap nor the unseen cities we face in Nov-Dec.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.config import FIGURES_DIR, LANE, RANDOM_STATE, REPORTS_DIR, TARGET, TRAIN_PATH
from src.data import Preprocessor, load_csv
from src.model import RateModel

# (train before, test from, test until) - each test window is two months, like Nov-Dec.
FOLDS = [
    ("2025-05-01", "2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-09-01", "2025-11-01"),
]
FINAL = "5. FINAL: #4 + recency weighting"
NAIVE_FEATURES = ["pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
                  "distance", "equipment", "weight", "day_of_week", "market_index", "quote_signal"]


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    err = np.abs(p - y)
    return {"MAE": err.mean(), "MAPE_%": 100 * (err / y).mean(), "RMSE": np.sqrt(((p - y) ** 2).mean())}


def score(name: str, fold: str, test: pd.DataFrame, pred: np.ndarray, rows: list) -> None:
    y = test[TARGET].to_numpy()
    clean = ~test["is_outlier"].to_numpy()
    rows.append({"model": name, "fold": fold, "scope": "all rows", **metrics(y, pred)})
    rows.append({"model": name, "fold": fold, "scope": "clean rows", **metrics(y[clean], pred[clean])})


def baseline_equipment_rpm(train, test):
    rpm = (train[TARGET] / train["distance"]).groupby(train["equipment"], observed=True).median()
    return test["equipment"].map(rpm).astype(float).to_numpy() * test["distance"].to_numpy()


def baseline_lane_rpm(train, test):
    rpm = train[TARGET] / train["distance"]
    keys = LANE + ["equipment"]
    lane = rpm.groupby([train[k].astype(str) for k in keys]).median().rename("lane_rpm")
    joined = test[keys].astype(str).join(lane, on=keys)["lane_rpm"]
    return joined.fillna(pd.Series(baseline_equipment_rpm(train, test) / test["distance"].to_numpy(),
                                   index=test.index)).to_numpy() * test["distance"].to_numpy()


def naive_gbm(train_raw, test_raw):
    """What you get without the data work: every column, city IDs, raw labels."""
    def prep(df):
        out = df.copy()
        out["day_of_week"] = out["date"].dt.dayofweek
        for c in ["pickup", "delivery", "equipment"]:
            out[c] = pd.Categorical(out[c], categories=sorted(train_raw[c].unique()))
        return out
    return RateModel(features=NAIVE_FEATURES, half_life_days=None).fit(prep(train_raw)).predict(prep(test_raw))


def run() -> pd.DataFrame:
    raw = load_csv(TRAIN_PATH)
    rows: list = []

    for cutoff, start, end in FOLDS:
        fold = f"test {start[:7]}..{end[:7]}"
        train_raw = raw[raw.date < cutoff]
        test_raw = raw[(raw.date >= start) & (raw.date < end)]
        prep = Preprocessor().fit(train_raw)
        train, test = prep.transform(train_raw), prep.transform(test_raw)
        train = train[~prep.flag_rate_outliers(train)]
        # Outliers in the test window are flagged with a full-data lane median, only for reporting.
        test["is_outlier"] = Preprocessor().fit(raw).flag_rate_outliers(test).to_numpy()

        score("1. equipment median $/mile", fold, test, baseline_equipment_rpm(train, test), rows)
        score("2. lane median $/mile", fold, test, baseline_lane_rpm(train, test), rows)
        score("3. naive LightGBM (all columns, raw labels)", fold, test, naive_gbm(train_raw, test_raw), rows)
        score("4. LightGBM cleaned, stable features", fold, test,
              RateModel(half_life_days=None).fit(train).predict(test), rows)
        score(FINAL, fold, test, RateModel().fit(train).predict(test), rows)
        print(f"done: {fold}")

    # Cold start: hide 8 random cities from training, test on loads that touch them
    # (mirrors the 8 unseen cities in validation.csv).
    rng = np.random.default_rng(RANDOM_STATE)
    cities = np.array(sorted(raw.pickup.unique()))
    for i in range(3):
        hidden = rng.choice(cities, 8, replace=False)
        touch = raw.pickup.isin(hidden) | raw.delivery.isin(hidden)
        train_raw = raw[(raw.date < "2025-09-01") & ~touch]
        test_raw = raw[(raw.date >= "2025-09-01") & touch]
        prep = Preprocessor().fit(train_raw)
        train, test = prep.transform(train_raw), prep.transform(test_raw)
        train = train[~prep.flag_rate_outliers(train)]
        test["is_outlier"] = Preprocessor().fit(raw).flag_rate_outliers(test).to_numpy()
        fold = f"unseen cities #{i + 1}"
        score("3. naive LightGBM (all columns, raw labels)", fold, test, naive_gbm(train_raw, test_raw), rows)
        score(FINAL, fold, test, RateModel().fit(train).predict(test), rows)
    print("done: unseen-city folds")

    # Random K-fold, shown only to illustrate why it would be misleading here.
    prep = Preprocessor().fit(raw)
    data = prep.transform(raw)
    data["is_outlier"] = prep.flag_rate_outliers(data).to_numpy()
    for k, (a, b) in enumerate(KFold(3, shuffle=True, random_state=RANDOM_STATE).split(data)):
        train, test = data.iloc[a], data.iloc[b]
        fold = f"random k-fold #{k + 1}"
        score("3. naive LightGBM (all columns, raw labels)", fold, test, naive_gbm(raw.iloc[a], raw.iloc[b]), rows)
        score(FINAL, fold, test, RateModel().fit(train[~train.is_outlier]).predict(test), rows)
    print("done: random k-fold")
    return pd.DataFrame(rows)


def plot(results: pd.DataFrame) -> None:
    timed = results[results.fold.str.startswith("test") & (results.scope == "clean rows")]
    table = timed.pivot_table(index="fold", columns="model", values="MAPE_%")
    colors = ["#C9D3D5", "#9DAFB3", "#D98880", "#5E9AA4", "#064A56"]
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    width = 0.16
    x = np.arange(len(table))
    for i, (col, color) in enumerate(zip(table.columns, colors)):
        bars = ax.bar(x + (i - 2) * width, table[col], width, label=col, color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    ax.set_xticks(x, table.index)
    ax.set_ylabel("MAPE % (clean rows)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Time-based backtest: train on the past, predict the next two months",
                 loc="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_backtest.png")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = run()
    results.round(3).to_csv(REPORTS_DIR / "validation_results.csv", index=False)
    plot(results)
    results["group"] = np.select(
        [results.fold.str.startswith("test"), results.fold.str.startswith("unseen")],
        ["time folds", "unseen cities"], "random k-fold")
    summary = results.groupby(["group", "scope", "model"])[["MAE", "MAPE_%", "RMSE"]].mean().round(2)
    print("\n" + summary.to_string())


if __name__ == "__main__":
    main()
