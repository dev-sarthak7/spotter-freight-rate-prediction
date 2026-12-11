"""Exploratory data analysis.

Run from the repo root:  python -m src.eda
Writes figures to reports/figures/ and a text summary to reports/eda_summary.md.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, LANE, REPORTS_DIR, TARGET, TRAIN_PATH, VALIDATION_PATH

INK, ACCENT, MUTED, BAD = "#1F2A30", "#064A56", "#9DAFB3", "#C0392B"


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E9EA", linewidth=0.8)


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_PATH, parse_dates=["date"])
    val = pd.read_csv(VALIDATION_PATH, parse_dates=["date"])
    train["rpm"] = train[TARGET] / train["distance"]
    lane_median = train.groupby(LANE)["rpm"].transform("median")
    train["rpm_vs_lane"] = train["rpm"] / lane_median
    train["week"] = train["date"].dt.to_period("W").dt.start_time
    val["week"] = val["date"].dt.to_period("W").dt.start_time
    return train, val


def data_quality(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, df in [("train_test", train), ("validation", val)]:
        rows.append({
            "file": name,
            "rows": len(df),
            "date_range": f"{df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d}",
            "missing_weight": int(df.weight.isna().sum()),
            "negative_weight": int((df.weight < 0).sum()),
            "weight_at_cap_47500": int((df.weight.abs() == 47_500).sum()),
            "missing_market_index": int(df.market_index.isna().sum()),
            "distance_at_floor_70": int((df.distance == 70).sum()),
        })
    rows[0]["rate_outliers_2x_from_lane"] = int(((train.rpm_vs_lane > 2) | (train.rpm_vs_lane < 0.5)).sum())
    rows[1]["rate_outliers_2x_from_lane"] = "n/a (no labels)"
    return pd.DataFrame(rows).set_index("file").astype(str)


def fig_coverage(train, val):
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
    for df, label, color in [(train, "train_test (labeled)", ACCENT), (val, "validation (to predict)", BAD)]:
        daily = df.groupby("date").size()
        ax.bar(daily.index, daily.values, width=1, color=color, label=label)
    ax.legend(frameon=False)
    ax.set_ylabel("loads / day")
    _style(ax, "Train covers Jan-Oct 2025, validation is Nov-Dec -> split must be time-based")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "01_date_coverage.png"); plt.close(fig)


def fig_rate_outliers(train):
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ratio = train.rpm_vs_lane.clip(0.1, 10)
    bins = np.logspace(np.log10(0.1), np.log10(10), 120)
    ax.hist(ratio, bins=bins, color=ACCENT)
    ax.hist(ratio[(ratio > 2) | (ratio < 0.5)], bins=bins, color=BAD, label="flagged as corrupted labels")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axvline(0.5, color=MUTED, ls="--"); ax.axvline(2, color=MUTED, ls="--")
    ax.set_xlabel("rate per mile / lane median rate per mile (log scale)")
    ax.legend(frameon=False)
    _style(ax, "~1.4% of rates sit 2-6x away from their lane's typical rate")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "02_rate_outliers.png"); plt.close(fig)


def fig_quote_signal(train, val):
    clean = train[(train.rpm_vs_lane < 2) & (train.rpm_vs_lane > 0.5)]
    corr_rate = clean.groupby("week").apply(
        lambda g: np.corrcoef(g.quote_signal, np.log(g.rpm))[0, 1], include_groups=False)
    # validation has no labels, so use distance as a proxy: in train, corr(qs, distance)
    # mirrors the sign of corr(qs, rate) because rate-per-mile falls with distance.
    corr_dist_train = train.groupby("week").apply(
        lambda g: np.corrcoef(g.quote_signal, g.distance)[0, 1], include_groups=False)
    corr_dist_val = val.groupby("week").apply(
        lambda g: np.corrcoef(g.quote_signal, g.distance)[0, 1], include_groups=False)
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=150)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(corr_rate.index, corr_rate.values, color=ACCENT, lw=2.2, marker="o", ms=3,
            label="corr(quote_signal, log rate/mile) - train")
    ax.plot(corr_dist_train.index, corr_dist_train.values, color=MUTED, lw=1.5, ls="--",
            label="corr(quote_signal, distance) - train")
    ax.plot(corr_dist_val.index, corr_dist_val.values, color=BAD, lw=2.2, marker="o", ms=3,
            label="corr(quote_signal, distance) - validation")
    ax.set_ylim(-1, 1); ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax, "quote_signal flips sign every few weeks and is pure noise in Nov-Dec -> dropped")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "03_quote_signal_regimes.png"); plt.close(fig)
    return corr_rate, corr_dist_val


def fig_market_index(train, val):
    clean = train[(train.rpm_vs_lane < 2) & (train.rpm_vs_lane > 0.5)]
    wk = clean.groupby("week").agg(mi=("market_index", "mean"), rel=("rpm_vs_lane", "median"))
    vmi = val.groupby("week").market_index.mean()
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=150)
    ax.plot(wk.index, wk.mi, color=ACCENT, lw=2.2, label="market_index (train)")
    ax.plot(vmi.index, vmi.values, color=BAD, lw=2.2, label="market_index (validation)")
    ax.set_ylabel("market_index")
    ax2 = ax.twinx()
    ax2.plot(wk.index, wk.rel, color=INK, lw=1.5, ls="--", label="rate vs lane median (train)")
    ax2.set_ylabel("rate / lane median")
    ax2.spines[["top"]].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper right")
    _style(ax, "Rates track market_index until July, then decouple: same index in Jan and Sep, ~5% different rates")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "04_market_index_drift.png"); plt.close(fig)


def fig_weight(train):
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=150)
    ax.hist(train.weight.dropna(), bins=150, color=ACCENT)
    ax.set_xlabel("weight (lb)")
    _style(ax, "Weight: negative values (sign errors), a spike at the 47,500 cap, and missing rows")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "05_weight_issues.png"); plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train, val = load()
    dq = data_quality(train, val)
    fig_coverage(train, val)
    fig_rate_outliers(train)
    corr_rate, corr_val = fig_quote_signal(train, val)
    fig_market_index(train, val)
    fig_weight(train)

    equip = train.groupby("equipment").rpm.median().round(3)
    summary = [
        "# EDA summary\n",
        "## Data quality\n", "```", dq.T.to_string(), "```\n",
        "## Median rate per mile by equipment\n", "```", equip.to_string(), "```\n",
        "## quote_signal\n",
        f"- Weekly corr with log rate/mile ranges from {corr_rate.min():.2f} to {corr_rate.max():.2f} (sign flips).",
        f"- In validation weeks, |corr(quote_signal, distance)| <= {corr_val.abs().max():.2f}: no usable signal.\n",
        "## Lanes\n",
        f"- {train.pickup.nunique()} cities, {train.groupby(LANE).ngroups} directed lanes.",
    ]
    (REPORTS_DIR / "eda_summary.md").write_text("\n".join(summary))
    print(dq.T.to_string())
    print(f"\nFigures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
