"""Loading, cleaning and feature engineering.

Every statistic used for cleaning (weight medians, lane rate medians, category levels)
is learned with `fit()` on training rows only, then applied with `transform()`.
That keeps the time-based backtest honest: nothing from the future leaks into the past.

Self-check from the repo root:  python -m src.data
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import LANE, TARGET, TRAIN_PATH, VALIDATION_PATH

# Features the model uses.
# - quote_signal and market_index are excluded: unstable over time (see EDA figures 03 and 04).
# - pickup/delivery city names are excluded: 8 cities in validation never appear in training.
#   Geography (coordinates, distance, circuity, bearing) generalises to unseen cities; IDs do not.
CATEGORICAL = ["equipment"]
NUMERIC = [
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "straight_line_miles", "circuity", "bearing",
    "weight", "weight_missing", "weight_was_negative", "day_of_week",
]
FEATURES = CATEGORICAL + NUMERIC
DROPPED = ["quote_signal", "market_index", "pickup", "delivery"]
EARTH_RADIUS_MILES = 3958.8

WEIGHT_CAP = 47_500
OUTLIER_LOW, OUTLIER_HIGH = 0.5, 2.0  # rate/mile vs lane median; outside = corrupted label


def load_csv(path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"], **kwargs)


@dataclass
class Preprocessor:
    weight_median_: dict = field(default_factory=dict)
    known_cities_: set = field(default_factory=set)
    lane_rpm_median_: pd.Series | None = None
    categories_: dict = field(default_factory=dict)

    def fit(self, train: pd.DataFrame) -> "Preprocessor":
        weight = train["weight"].abs()
        self.weight_median_ = weight.groupby(train["equipment"]).median().to_dict()
        self.weight_median_["__all__"] = float(weight.median())
        rpm = train[TARGET] / train["distance"]
        self.lane_rpm_median_ = rpm.groupby([train[c] for c in LANE]).median()
        self.categories_ = {c: sorted(train[c].dropna().unique()) for c in CATEGORICAL}
        self.known_cities_ = set(train["pickup"]) | set(train["delivery"])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        # Weight: negative values are sign errors (the magnitudes look normal), missing
        # values are filled with the equipment median and flagged.
        out["weight_was_negative"] = (out["weight"] < 0).astype(int)
        out["weight_missing"] = out["weight"].isna().astype(int)
        out["weight"] = out["weight"].abs()
        fill = out["equipment"].map(self.weight_median_).fillna(self.weight_median_["__all__"])
        out["weight"] = out["weight"].fillna(fill).clip(upper=WEIGHT_CAP)
        out["day_of_week"] = out["date"].dt.dayofweek
        # Geography: great-circle miles, road circuity (route miles / straight-line miles)
        # and travel direction. These describe any lane, including ones never seen before.
        lat1, lon1, lat2, lon2 = (np.radians(out[c]) for c in
                                  ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"])
        a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        out["straight_line_miles"] = 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))
        out["circuity"] = out["distance"] / out["straight_line_miles"].clip(lower=1.0)
        out["bearing"] = np.degrees(np.arctan2(lon2 - lon1, lat2 - lat1))
        for c in CATEGORICAL:
            out[c] = pd.Categorical(out[c], categories=self.categories_[c])
        return out

    def unseen_city_mask(self, df: pd.DataFrame) -> pd.Series:
        """True for rows whose pickup or delivery city never appears in training."""
        return ~(df["pickup"].isin(self.known_cities_) & df["delivery"].isin(self.known_cities_))

    def flag_rate_outliers(self, df: pd.DataFrame) -> pd.Series:
        """True for rows whose rate/mile is >2x or <0.5x the lane median (corrupted labels)."""
        rpm = df[TARGET] / df["distance"]
        idx = pd.MultiIndex.from_frame(df[LANE].astype(str))
        lane_median = self.lane_rpm_median_.reindex(idx).to_numpy()
        ratio = rpm.to_numpy() / lane_median
        flag = (ratio > OUTLIER_HIGH) | (ratio < OUTLIER_LOW)
        return pd.Series(np.where(np.isnan(ratio), False, flag), index=df.index)


def main() -> None:
    train = load_csv(TRAIN_PATH)
    val = load_csv(VALIDATION_PATH)
    prep = Preprocessor().fit(train)
    t, v = prep.transform(train), prep.transform(val)
    outliers = prep.flag_rate_outliers(train)
    print(f"train rows: {len(t):,} | flagged rate outliers: {outliers.sum():,} ({outliers.mean():.2%})")
    print(f"weights negative->fixed: {t.weight_was_negative.sum()} | missing->filled: {t.weight_missing.sum()}")
    print(f"features ({len(FEATURES)}): {FEATURES}")
    print(f"dropped: {DROPPED}")
    unseen = prep.unseen_city_mask(val)
    print(f"validation rows touching a city never seen in training: {unseen.sum():,} ({unseen.mean():.1%})")
    for name, frame in [("train", t), ("validation", v)]:
        nulls = int(frame[FEATURES].isna().sum().sum())
        neg = int((frame["weight"] < 0).sum())
        assert nulls == 0 and neg == 0, f"{name}: {nulls} nulls, {neg} negative weights"
    print("OK: no missing features and no negative weights in train or validation")


if __name__ == "__main__":
    main()
