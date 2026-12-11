"""Model definition shared by validation and final training."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, TARGET
from src.data import FEATURES

# Modest, regularised settings. The target is log(rate): rates span ~$150 to ~$9,000,
# and errors in freight pricing are naturally proportional (5% off matters on any load).
LGBM_PARAMS = dict(
    objective="regression",
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    verbose=-1,
)


# Freight prices drift, so recent loads are more relevant. Each row is weighted
# 0.5 ** (age_in_days / HALF_LIFE_DAYS). 120 days improved all three backtest folds.
HALF_LIFE_DAYS = 120


class RateModel:
    def __init__(self, features: list[str] = FEATURES, half_life_days: float | None = HALF_LIFE_DAYS, **params):
        self.features = features
        self.half_life_days = half_life_days
        self.model = lgb.LGBMRegressor(**{**LGBM_PARAMS, **params})

    def fit(self, df: pd.DataFrame) -> "RateModel":
        weight = None
        if self.half_life_days:
            age = (df["date"].max() - df["date"]).dt.days.to_numpy()
            weight = 0.5 ** (age / self.half_life_days)
        self.model.fit(df[self.features], np.log(df[TARGET]), sample_weight=weight)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model.predict(df[self.features]))
