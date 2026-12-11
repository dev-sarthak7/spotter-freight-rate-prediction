"""Train the final model on all labeled data and write both prediction files.

Run from the repo root:  python -m src.train
Outputs:
  validation_predictions.csv          load_id,predicted_rate for all 12,000 validation loads
  data/december_chart_inputs.csv      predicted_rate column filled in (other columns untouched)
  models/rate_model.txt               the trained LightGBM booster
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DECEMBER_PATH, MODELS_DIR, ROOT, TEMPLATE_PATH, TRAIN_PATH, VALIDATION_PATH
from src.data import Preprocessor, load_csv
from src.model import RateModel

OUTPUT_PATH = ROOT / "validation_predictions.csv"


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One lat/lon per city, collected from pickup and delivery columns."""
    parts = []
    for df in frames:
        for side in ["pickup", "delivery"]:
            parts.append(df[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).groupby("city")[["lat", "lon"]].first()


def december_features(december: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    """The chart file has no coordinates, so look them up from the city names."""
    out = december.copy()
    out["date"] = pd.to_datetime(out["date"])
    for side in ["pickup", "delivery"]:
        missing = set(out[side]) - set(coords.index)
        if missing:
            raise SystemExit(f"No coordinates known for {side} city: {missing}")
        out[f"{side}_lat"] = out[side].map(coords["lat"])
        out[f"{side}_lon"] = out[side].map(coords["lon"])
    return out


def main() -> None:
    train_raw = load_csv(TRAIN_PATH)
    val_raw = load_csv(VALIDATION_PATH)

    prep = Preprocessor().fit(train_raw)
    train = prep.transform(train_raw)
    outliers = prep.flag_rate_outliers(train)
    train = train[~outliers]
    print(f"Training on {len(train):,} rows ({outliers.sum():,} corrupted labels removed)")
    model = RateModel().fit(train)

    MODELS_DIR.mkdir(exist_ok=True)
    model.model.booster_.save_model(str(MODELS_DIR / "rate_model.txt"))

    # 1) Validation predictions, in the template's exact row order.
    val = prep.transform(val_raw)
    val_pred = pd.Series(model.predict(val), index=val_raw["load_id"])
    template = pd.read_csv(TEMPLATE_PATH)
    template["predicted_rate"] = template["load_id"].map(val_pred).round(2)
    assert template["predicted_rate"].notna().all(), "some template load_ids were not predicted"
    template.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {OUTPUT_PATH.name}: {len(template):,} rows, "
          f"median ${template.predicted_rate.median():,.0f} "
          f"(training median ${train_raw.posted_rate.median():,.0f})")

    # 2) December chart: same lane, equipment and weight every day; only the date changes.
    december = pd.read_csv(DECEMBER_PATH)
    columns = list(december.columns)
    coords = city_coordinates(train_raw, val_raw)
    dec = prep.transform(december_features(december, coords))
    december["predicted_rate"] = np.round(model.predict(dec), 2)
    december[columns].to_csv(DECEMBER_PATH, index=False)
    lo, hi = december.predicted_rate.min(), december.predicted_rate.max()
    print(f"Wrote {DECEMBER_PATH.relative_to(ROOT)}: 31 rows, ${lo:,.2f} to ${hi:,.2f}")

    # Sanity check against history on the same lane.
    lane = train_raw[(train_raw.pickup == "Lexington") & (train_raw.delivery == "Fort Wayne")]
    dry = lane[lane.equipment == "Dry Van"]
    print(f"History Lexington -> Fort Wayne: {len(lane)} loads, Dry Van median "
          f"${dry.posted_rate.median():,.2f} at {dry.distance.median():.0f} mi")


if __name__ == "__main__":
    main()
