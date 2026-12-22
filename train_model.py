"""Freight rate prediction.

Train on Jan-Oct 2025 loads, predict the Nov-Dec 2025 validation loads and the
fixed December chart route.

The model has two stages, both on log(posted_rate):
  1. A linear model for the effects that must carry on into the future:
     yearly trend, market index and the quarter-end price ramp (plus the basic route price).
  2. LightGBM on what stage 1 leaves over, using route features only (regional price differences).
Trees cannot predict beyond the dates they were trained on, so time lives in stage 1 only.

Run:  python train_model.py   (reads data/, writes outputs/)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

SEEDS = [1, 2, 3]  # stage 2 averages 3 LightGBM models trained with different random seeds

# Expanding-window folds: always train on the past, validate on the next 2 months.
# This mimics the real task (train Jan-Oct, predict Nov-Dec).
CV_FOLDS = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01"),
]

START_DATE = pd.Timestamp("2025-01-01")
QUARTER_END_MONTHS = [3, 6, 9, 12]

# A load whose rate is more than 0.3 log units (about 35%) from the stage 1 price is treated as corrupted.
# The bad rates are all below 0.5x or above 2x the normal price, so the exact cut-off does not matter.
OUTLIER_LIMIT = 0.3

ROUTE_FEATURES = [
    "log_distance", "straight_line", "detour_ratio",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "equipment", "weight",
]

LGB_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,          # small trees: stage 1 already explains most of the price
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    n_jobs=1,               # one thread: same result on every machine, and fast enough
    verbose=-1,
)


def find_file(data_dir: Path, name: str) -> Path:
    """Accept both train_test.csv and train-test.csv style names, also inside a data/ subfolder.

    The repo's data/ folder holds empty placeholders for the four assessment files: they are skipped.
    """
    placeholder = None
    for candidate in (name, name.replace("_", "-")):
        for folder in (data_dir, data_dir / "data"):
            path = folder / candidate
            if path.is_file():
                if path.stat().st_size > 0:
                    return path
                placeholder = placeholder or path
    if placeholder:
        raise SystemExit(f"ERROR: {placeholder} is an empty placeholder. "
                         "Replace it with the assessment's file (see data/README.md).")
    raise SystemExit(f"ERROR: could not find {name} in {data_dir} or {data_dir / 'data'}")


def haversine_miles(lat1, lon1, lat2, lon2):
    """Straight-line distance between two points in miles."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw columns and build every model input.

    quote_signal is left out on purpose. In training it tracks rate per mile almost perfectly, but the
    direction flips from month to month, and in Nov-Dec it is unrelated to the load (see notebook 01).
    """
    X = pd.DataFrame(index=df.index)

    # Route
    X["log_distance"] = np.log(df["distance"])
    X["straight_line"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    X["detour_ratio"] = df["distance"] / X["straight_line"]
    for col in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[col] = df[col]  # coordinates, not city names: validation has 8 cities never seen in training
    X["equipment"] = pd.Categorical(df["equipment"], categories=["Dry Van", "Flatbed", "Reefer"])
    X["weight"] = df["weight"].abs()  # negative weights are sign errors

    # Time
    X["years"] = (df["date"] - START_DATE).dt.days / 365
    daily_average = df.groupby("date")["market_index"].transform("mean")
    X["market_index"] = df["market_index"].fillna(daily_average)
    # 0 in normal months; climbs from 0 to 1 during March, June, September and December.
    month_progress = df["date"].dt.day / df["date"].dt.days_in_month
    X["quarter_end"] = month_progress.where(df["date"].dt.month.isin(QUARTER_END_MONTHS), 0.0)
    return X


class FreightRateModel:
    """Stage 1: linear model with trend, market and quarter-end. Stage 2: LightGBM on the leftover."""

    def fit(self, X: pd.DataFrame, rate: pd.Series) -> "FreightRateModel":
        log_rate = np.log(rate)
        self.typical_weight = X["weight"].median()
        Z = self._linear_inputs(X)

        # Fit, drop corrupted rates, fit again. Three rounds are enough for the set to settle.
        keep = pd.Series(True, index=X.index)
        for _ in range(3):
            beta, *_ = np.linalg.lstsq(Z[keep].to_numpy(), log_rate[keep].to_numpy(), rcond=None)
            self.coef = pd.Series(beta, index=Z.columns)
            leftover = log_rate - Z @ self.coef
            keep = leftover.abs() < OUTLIER_LIMIT
        self.kept_rows = keep

        self.trees = [
            lgb.LGBMRegressor(**LGB_PARAMS, random_state=seed).fit(X.loc[keep, ROUTE_FEATURES], leftover[keep])
            for seed in SEEDS
        ]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Add the two stages in log space, then convert back to dollars."""
        stage1 = (self._linear_inputs(X) @ self.coef).to_numpy()
        stage2 = np.mean([tree.predict(X[ROUTE_FEATURES]) for tree in self.trees], axis=0)
        return np.exp(stage1 + stage2)

    def _linear_inputs(self, X: pd.DataFrame) -> pd.DataFrame:
        flatbed = (X["equipment"] == "Flatbed").astype(float)
        reefer = (X["equipment"] == "Reefer").astype(float)
        weight = X["weight"].fillna(self.typical_weight) / 10_000
        return pd.DataFrame({
            "intercept": 1.0,
            # Basic route price
            "log_distance": X["log_distance"],
            "log_distance^2": X["log_distance"] ** 2,
            "log_distance^3": X["log_distance"] ** 3,
            "flatbed": flatbed,
            "reefer": reefer,
            "flatbed x log_distance": flatbed * X["log_distance"],
            "reefer x log_distance": reefer * X["log_distance"],
            "weight": weight,
            "weight^2": weight ** 2,
            # Time effects
            "years": X["years"],
            "market_index": X["market_index"],
            "quarter_end": X["quarter_end"],                      # Dry Van ramp
            "quarter_end x flatbed": X["quarter_end"] * flatbed,  # extra ramp for Flatbed
            "quarter_end x reefer": X["quarter_end"] * reefer,    # extra ramp for Reefer
        }, index=X.index)


def metrics(actual: pd.Series, pred: np.ndarray) -> dict[str, float]:
    error = pred - actual
    ape = np.abs(error) / actual * 100
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
        "MAPE_%": float(ape.mean()),
        "MedianAPE_%": float(ape.median()),
        "Bias_%": float((pred / actual - 1).median() * 100),  # negative = predictions run too low
    }


def cross_validate(train: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Time-based validation: never train on data that is later than the validation fold.
    Every validation row is scored, including the corrupted rates."""
    rows = []
    for start, end in CV_FOLDS:
        fit = train["date"] < start
        val = (train["date"] >= start) & (train["date"] < end)
        actual = train.loc[val, "posted_rate"]

        rate_per_mile = (train.loc[fit, "posted_rate"] / train.loc[fit, "distance"]).median()
        baseline = rate_per_mile * train.loc[val, "distance"]
        model = FreightRateModel().fit(X[fit], train.loc[fit, "posted_rate"]).predict(X[val])

        rows.append({"fold": f"{start} to {end}", "model": "baseline $/mile", **metrics(actual, baseline)})
        rows.append({"fold": f"{start} to {end}", "model": "two-stage model", **metrics(actual, model)})
    return pd.DataFrame(rows)


def december_inputs(dec: pd.DataFrame, train: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """Add the columns the model needs to the 31-row December chart file.

    The chart file only has route, distance, equipment, weight and date, so:
    - city coordinates are looked up from the load files
    - market_index is the daily average of the validation loads on that date
    """
    loads = pd.concat([train, valid])
    out = dec.copy()
    out["date"] = pd.to_datetime(out["date"])
    for side in ("pickup", "delivery"):
        cities = loads.drop_duplicates(side).set_index(side)
        out[f"{side}_lat"] = out[side].map(cities[f"{side}_lat"])
        out[f"{side}_lon"] = out[side].map(cities[f"{side}_lon"])
    out["market_index"] = out["date"].map(valid.groupby("date")["market_index"].mean())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".", help="folder with the 4 csv files (or with a data/ subfolder)")
    parser.add_argument("--output-dir", default="outputs", help="where to write the results")
    args = parser.parse_args()
    data_dir, out_dir = Path(args.data_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(find_file(data_dir, "train_test.csv"), parse_dates=["date"])
    valid = pd.read_csv(find_file(data_dir, "validation.csv"), parse_dates=["date"])
    template = pd.read_csv(find_file(data_dir, "validation_predictions_template.csv"))
    dec = pd.read_csv(find_file(data_dir, "december_chart_inputs.csv"))
    X_train, X_valid = make_features(train), make_features(valid)

    # 1. How good is it? Time-based cross-validation.
    cv = cross_validate(train, X_train)
    cv.to_csv(out_dir / "cv_results.csv", index=False)
    print("Time-based cross-validation (train on the past, validate on the next 2 months):")
    print(cv.round(2).to_string(index=False))
    print("\nAverage over folds:")
    print(cv.groupby("model").mean(numeric_only=True).round(2).to_string())

    # 2. Final model: all of Jan-Oct, then predict every validation load.
    model = FreightRateModel().fit(X_train, train["posted_rate"])
    print(f"\nCorrupted rates left out of training: {(~model.kept_rows).sum()} of {len(train):,}")
    print("Time effects learned (log units, so 0.07 is about 7%):")
    print(model.coef["years":].round(4).to_string())

    valid["predicted_rate"] = model.predict(X_valid).round(2)
    result = template[["load_id"]].merge(valid[["load_id", "predicted_rate"]], on="load_id", how="left")
    assert result["predicted_rate"].notna().all() and len(result) == len(template)
    result.to_csv(out_dir / "validation_predictions.csv", index=False)

    # 3. December chart: same model, fixed route, only the date changes.
    dec["predicted_rate"] = model.predict(make_features(december_inputs(dec, train, valid))).round(2)
    dec.to_csv(out_dir / "december_chart_inputs.csv", index=False)

    print(f"\nWrote {out_dir / 'validation_predictions.csv'} ({len(result):,} rows)")
    print(f"Wrote {out_dir / 'december_chart_inputs.csv'} ({len(dec)} rows)")
    print(f"December predicted rate: ${dec.predicted_rate.iloc[0]:,.0f} on Dec 1, ${dec.predicted_rate.iloc[-1]:,.0f} on Dec 31")


if __name__ == "__main__":
    main()
