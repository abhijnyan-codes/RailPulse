"""
ml/interval_check.py

Do prediction intervals for the frozen candidate ("XGBoost on baseline residual")
have honest coverage? Uses ONLY the train and validation partitions; the test
partition is dropped right after loading.

Protocol (dates never overlap):
  1. Fit the model on the train partition.
  2. Calibrate interval offsets on the FIRST half of the validation dates.
  3. Measure coverage and width on the SECOND half of the validation dates.

Two split-conformal methods are compared, both targeting an 80% interval
(10th to 90th percentile of the error):
  global   : one pair of offsets for all journeys
  per band : separate offsets for each origin-delay band

Run from the project root:  python ml/interval_check.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

BASE_DIR = next(p for p in Path(__file__).resolve().parents if (p / "data").is_dir())
DATA_PATH = BASE_DIR / "data" / "processed" / "ml" / "journey_training_data_temporal_split.parquet"
OUT_DIR = BASE_DIR / "ml" / "evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "destination_delay"
SEVEN = ["train_number", "category", "month", "weekday", "departure_hour",
         "origin_delay", "origin_delay_band"]
FORCE_CATEGORICAL = {"train_number", "category", "origin_delay_band"}
ALPHA = 0.20                 # 80% interval
MIN_GROUP = 50               # smaller calibration groups fall back to the global offsets
SEV_BINS = [-np.inf, 15, 60, 180, np.inf]
SEV_LABELS = ["<=15 (early/on time)", "16-60", "61-180", ">180"]

df = pd.read_parquet(DATA_PATH)
df["start_date"] = pd.to_datetime(df["start_date"]).dt.normalize()
df = df[df["split"] != "test"].copy()          # the test partition is never used here
df["band"] = df["origin_delay_band"].astype(str)


# ---------------------------------------------------------------- model (same as the benchmark)
def xgb():
    return XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, objective="reg:squarederror",
                        random_state=42, n_jobs=-1)


def build(features, frame, regressor):
    cat = [f for f in features if f in FORCE_CATEGORICAL or not pd.api.types.is_numeric_dtype(frame[f])]
    num = [f for f in features if f not in cat]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("num", "passthrough", num)])
    return Pipeline([("prep", pre), ("model", regressor)])


def change_table(frame):
    change = frame[TARGET] - frame["origin_delay"]
    return change.groupby(frame["train_number"]).median(), float(change.median())


def apply_baseline(frame, table, fallback):
    extra = frame["train_number"].map(table).fillna(fallback).to_numpy(float)
    return frame["origin_delay"].to_numpy(float) + extra


def fit_residual_model(tr):
    oof = np.zeros(len(tr))
    for fit_idx, hold_idx in KFold(5, shuffle=True, random_state=42).split(tr):
        table, fallback = change_table(tr.iloc[fit_idx])
        oof[hold_idx] = apply_baseline(tr.iloc[hold_idx], table, fallback)
    table, fallback = change_table(tr)
    feats = SEVEN + ["baseline"]
    tr2 = tr.assign(baseline=oof)
    pipe = build(feats, tr2, xgb())
    pipe.fit(tr2[feats], tr[TARGET].to_numpy(float) - oof)

    def predict(frame):
        base = apply_baseline(frame, table, fallback)
        return base + pipe.predict(frame.assign(baseline=base)[feats])
    return predict


# ---------------------------------------------------------------- conformal offsets
def offsets(resid):
    """Signed-residual quantiles (actual - predicted) with the finite-sample correction."""
    n = len(resid)
    hi = min(1.0, np.ceil((n + 1) * (1 - ALPHA / 2)) / n)
    lo = max(0.0, np.floor((n + 1) * (ALPHA / 2)) / n)
    return (float(np.quantile(resid, lo, method="lower")),
            float(np.quantile(resid, hi, method="higher")))


# ---------------------------------------------------------------- run
tr = df[df.split == "train"]
val = df[df.split == "validation"]
val_dates = np.sort(val["start_date"].unique())
half = len(val_dates) // 2
cal = val[val.start_date.isin(val_dates[:half])]
ev = val[val.start_date.isin(val_dates[half:])]
print(f"Train {len(tr):,} | calibration {len(cal):,} "
      f"({pd.Timestamp(val_dates[0]).date()} to {pd.Timestamp(val_dates[half - 1]).date()}) | "
      f"evaluation {len(ev):,} ({pd.Timestamp(val_dates[half]).date()} to {pd.Timestamp(val_dates[-1]).date()})")

predict = fit_residual_model(tr)
cal_pred, ev_pred = predict(cal), predict(ev)
cal_res = cal[TARGET].to_numpy(float) - cal_pred
y = ev[TARGET].to_numpy(float)

g_lo, g_hi = offsets(cal_res)
lower_g, upper_g = ev_pred + g_lo, ev_pred + g_hi

lower_b, upper_b = lower_g.copy(), upper_g.copy()
band_off = {}
for band, idx in cal.reset_index(drop=True).groupby("band").groups.items():
    if len(idx) >= MIN_GROUP:
        band_off[band] = offsets(cal_res[list(idx)])
for band, (lo, hi) in band_off.items():
    m = (ev["band"] == band).to_numpy()
    lower_b[m], upper_b[m] = ev_pred[m] + lo, ev_pred[m] + hi
print("Bands with their own offsets:", sorted(band_off), "| others use the global offsets")

sev = pd.cut(pd.Series(y), SEV_BINS, labels=SEV_LABELS).astype(str).to_numpy()
rows = []
for method, lo, hi in (("global", lower_g, upper_g), ("per band", lower_b, upper_b)):
    covered, width = (y >= lo) & (y <= hi), hi - lo
    rows.append({"Method": method, "Group": "ALL", "Journeys": len(y),
                 "Coverage %": 100 * covered.mean(), "Median width (min)": np.median(width)})
    for name, key in (("origin band", ev["band"].to_numpy()), ("actual severity", sev)):
        for g in sorted(set(key)):
            m = key == g
            rows.append({"Method": method, "Group": f"{name}: {g}", "Journeys": int(m.sum()),
                         "Coverage %": 100 * covered[m].mean(), "Median width (min)": np.median(width[m])})
out = pd.DataFrame(rows).round(1)
print(f"\nTarget coverage: {100 * (1 - ALPHA):.0f}%  (evaluation block only)")
print(out.to_string(index=False))
out.to_csv(OUT_DIR / "interval_check.csv", index=False)

print("\nNotes:")
print("- 'actual severity' groups are defined by the outcome, so coverage is expected to be low for")
print("  rare severe delays; it shows where the interval cannot be trusted, not a method fault.")
print("- Judge the method on overall coverage and on coverage by origin band, which is known in advance.")
print("The test partition was not used.")