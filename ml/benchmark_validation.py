"""
ml/benchmark_validation.py  (v2)

One trusted benchmark on the corrected temporal split.

Uses ONLY the train and validation partitions. The test partition is dropped
right after loading and is never read by this script.

Part A: every model on the official validation partition.
Part B: four expanding-window folds (train on the past, validate on the next
        block). Candidates are judged on PAIRED per-fold differences against
        the reference model, using a rule fixed in advance (see MIN_GAIN).

Run from the project root:  python ml/benchmark_validation.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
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
SEV_BINS = [-np.inf, 15, 60, 180, np.inf]
SEV_LABELS = ["<=15 (early/on time)", "16-60", "61-180", ">180"]

# Decision rule, fixed BEFORE looking at results: a candidate is a clear win over
# the reference only if its MAE is lower in at least MIN_FOLDS_WON of the 4 folds
# AND its mean MAE gain is at least MIN_GAIN minutes.
MIN_GAIN = 0.25
MIN_FOLDS_WON = 3

# ---------------------------------------------------------------- data
df = pd.read_parquet(DATA_PATH)
df["start_date"] = pd.to_datetime(df["start_date"]).dt.normalize()
df = df[df["split"] != "test"].copy()          # the test partition is never used here
assert set(df["split"]) == {"train", "validation"}


# ---------------------------------------------------------------- models
def xgb():
    return XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, objective="reg:squarederror",
                        random_state=42, n_jobs=-1)


def rf():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=42)


def build(features, frame, regressor):
    cat = [f for f in features if f in FORCE_CATEGORICAL or not pd.api.types.is_numeric_dtype(frame[f])]
    num = [f for f in features if f not in cat]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("num", "passthrough", num)])
    return Pipeline([("prep", pre), ("model", regressor)])


def ml(features, make_regressor):
    def run(tr, va):
        pipe = build(features, tr, make_regressor())
        pipe.fit(tr[features], tr[TARGET])
        return pipe.predict(va[features])
    return run


def median_baseline(tr, va):
    return np.full(len(va), tr[TARGET].median())


def origin_copy(tr, va):
    return va["origin_delay"].to_numpy(float)


def change_table(frame):
    change = frame[TARGET] - frame["origin_delay"]
    return change.groupby(frame["train_number"]).median(), float(change.median())


def apply_baseline(frame, table, fallback):
    extra = frame["train_number"].map(table).fillna(fallback).to_numpy(float)
    return frame["origin_delay"].to_numpy(float) + extra


def origin_plus_train_change(tr, va):
    table, fallback = change_table(tr)
    return apply_baseline(va, table, fallback)


def residual_xgb(tr, va):
    """XGBoost learns the correction on top of 'origin delay + train median change'.
    Training rows use an out-of-fold baseline so the model sees realistic baseline errors."""
    oof = np.zeros(len(tr))
    for fit_idx, hold_idx in KFold(5, shuffle=True, random_state=42).split(tr):
        table, fallback = change_table(tr.iloc[fit_idx])
        oof[hold_idx] = apply_baseline(tr.iloc[hold_idx], table, fallback)
    table, fallback = change_table(tr)
    base_va = apply_baseline(va, table, fallback)

    feats = SEVEN + ["baseline"]
    tr2, va2 = tr.assign(baseline=oof), va.assign(baseline=base_va)
    pipe = build(feats, tr2, xgb())
    pipe.fit(tr2[feats], tr[TARGET].to_numpy(float) - oof)
    return base_va + pipe.predict(va2[feats])


REF = "XGBoost (7 features)"
BASELINE = "Origin delay + train median change"
MODELS = {
    "Median baseline": median_baseline,
    "Origin delay copied": origin_copy,
    BASELINE: origin_plus_train_change,
    "Random Forest (7 features)": ml(SEVEN, rf),
    REF: ml(SEVEN, xgb),
    "XGBoost on baseline residual": residual_xgb,
}
CV_MODELS = [BASELINE, REF, "XGBoost on baseline residual"]


# ---------------------------------------------------------------- scoring
def score(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    sev = pd.cut(pd.Series(y), SEV_BINS, labels=SEV_LABELS)
    err = np.abs(y - p)
    row = {"MAE": mean_absolute_error(y, p),
           "RMSE": float(np.sqrt(mean_squared_error(y, p))),
           "R2": r2_score(y, p),
           "Bias (pred-actual)": float(np.mean(p - y))}
    for lab in SEV_LABELS:
        mask = (sev == lab).to_numpy()
        row[f"MAE {lab}"] = float(err[mask].mean()) if mask.any() else np.nan
    return row


# ---------------------------------------------------------------- Part A
tr, va = df[df.split == "train"], df[df.split == "validation"]
print(f"Train: {len(tr):,} journeys | Validation: {len(va):,} journeys")
print("\nFeature dtypes (compare with the script that produced your reported 16.03):")
print(tr[SEVEN].dtypes.to_string())

rows = []
for name, fn in MODELS.items():
    print("Running:", name)
    rows.append({"Model": name, **score(va[TARGET], fn(tr, va))})
official = pd.DataFrame(rows).round(2)
print("\nA. OFFICIAL VALIDATION PARTITION")
print(official.to_string(index=False))
official.to_csv(OUT_DIR / "benchmark_validation.csv", index=False)


# ---------------------------------------------------------------- Part B
def expanding_folds(frame, cuts=(0.6, 0.7, 0.8, 0.9, 1.0)):
    dates = np.sort(frame["start_date"].unique())
    bounds = [int(len(dates) * c) for c in cuts]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        yield (frame[frame.start_date.isin(dates[:lo])],
               frame[frame.start_date.isin(dates[lo:hi])])


folds = {name: {"mae": [], "rmse": []} for name in CV_MODELS}
for k, (ftr, fva) in enumerate(expanding_folds(df), start=1):
    print(f"Fold {k}: train {len(ftr):,} / validate {len(fva):,}")
    for name in CV_MODELS:
        p = MODELS[name](ftr, fva)
        folds[name]["mae"].append(mean_absolute_error(fva[TARGET], p))
        folds[name]["rmse"].append(float(np.sqrt(mean_squared_error(fva[TARGET], p))))

ref_mae, ref_rmse = np.array(folds[REF]["mae"]), np.array(folds[REF]["rmse"])
cv_rows = []
for name in CV_MODELS:
    mae, rmse = np.array(folds[name]["mae"]), np.array(folds[name]["rmse"])
    gain = ref_mae - mae                      # positive = better than the reference
    won, mean_gain = int((gain > 0).sum()), float(gain.mean())
    if name == REF:
        verdict = "reference"
    elif won >= MIN_FOLDS_WON and mean_gain >= MIN_GAIN:
        verdict = "clear win"
    elif mean_gain > 0:
        verdict = "not a clear win"
    else:
        verdict = "worse (MAE)"
    cv_rows.append({"Model": name, "Mean MAE": mae.mean(), "Mean RMSE": rmse.mean(),
                    "MAE per fold": " ".join(f"{v:.2f}" for v in mae),
                    "MAE gain per fold": " ".join(f"{v:+.2f}" for v in gain),
                    "Mean MAE gain": mean_gain, "Folds won": f"{won}/{len(gain)}",
                    "Mean RMSE gain": (ref_rmse - rmse).mean(), "Verdict": verdict})
cv = pd.DataFrame(cv_rows).round(2)
print(f"\nB. EXPANDING-WINDOW FOLDS, paired against '{REF}'")
print("(gain = reference minus candidate, so positive means better than the reference)")
print(cv.to_string(index=False))
cv.to_csv(OUT_DIR / "benchmark_cv.csv", index=False)

print(f"\nRule fixed in advance: clear win = lower MAE in at least {MIN_FOLDS_WON} of 4 folds "
      f"and mean gain of at least {MIN_GAIN} minutes.")
print("RMSE and the >180 minute error show tail behaviour; MAE alone does not.")
print("The test partition was not used.")