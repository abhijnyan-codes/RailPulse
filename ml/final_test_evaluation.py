"""
ml/final_test_evaluation.py

THE SINGLE FINAL EVALUATION on the untouched test partition. Run it once.

Protocol (fixed before running):
  * Final model: XGBoost on the baseline residual (same settings as the benchmark),
    fitted on the TRAIN partition only.
  * Interval method: per-origin-band split-conformal 80% intervals, calibrated on
    the whole VALIDATION partition.
  * References (median, origin delay copied, per-train baseline, plain XGBoost) are
    fitted on the same train partition and scored on the same test journeys.
  * Nothing is tuned after the test score is seen.

Safety: it refuses to run without --confirm-frozen, records the git commit, and
writes a lock file so that it cannot be re-run by accident.

Run from the project root:  python ml/final_test_evaluation.py --confirm-frozen
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

BASE_DIR = next(p for p in Path(__file__).resolve().parents if (p / "data").is_dir())
DATA_PATH = BASE_DIR / "data" / "processed" / "ml" / "journey_training_data_temporal_split.parquet"
OUT_DIR = BASE_DIR / "ml" / "evaluation"
MODEL_DIR = BASE_DIR / "ml" / "models"
LOCK = OUT_DIR / "final_test_run.json"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "destination_delay"
SEVEN = ["train_number", "category", "month", "weekday", "departure_hour",
         "origin_delay", "origin_delay_band"]
FORCE_CATEGORICAL = {"train_number", "category", "origin_delay_band"}
ALPHA = 0.20
MIN_GROUP = 50
SEV_BINS = [-np.inf, 15, 60, 180, np.inf]
SEV_LABELS = ["<=15 (early/on time)", "16-60", "61-180", ">180"]

# ---------------------------------------------------------------- safety checks
if "--confirm-frozen" not in sys.argv:
    sys.exit("This script evaluates the untouched test partition ONCE.\n"
             "Freeze and commit your code first, then run it with --confirm-frozen.")
if LOCK.exists():
    info = json.loads(LOCK.read_text())
    sys.exit(f"The test partition was already used (status: {info.get('status')}, "
             f"{info.get('started_utc')}).\nRunning again would invalidate the result.\n"
             "If a previous run stopped because of a CODE ERROR (not because of the scores), "
             "you may delete ml/evaluation/final_test_run.json and rerun; note that in your report.")


def git_state():
    try:
        run = lambda *a: subprocess.check_output(["git", *a], cwd=BASE_DIR, text=True,
                                                 stderr=subprocess.DEVNULL).strip()
        return run("rev-parse", "HEAD"), bool(run("status", "--porcelain"))
    except Exception:
        return None, None


sha, dirty = git_state()
print("Git commit:", sha or "NONE (no repository or no commit)", "| uncommitted changes:", dirty)
if sha is None:
    print("WARNING: no commit is recorded. Commit the frozen code before the test run next time.")

# ---------------------------------------------------------------- data and model code
df = pd.read_parquet(DATA_PATH)
df["start_date"] = pd.to_datetime(df["start_date"]).dt.normalize()
df["band"] = df["origin_delay_band"].astype(str)
tr, va, te = (df[df.split == s] for s in ("train", "validation", "test"))
print(f"Train {len(tr):,} | validation {len(va):,} | test {len(te):,}")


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
    return frame["origin_delay"].to_numpy(float) + \
        frame["train_number"].map(table).fillna(fallback).to_numpy(float)


def fit_residual(frame):
    oof = np.zeros(len(frame))
    for fit_idx, hold_idx in KFold(5, shuffle=True, random_state=42).split(frame):
        table, fallback = change_table(frame.iloc[fit_idx])
        oof[hold_idx] = apply_baseline(frame.iloc[hold_idx], table, fallback)
    table, fallback = change_table(frame)
    feats = SEVEN + ["baseline"]
    f2 = frame.assign(baseline=oof)
    pipe = build(feats, f2, xgb())
    pipe.fit(f2[feats], frame[TARGET].to_numpy(float) - oof)
    return {"change_table": table, "fallback": fallback, "pipeline": pipe, "features": feats}


def predict_residual(model, frame):
    base = apply_baseline(frame, model["change_table"], model["fallback"])
    return base + model["pipeline"].predict(frame.assign(baseline=base)[model["features"]])


def offsets(resid):
    n = len(resid)
    hi = min(1.0, np.ceil((n + 1) * (1 - ALPHA / 2)) / n)
    lo = max(0.0, np.floor((n + 1) * (ALPHA / 2)) / n)
    return float(np.quantile(resid, lo, method="lower")), float(np.quantile(resid, hi, method="higher"))


def score(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    sev = pd.cut(pd.Series(y), SEV_BINS, labels=SEV_LABELS)
    err = np.abs(y - p)
    row = {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
           "R2": r2_score(y, p), "Bias (pred-actual)": float(np.mean(p - y))}
    for lab in SEV_LABELS:
        m = (sev == lab).to_numpy()
        row[f"MAE {lab}"] = float(err[m].mean()) if m.any() else np.nan
    return row


# ---------------------------------------------------------------- fit and calibrate (no test labels used yet)
print("Fitting the final model on the train partition...")
final = fit_residual(tr)
va_res = va[TARGET].to_numpy(float) - predict_residual(final, va)
g_off = offsets(va_res)
band_off = {b: offsets(va_res[(va["band"] == b).to_numpy()])
            for b in sorted(va["band"].unique()) if (va["band"] == b).sum() >= MIN_GROUP}
print("Per-band offsets from validation:", {b: tuple(round(x, 1) for x in o) for b, o in band_off.items()})

print("Fitting the references on the train partition...")
table, fallback = change_table(tr)
plain = build(SEVEN, tr, xgb()).fit(tr[SEVEN], tr[TARGET])

# ---------------------------------------------------------------- THE TEST PARTITION IS USED FROM HERE
LOCK.write_text(json.dumps({"status": "started", "started_utc": datetime.now(timezone.utc).isoformat(),
                            "git_commit": sha, "uncommitted_changes": dirty}, indent=2))
y = te[TARGET].to_numpy(float)
preds = {
    "Median baseline": np.full(len(te), tr[TARGET].median()),
    "Origin delay copied": te["origin_delay"].to_numpy(float),
    "Origin delay + train median change": apply_baseline(te, table, fallback),
    "XGBoost (7 features)": plain.predict(te[SEVEN]),
    "FINAL: XGBoost on baseline residual": predict_residual(final, te),
}
results = pd.DataFrame([{"Model": k, **score(y, p)} for k, p in preds.items()]).round(2)
print("\nTEST RESULTS (single run)")
print(results.to_string(index=False))
results.to_csv(OUT_DIR / "final_test_results.csv", index=False)

# ---------------------------------------------------------------- intervals on the test partition
pred = preds["FINAL: XGBoost on baseline residual"]
lo_g, hi_g = pred + g_off[0], pred + g_off[1]
lo_b, hi_b = lo_g.copy(), hi_g.copy()
for b, (a, c) in band_off.items():
    m = (te["band"] == b).to_numpy()
    lo_b[m], hi_b[m] = pred[m] + a, pred[m] + c

months = te["start_date"].dt.strftime("%Y-%m").to_numpy()
rows = []
for method, lo, hi in (("global", lo_g, hi_g), ("per band (declared method)", lo_b, hi_b)):
    inside, width = (y >= lo) & (y <= hi), hi - lo
    groups = [("ALL", np.ones(len(y), bool))]
    groups += [(f"origin band: {b}", (te["band"] == b).to_numpy()) for b in sorted(te["band"].unique())]
    groups += [(f"month: {m}", months == m) for m in sorted(set(months))]
    for name, mask in groups:
        rows.append({"Method": method, "Group": name, "Journeys": int(mask.sum()),
                     "Coverage %": 100 * inside[mask].mean(), "Median width (min)": np.median(width[mask])})
intervals = pd.DataFrame(rows).round(1)
print(f"\nINTERVALS (target coverage {100 * (1 - ALPHA):.0f}%)")
print(intervals.to_string(index=False))
intervals.to_csv(OUT_DIR / "final_test_intervals.csv", index=False)

# ---------------------------------------------------------------- by month and drift
by_month = pd.DataFrame([{
    "Month": m, "Journeys": int((months == m).sum()), "Mean actual delay": y[months == m].mean(),
    "MAE": np.abs(y - pred)[months == m].mean(), "Bias (pred-actual)": (pred - y)[months == m].mean(),
} for m in sorted(set(months))]).round(2)
print("\nFINAL MODEL BY TEST MONTH")
print(by_month.to_string(index=False))
by_month.to_csv(OUT_DIR / "final_test_by_month.csv", index=False)

drift = pd.DataFrame([{
    "Partition": name, "Journeys": len(p), "Trains": p["train_number"].nunique(),
    "Mean delay": p[TARGET].mean(), "Median": p[TARGET].median(),
    "P90": p[TARGET].quantile(0.9), "P95": p[TARGET].quantile(0.95),
    "Share >15 %": 100 * (p[TARGET] > 15).mean(), "Share >60 %": 100 * (p[TARGET] > 60).mean(),
    "Share >180 %": 100 * (p[TARGET] > 180).mean(), "Mean origin delay": p["origin_delay"].mean(),
} for name, p in (("train", tr), ("validation", va), ("test", te))]).round(2)
print("\nDRIFT ACROSS PARTITIONS")
print(drift.to_string(index=False))
drift.to_csv(OUT_DIR / "final_test_drift.csv", index=False)

# ---------------------------------------------------------------- save model and close the lock
joblib.dump({**final, "alpha": ALPHA, "global_offsets": g_off, "band_offsets": band_off,
             "trained_on": "train partition", "calibrated_on": "validation partition"},
            MODEL_DIR / "residual_xgb_final.joblib")
head = results.iloc[-1].to_dict()
LOCK.write_text(json.dumps({"status": "completed", "started_utc": json.loads(LOCK.read_text())["started_utc"],
                            "finished_utc": datetime.now(timezone.utc).isoformat(),
                            "git_commit": sha, "uncommitted_changes": dirty,
                            "test_journeys": len(te), "final_model_test_metrics": head}, indent=2, default=float))
print("\nDone. Results are in ml/evaluation/. Do not re-run or re-tune on the basis of these scores.")