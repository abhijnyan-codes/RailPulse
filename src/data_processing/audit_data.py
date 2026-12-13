import glob
import pandas as pd

RAW = "data/raw/railway_300_trains/*.parquet"
CLEAN = "data/processed/railway_300_trains/railway_master_clean.parquet"
J = ["train_number", "start_date"]

raw = pd.concat((pd.read_parquet(f) for f in sorted(glob.glob(RAW))), ignore_index=True)
clean = pd.read_parquet(CLEAN)
for d in (raw, clean):
    d["start_date"] = pd.to_datetime(d["start_date"])

print("== SCHEMA ==")
print(clean.dtypes.to_string())

print("\n== ROW COUNTS ==")
print("raw rows:", len(raw), "| raw journeys:", raw.groupby(J).ngroups)
print("clean rows:", len(clean), "| clean journeys:", clean.groupby(J).ngroups)

# ---- exclusion reasons, recomputed from raw ----
g = raw.groupby(J)
flags = pd.DataFrame({
    "missing_arrival": raw[(raw["seq"] > 1) & raw["actual_arrival"].isna()].groupby(J).size().reindex(g.size().index).fillna(0) > 0,
    "bad_status": g["status"].apply(lambda s: (s != "completed").any()),
    "seq_problem": (g["seq"].min() != 1) | (g["seq"].max() != g["seq"].nunique()),
    "duplicate_seq": raw[raw.duplicated(J + ["seq"], keep=False)].groupby(J).size().reindex(g.size().index).fillna(0) > 0,
    "delay_over_720": g["arrival_delay_min"].apply(lambda s: (s.abs() > 720).any()),
})
flags["any_fail"] = flags.any(axis=1)
print("\n== EXCLUSION REASONS (a journey can fail several rules) ==")
print(flags.sum().to_string())
print("journeys failing exactly one rule:", (flags.drop(columns="any_fail").sum(axis=1) == 1).sum())

# ---- the missing trains ----
lost = sorted(set(raw["train_number"]) - set(clean["train_number"]))
print("\n== TRAINS WITH NO RETAINED JOURNEYS ==")
for t in lost:
    r = raw[raw["train_number"] == t]
    f = flags.loc[t] if t in flags.index.get_level_values(0) else None
    print(t, r["train_name"].iloc[0], r["category"].iloc[0],
          "| journeys:", r.groupby("start_date").ngroups)
    if f is not None:
        print(f.drop(columns="any_fail", errors="ignore").sum().to_dict())

# ---- clean-data statistics ----
arr = clean[(clean["seq"] > 1) & clean["arrival_delay_min"].notna()]
final = clean.loc[clean.groupby(J)["seq"].idxmax()]
final = final[final["arrival_delay_min"].notna()]
print("\n== PUNCTUALITY (delay <= 15) ==")
print("eligible arrivals:", len(arr))
print("all stops:", round((arr["arrival_delay_min"] <= 15).mean() * 100, 2))
print("destination only:", round((final["arrival_delay_min"] <= 15).mean() * 100, 2), "| n =", len(final))

print("\n== DELAY PERCENTILES ==")
print(arr["arrival_delay_min"].quantile([0, .05, .25, .5, .75, .9, .95, .99, 1]).to_string())

tr = clean.drop_duplicates("train_number")
print("\n== TRAINS PER CATEGORY ==")
print(tr["category"].value_counts(dropna=False).to_string())

jr = clean.drop_duplicates(J)
print("\n== JOURNEYS PER MONTH ==")
print(jr.groupby(jr["start_date"].dt.to_period("M")).size().to_string())
print("\n== JOURNEYS PER TRAIN ==")
print(jr.groupby("train_number").size().describe().to_string())

print("\n== RAW STATUS COUNTS ==")
print(raw.drop_duplicates(J)["status"].value_counts(dropna=False).to_string())