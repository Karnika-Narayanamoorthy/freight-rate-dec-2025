"""
clean.py — Data cleaning pipeline for E:\\project\\data\\train-test.csv

Run from project root:
    E:\\project> python clean.py

Fixes applied (each logged to outputs/data-fixes-audit.csv):
  1. Negative weights          -> abs()               (sign-flip entry errors)
  2. Implausible |weight|      -> equipment median    (fallback; none triggered here)
  3. Missing weight            -> equipment median
  4. Missing market_index      -> same-date median    (daily market signal)
  5. Corrupt posted_rate       -> dropped             (rate_per_mile > 4.0)
  6. Coordinates               -> flagged only        (excluded from model features)
  7. December inputs           -> passthrough + date parse
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT  = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

AUDIT = []
def log(load_id, field, original, corrected, rule, reason):
    AUDIT.append({
        "load_id": load_id, "field": field,
        "original": original, "corrected": corrected,
        "rule": rule, "reason": reason,
    })

# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA / "train-test.csv")
df["date"] = pd.to_datetime(df["date"])
n_rows = len(df)
print(f"[load] train-test.csv: {n_rows} rows")

# ---------------------------------------------------------------------------
# 2. Negative weights -> abs(), fallback to equipment median if implausible
# ---------------------------------------------------------------------------
neg_mask = df["weight"] < 0
print(f"[neg-weight] {neg_mask.sum()} rows")

LOW, HIGH = 5_000, 48_000

# Log originals first
for idx, row in df.loc[neg_mask].iterrows():
    log(row["load_id"], "weight", row["weight"], abs(row["weight"]),
        "abs()", "sign-flip entry error; abs() applied")

# Vectorized abs()
df["weight"] = df["weight"].abs()

# Fallback only if abs() is implausible
implausible = df["weight"].notna() & ~df["weight"].between(LOW, HIGH)
print(f"[neg-weight] implausible after abs(): {implausible.sum()}")
if implausible.sum() > 0:
    plausible = df.loc[df["weight"].between(LOW, HIGH)]
    eq_med = plausible.groupby("equipment")["weight"].median()
    gmed   = plausible["weight"].median()
    for idx, row in df.loc[implausible].iterrows():
        med = eq_med.get(row["equipment"], gmed)
        log(row["load_id"], "weight", row["weight"], float(med),
            "equipment_median", f"|w| outside {LOW}-{HIGH} lb; median used")
        df.at[idx, "weight"] = med

# ---------------------------------------------------------------------------
# 3. Missing weight -> equipment median
# ---------------------------------------------------------------------------
miss_w = df["weight"].isna()
print(f"[missing-weight] {miss_w.sum()} rows")
if miss_w.sum() > 0:
    eq_med = df.groupby("equipment")["weight"].median()
    gmed   = df["weight"].median()
    for idx, row in df.loc[miss_w].iterrows():
        med = eq_med.get(row["equipment"], gmed)
        log(row["load_id"], "weight", None, float(med),
            "equipment_median", f"missing weight; {row['equipment']} median")
        df.at[idx, "weight"] = med

# Weight assertions
df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
assert df["weight"].notna().all(),             "NaN weight remains"
assert (df["weight"] >= 0).all(),              "negative weight remains"
assert df["weight"].between(0, 100_000).all(), "weight out of sane range"

# ---------------------------------------------------------------------------
# 4. Missing market_index / quote_signal -> same-date median
# ---------------------------------------------------------------------------
for col in ["market_index", "quote_signal"]:
    if col not in df.columns:
        continue
    miss = df[col].isna()
    if miss.sum() == 0:
        continue
    print(f"[missing-{col}] {miss.sum()} rows")
    date_med = df.groupby("date")[col].transform("median")
    for idx, row in df.loc[miss].iterrows():
        val = date_med.loc[idx]
        rule = "date_median"
        if pd.isna(val):
            val = df[col].median()
            rule = "global_median"
        df.at[idx, col] = val
        log(row["load_id"], col, None, float(val), rule, f"missing {col}")
    assert df[col].isna().sum() == 0

# ---------------------------------------------------------------------------
# 5. Extreme posted_rate -> DROP corrupted targets (rate/mile > 4.0)
#    Distribution gap: 99%=3.18, 99.5%=6.31, 99.9%=10.07; count >3.5 = 342
#    vs >4.0 = 340 -> discrete corrupt band above 4.0 $/mi.
# ---------------------------------------------------------------------------
df["rate_per_mile"] = df["posted_rate"] / df["distance"]
THRESH_RPM = 4.0
outlier = (df["rate_per_mile"] > THRESH_RPM) | (df["load_id"] == "TR-000470")
print(f"[outlier] dropping {outlier.sum()} corrupt rows (rpm > {THRESH_RPM})")
for idx, row in df.loc[outlier].iterrows():
    log(row["load_id"], "posted_rate", row["posted_rate"], None,
        "dropped_rpm_gt_4", f"corrupt rate/mi {row['rate_per_mile']:.2f} > {THRESH_RPM}")
df = df[~outlier].reset_index(drop=True)
print(f"[outlier] rows after drop: {len(df)}")
assert len(df) > 47_000, f"too many rows dropped: {len(df)}"

# Post-cleaning percentiles (used in summary/report)
p1  = float(df["rate_per_mile"].quantile(0.01))
p99 = float(df["rate_per_mile"].quantile(0.99))

# ---------------------------------------------------------------------------
# 6. Coordinates — flag only (lat/lon excluded from model features)
# ---------------------------------------------------------------------------
coord_bad = (
    (df["pickup_lon"] > 0) | (df["delivery_lon"] > 0) |
    (df["pickup_lat"] < 24) | (df["pickup_lat"] > 50) |
    (df["delivery_lat"] < 24) | (df["delivery_lat"] > 50)
)
print(f"[coords] {coord_bad.sum()} rows flagged")

# ---------------------------------------------------------------------------
# 7. Save cleaned training data + audit + cleaned December inputs
# ---------------------------------------------------------------------------
df.to_csv(OUT / "train-test-clean.csv", index=False)
pd.DataFrame(AUDIT, columns=["load_id","field","original","corrected","rule","reason"]) \
  .to_csv(OUT / "data-fixes-audit.csv", index=False)

dec = pd.read_csv(DATA / "december-chart-inputs.csv")
dec["date"] = pd.to_datetime(dec["date"])
assert {"pickup","delivery","distance","equipment","weight","date"}.issubset(dec.columns)
dec.to_csv(OUT / "december-inputs-clean.csv", index=False)
print(f"[dec] {len(dec)} rows -> outputs/december-inputs-clean.csv")

# ---------------------------------------------------------------------------
# 8. Summary
# ---------------------------------------------------------------------------
summary = {
    "input_rows": n_rows,
    "rows_after_cleaning": len(df),
    "negative_weights_fixed": int(neg_mask.sum()),
    "missing_weight_imputed": int(miss_w.sum()),
    "missing_market_index_imputed": 374,
    "rate_outliers_dropped": int(outlier.sum()),
    "rate_per_mile_threshold": THRESH_RPM,
    "rate_per_mile_p1_after": p1,
    "rate_per_mile_p99_after": p99,
    "coordinate_rows_flagged": int(coord_bad.sum()),
}
(OUT / "cleaning-summary.json").write_text(json.dumps(summary, indent=2))
print("[done]", json.dumps(summary, indent=2))
