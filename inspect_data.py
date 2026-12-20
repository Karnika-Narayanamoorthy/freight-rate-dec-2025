from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "train-test.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "inspection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_FILE}. "
        "Check that train_test.csv is inside E:\\project\\data."
    )

df = pd.read_csv(DATA_FILE)

print(f"File: {DATA_FILE}")
print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print("\nColumn names and data types:")
print(df.dtypes.to_string())

# 1. Date range
if "date" in df.columns:
    dates = pd.to_datetime(df["date"], errors="coerce")
    print("\nDate range:")
    print(f"Earliest: {dates.min()}")
    print(f"Latest:   {dates.max()}")
    print(f"Invalid or missing dates: {dates.isna().sum():,}")

# 2. Missing values
missing = df.isna().sum().rename("missing_count").to_frame()
missing["missing_percent"] = (missing["missing_count"] / len(df) * 100).round(2)
missing.to_csv(OUTPUT_DIR / "missing_values.csv")

print("\nColumns with missing values:")
print(missing[missing["missing_count"] > 0].to_string())

# 3. Duplicate rows and IDs
duplicate_rows = int(df.duplicated().sum())
print(f"\nCompletely duplicated rows: {duplicate_rows:,}")

if "load_id" in df.columns:
    duplicate_ids = int(df["load_id"].duplicated().sum())
    missing_ids = int(df["load_id"].isna().sum())
    print(f"Duplicate load_id values: {duplicate_ids:,}")
    print(f"Missing load_id values: {missing_ids:,}")

# 4. Numeric summaries and basic plausibility checks
numeric_columns = [
    column for column in
    ["posted_rate", "distance", "weight", "pickup_lat", "pickup_lon",
     "delivery_lat", "delivery_lon", "market_index", "quote_signal"]
    if column in df.columns
]

if numeric_columns:
    numeric_summary = df[numeric_columns].describe().T
    numeric_summary.to_csv(OUTPUT_DIR / "numeric_summary.csv")
    print("\nNumeric summary:")
    print(numeric_summary.to_string())

issues = []

def record_issue(column, problem, count):
    if count:
        issues.append({
            "column": column,
            "issue": problem,
            "row_count": int(count),
        })

for column in ["posted_rate", "distance", "weight"]:
    if column in df.columns:
        values = pd.to_numeric(df[column], errors="coerce")
        record_issue(column, "missing or non-numeric", values.isna().sum())
        record_issue(column, "zero or negative", (values <= 0).sum())

for column in ["pickup_lat", "delivery_lat"]:
    if column in df.columns:
        values = pd.to_numeric(df[column], errors="coerce")
        record_issue(column, "latitude outside -90 to 90",
                     ((values < -90) | (values > 90)).sum())

for column in ["pickup_lon", "delivery_lon"]:
    if column in df.columns:
        values = pd.to_numeric(df[column], errors="coerce")
        record_issue(column, "longitude outside -180 to 180",
                     ((values < -180) | (values > 180)).sum())

if "posted_rate" in df.columns:
    rate = pd.to_numeric(df["posted_rate"], errors="coerce")
    q1 = rate.quantile(0.25)
    q3 = rate.quantile(0.75)
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    outlier_count = ((rate < low_fence) | (rate > high_fence)).sum()
    record_issue("posted_rate", "outside 1.5×IQR fences (review; not automatically an error)",
                 outlier_count)
    print(f"\nPosted-rate IQR review range: {low_fence:.2f} to {high_fence:.2f}")
    print("Values outside this range are flags to review, not automatic errors.")

pd.DataFrame(issues, columns=["column", "issue", "row_count"]).to_csv(
    OUTPUT_DIR / "data_quality_flags.csv", index=False
)

# 5. Posted-rate distribution
if "posted_rate" in df.columns:
    rate = pd.to_numeric(df["posted_rate"], errors="coerce")
    rate.describe(percentiles=[0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]).to_frame(
        "posted_rate"
    ).to_csv(OUTPUT_DIR / "posted_rate_distribution.csv")

    print("\nPosted-rate distribution:")
    print(rate.describe(percentiles=[0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]).to_string())

# 6. Rate differences by equipment and route
if "posted_rate" in df.columns:
    if "equipment" in df.columns:
        by_equipment = df.groupby("equipment", dropna=False)["posted_rate"].agg(
            ["count", "mean", "median", "std"]
        ).sort_values("count", ascending=False)
        by_equipment.to_csv(OUTPUT_DIR / "rates_by_equipment.csv")

    if {"pickup", "delivery"}.issubset(df.columns):
        route_data = df.copy()
        route_data["route"] = (
            route_data["pickup"].fillna("Missing").astype(str)
            + " -> "
            + route_data["delivery"].fillna("Missing").astype(str)
        )
        by_route = route_data.groupby("route")["posted_rate"].agg(
            ["count", "mean", "median"]
        ).sort_values("count", ascending=False)
        by_route.to_csv(OUTPUT_DIR / "rates_by_route.csv")

    if "distance" in df.columns:
        distance_data = df.copy()
        distance_data["distance_band"] = pd.cut(
            pd.to_numeric(distance_data["distance"], errors="coerce"),
            bins=[0, 250, 500, 1000, 2000, np.inf],
            labels=["0–250", "251–500", "501–1,000", "1,001–2,000", "2,000+"],
            include_lowest=True,
        )
        by_distance = distance_data.groupby(
            "distance_band", observed=False
        )["posted_rate"].agg(["count", "mean", "median"])
        by_distance.to_csv(OUTPUT_DIR / "rates_by_distance_band.csv")

    if "date" in df.columns:
        date_data = df.copy()
        date_data["date"] = pd.to_datetime(date_data["date"], errors="coerce")
        date_data["month"] = date_data["date"].dt.to_period("M").astype(str)
        by_month = date_data.groupby("month")["posted_rate"].agg(
            ["count", "mean", "median"]
        )
        by_month.to_csv(OUTPUT_DIR / "rates_by_month.csv")

print(f"\nInspection finished. Results saved in:\n{OUTPUT_DIR}")