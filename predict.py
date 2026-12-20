"""
predict.py — validation_predictions.csv + December predictions
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT  = ROOT / "outputs"

model    = lgb.Booster(model_file=str(OUT / "model.txt"))
cat_cats = json.loads((OUT / "cat_categories.json").read_text())

FEATURES = ["pickup","delivery","distance","equipment","weight",
            "weight_per_mile","dow","dom","doy"]

def prep(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["dow"]             = df["date"].dt.dayofweek
    df["dom"]             = df["date"].dt.day
    df["doy"]             = df["date"].dt.dayofyear
    df["weight_per_mile"] = df["weight"] / df["distance"]
    for c, cats in cat_cats.items():
        df[c] = pd.Categorical(df[c].astype(str), categories=cats)
    return df

val = prep(pd.read_csv(DATA / "validation.csv"))
val["predicted_rate"] = (model.predict(val[FEATURES]) * val["distance"].values).round(2)
tmpl = pd.read_csv(DATA / "validation-predictions-template.csv")
out = tmpl[["load_id"]].merge(val[["load_id","predicted_rate"]], on="load_id", how="left")
out.to_csv(ROOT / "validation_predictions.csv", index=False)
print(f"[val] wrote validation_predictions.csv ({len(out)} rows)")

dec = prep(pd.read_csv(OUT / "december-inputs-clean.csv"))
dec["predicted_rate"] = (model.predict(dec[FEATURES]) * dec["distance"].values).round(2)
dec[["pickup","delivery","distance","equipment","weight","date","predicted_rate"]] \
   .to_csv(OUT / "december-predictions.csv", index=False)
print(f"[dec] wrote outputs/december-predictions.csv ({len(dec)} rows)")