"""
train.py — time split + LightGBM (Huber) + weight_per_mile
Features available in December (market_index/quote_signal excluded):
    pickup, delivery, distance, equipment, weight, weight_per_mile, dow, dom, doy
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parent
OUT  = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(OUT / "train-test-clean.csv")
df["date"] = pd.to_datetime(df["date"])
df["dow"]             = df["date"].dt.dayofweek
df["dom"]             = df["date"].dt.day
df["doy"]             = df["date"].dt.dayofyear
df["weight_per_mile"] = df["weight"] / df["distance"]

FEATURES = ["pickup","delivery","distance","equipment","weight",
            "weight_per_mile","dow","dom","doy"]
CAT      = ["pickup","delivery","equipment"]
TARGET   = "rate_per_mile"

cutoff = df["date"].quantile(0.5)
train = df[df["date"] <= cutoff].copy()
val   = df[df["date"] >  cutoff].copy()
print(f"[split] cutoff={cutoff.date()}  train={len(train)}  val={len(val)}")

cat_cats = {}
for c in CAT:
    cat_cats[c] = list(pd.Categorical(df[c].astype(str)).categories)
    train[c] = pd.Categorical(train[c].astype(str), categories=cat_cats[c])
    val[c]   = pd.Categorical(val[c].astype(str),   categories=cat_cats[c])
(OUT / "cat_categories.json").write_text(json.dumps(cat_cats))

train_set = lgb.Dataset(train[FEATURES], label=train[TARGET],
                        categorical_feature=CAT, free_raw_data=False)
val_set   = lgb.Dataset(val[FEATURES], label=val[TARGET],
                        categorical_feature=CAT, reference=train_set)

params = {
    "objective": "huber", "alpha": 1.0, "metric": "rmse",
    "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 20,
    "feature_fraction": 0.9, "bagging_fraction": 0.9, "bagging_freq": 5,
    "verbose": -1, "seed": 42,
}

model = lgb.train(params, train_set, num_boost_round=3000,
                  valid_sets=[val_set], valid_names=["val"],
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)])

pred_rpm  = model.predict(val[FEATURES])
pred_rate = pred_rpm * val["distance"].values
true_rate = val["posted_rate"].values

rmse     = mean_squared_error(true_rate, pred_rate) ** 0.5
mae      = mean_absolute_error(true_rate, pred_rate)
rmse_rpm = mean_squared_error(val[TARGET], pred_rpm) ** 0.5
print(f"[val] RMSE(posted_rate) = {rmse:.2f}")
print(f"[val] MAE (posted_rate) = {mae:.2f}")
print(f"[val] RMSE(rate/mi)     = {rmse_rpm:.3f}")

metrics = {"cutoff_date": str(cutoff.date()), "n_train": len(train), "n_val": len(val),
           "rmse_rate": float(rmse), "mae_rate": float(mae), "rmse_rpm": float(rmse_rpm),
           "best_iteration": int(model.best_iteration or 0),
           "objective": "huber", "features": FEATURES}
(OUT / "validation-metrics.json").write_text(json.dumps(metrics, indent=2))

full = df.copy()
for c in CAT:
    full[c] = pd.Categorical(full[c].astype(str), categories=cat_cats[c])
full_set = lgb.Dataset(full[FEATURES], label=full[TARGET],
                       categorical_feature=CAT, free_raw_data=False)
final = lgb.train(params, full_set, num_boost_round=int(model.best_iteration or 1000))
final.save_model(str(OUT / "model.txt"))
print("[done]", json.dumps(metrics, indent=2))