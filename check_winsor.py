import pandas as pd

orig = pd.read_csv("data/train-test.csv")
orig["rpm"] = orig["posted_rate"] / orig["distance"]
clip = orig[orig["rpm"] > 3.177]

print("=== A. clipped rows by equipment ===")
print(clip.groupby("equipment")["rpm"].agg(["count", "mean", "max"]))

print("\n=== B. clipped rows: distance distribution ===")
print(clip["distance"].describe()[["mean", "50%", "max"]].to_dict())

print("\n=== C. full-data rate/mi by equipment (context) ===")
print(orig.groupby("equipment")["rpm"].agg(["count", "mean", "median", "max"]))

print("\n=== D. clipped rows: top 15 by rpm ===")
print(clip.sort_values("rpm", ascending=False)
          [["load_id", "pickup", "delivery", "equipment", "distance", "posted_rate", "rpm"]]
          .head(15))

print("\n=== E. share of clipped rows that are short-haul (<200 mi) ===")
print((clip["distance"] < 200).mean())
