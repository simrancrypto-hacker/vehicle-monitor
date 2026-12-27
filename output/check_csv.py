import pandas as pd

df = pd.read_csv("output/events.csv")
print("Rows:", len(df))
print("Unique IDs:", df["track_id"].nunique())
print("Duplicate IDs:", len(df) - df["track_id"].nunique())
print(df["vehicle_type"].value_counts())
print(df["direction"].value_counts())