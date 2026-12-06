"""
Week 3 Project: Python & Data Wrangling
Clean a messy dataset in Pandas - handle missing values, filter rows, create new columns.
Dataset: data.csv (workout data: Duration, Date, Pulse, Maxpulse, Calories)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD & INSPECT
df = pd.read_csv("data.csv")
print("RAW SHAPE:", df.shape)
print(df.isnull().sum(), "\n")
print("Duplicates:", df.duplicated().sum(), "\n")

# 2. FIX DATE COLUMN (stray apostrophes, mixed format 20201226, missing value)
df["Date"] = df["Date"].astype(str).str.replace("'", "", regex=False).str.strip()
df["Date"] = pd.to_datetime(df["Date"].replace({"nan": np.nan}),
                            format="mixed", errors="coerce")
df = df.dropna(subset=["Date"])             # row with no date cannot be used

# 3. REMOVE DUPLICATES
df = df.drop_duplicates().reset_index(drop=True)

# 4. HANDLE MISSING VALUES (Calories) -> fill with median
df["Calories"] = df["Calories"].fillna(df["Calories"].median())

# 5. FIX WRONG VALUES
df.loc[df["Duration"] > 180, "Duration"] = 45               # 450 is a typo for 45
swap = df["Maxpulse"] < df["Pulse"]                          # Maxpulse can't be < Pulse
df.loc[swap, ["Pulse", "Maxpulse"]] = df.loc[swap, ["Maxpulse", "Pulse"]].values

# 6. FILTER ROWS
high_burn = df[(df["Duration"] >= 45) & (df["Calories"] > 300)]
print("High-burn sessions (>=45 min, >300 cal):", len(high_burn), "\n")

# 7. CREATE NEW COLUMNS
df["Cal_per_min"] = (df["Calories"] / df["Duration"]).round(2)
df["Weekday"] = df["Date"].dt.day_name()
df["Intensity"] = pd.cut(df["Maxpulse"], bins=[0, 120, 135, 200],
                         labels=["Low", "Medium", "High"])
df["Pulse_range"] = df["Maxpulse"] - df["Pulse"]

# 8. SUMMARY
print("CLEANED SHAPE:", df.shape)
print("Missing values left:", df.isnull().sum().sum())
print(df.head(10).to_string(), "\n")
print(df.describe().round(2).to_string())
print("\nAvg calories by intensity:\n", df.groupby("Intensity", observed=True)["Calories"].mean().round(1))

# 9. VISUALISATION
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
sns.lineplot(data=df, x="Date", y="Calories", marker="o", ax=ax[0, 0]); ax[0, 0].set_title("Calories Over Time")
ax[0, 0].tick_params(axis="x", rotation=45)
sns.histplot(df["Calories"], bins=8, kde=True, ax=ax[0, 1]); ax[0, 1].set_title("Calories Distribution")
sns.scatterplot(data=df, x="Pulse", y="Calories", hue="Intensity", ax=ax[1, 0]); ax[1, 0].set_title("Pulse vs Calories")
sns.heatmap(df[["Duration", "Pulse", "Maxpulse", "Calories"]].corr(), annot=True, cmap="coolwarm", ax=ax[1, 1])
ax[1, 1].set_title("Correlation")
plt.tight_layout(); plt.savefig("week3_plots.png", dpi=150)

# 10. SAVE
df.to_csv("cleaned_data.csv", index=False)
print("\nSaved cleaned_data.csv and week3_plots.png")
