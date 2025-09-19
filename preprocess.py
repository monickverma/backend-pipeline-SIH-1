import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("../data/Aicte Intership Dataset.csv")

print("Columns:", df.columns.tolist())
print(df.head())

# --- Handle missing 'SkillsRequired' ---
# Since AICTE dataset doesn’t provide skills, we’ll add an empty list for each row.
df["SkillsRequired"] = [[] for _ in range(len(df))]

# --- Encode Job Title as proxy for sector ---
sector_enc = LabelEncoder()
df["sector_enc"] = sector_enc.fit_transform(df["Job Title"].astype(str))

# --- Encode Job Type (On-site / Remote / Hybrid etc.) ---
mode_enc = LabelEncoder()
df["mode_enc"] = mode_enc.fit_transform(df["Job Type"].astype(str))

# --- Encode location (States) ---
loc_enc = LabelEncoder()
df["location_enc"] = loc_enc.fit_transform(df["States"].astype(str))

# --- Feature matrix ---
X = df[["sector_enc", "mode_enc", "location_enc"]]

# --- Dummy target (y) ---
# Since AICTE dataset doesn’t have labels (like Recommended),
# we use dummy 0/1 for now, so training works.
np.random.seed(42)
y = np.random.randint(0, 2, size=len(df))

print("Feature shape:", X.shape)
print("Target shape:", y.shape)
