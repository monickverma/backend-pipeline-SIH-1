import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# Load dataset
df = pd.read_csv("../data/Job Datsset.csv")
print("Columns:", df.columns.tolist())
print(df.head())

# --- Process user skills ---
df["User_Skills"] = df["User_Skills"].apply(lambda x: [s.strip().lower() for s in str(x).split(",")])

mlb_user = MultiLabelBinarizer()
user_skills_encoded = mlb_user.fit_transform(df["User_Skills"])
user_skills_df = pd.DataFrame(user_skills_encoded, columns=[f"user_skill__{s}" for s in mlb_user.classes_])

# --- Process job requirements ---
df["Job_Requirements"] = df["Job_Requirements"].apply(lambda x: [s.strip().lower() for s in str(x).split(",")])

mlb_job = MultiLabelBinarizer()
job_skills_encoded = mlb_job.fit_transform(df["Job_Requirements"])
job_skills_df = pd.DataFrame(job_skills_encoded, columns=[f"job_skill__{s}" for s in mlb_job.classes_])

# --- Feature: skill overlap ---
def overlap(a, b):
    aset, bset = set(a), set(b)
    return len(aset & bset), (len(aset & bset) / len(aset | bset) if aset | bset else 0.0)

df["skill_overlap_count"], df["skill_jaccard"] = zip(*df.apply(lambda r: overlap(r["User_Skills"], r["Job_Requirements"]), axis=1))

# --- Build final X ---
X = pd.concat([user_skills_df, job_skills_df, df[["skill_overlap_count", "skill_jaccard"]]], axis=1)

# --- Target y ---
y = df["Recommended"].astype(int).values

print("Feature matrix shape:", X.shape)
print("Target distribution:", np.bincount(y))

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- Train model ---
model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

# --- Evaluate ---
y_pred = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

# --- Save model and encoders ---
joblib.dump({
    "model": model,
    "mlb_user": mlb_user,
    "mlb_job": mlb_job,
    "feature_columns": X.columns.tolist()
}, "public_data_model.pkl")

print("\n✅ Model saved as public_data_model.pkl")
