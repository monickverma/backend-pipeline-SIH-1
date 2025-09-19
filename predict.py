import pandas as pd
import joblib
import numpy as np
import json
import difflib
from preprocess import sector_enc, mode_enc, loc_enc, df, X

# Load trained model
model = joblib.load("internship_model.pkl")

# Load candidate profile
with open("candidate.json", "r") as f:
    candidate = json.load(f)

print("Candidate profile:", candidate)

# --- Helper function for fuzzy matching ---
def fuzzy_encode(value, encoder, field_name):
    all_classes = list(encoder.classes_)
    best_match = difflib.get_close_matches(value, all_classes, n=1, cutoff=0.3)
    if best_match:
        encoded_val = encoder.transform([best_match[0]])[0]
        print(f"✅ {field_name} matched to: {best_match[0]}")
        return [[encoded_val]]
    else:
        print(f"⚠️ {field_name} '{value}' not recognized, defaulting to 0")
        return [[0]]

# --- Encode candidate inputs ---
cand_title = fuzzy_encode(candidate["JobTitle"], sector_enc, "JobTitle")
cand_mode = fuzzy_encode(candidate["Mode"], mode_enc, "Mode")
cand_loc = fuzzy_encode(candidate["Location"], loc_enc, "Location")

# --- Combine into feature vector ---
cand_vector = np.hstack([cand_title, cand_mode, cand_loc]).reshape(1, -1)

# --- Predict probability ---
prob = model.predict_proba(cand_vector)[0][1]
print("Match probability for candidate:", round(prob, 3))

# --- Recommend top internships ---
probs = model.predict_proba(X)[:, 1]
df_with_probs = df.copy()
df_with_probs["match_score"] = probs

# Sort by score and show top 5
top_recommendations = df_with_probs.sort_values("match_score", ascending=False).head(5)
print("\nTop 5 internship recommendations:")
print(top_recommendations[["Job Title", "Company Name", "States", "Job Type", "match_score"]])

# Save to JSON
with open("recommendations.json", "w") as f:
    top_recommendations.to_json(f, orient="records", indent=4)

print("\n✅ Recommendations saved to recommendations.json")
