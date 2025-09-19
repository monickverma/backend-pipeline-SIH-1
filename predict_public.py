import pandas as pd
import joblib
import numpy as np
import json

# Load trained model & encoders
bundle = joblib.load("public_data_model.pkl")
model = bundle["model"]
mlb_user = bundle["mlb_user"]
mlb_job = bundle["mlb_job"]

# Load dataset
df = pd.read_csv("../data/Job Datsset.csv")

# Load candidate profile from JSON
with open("candidate.json", "r") as f:
    candidate = json.load(f)

print("Candidate profile:", candidate)

# Encode candidate skills
cand_skills = mlb_user.transform([candidate["SkillsRequired"]])  # (1, num_user_skills)

recommendations = []
for _, row in df.iterrows():
    job_reqs = [s.strip().lower() for s in str(row["Job_Requirements"]).split(",")]

    # Encode job requirements
    job_encoded = mlb_job.transform([job_reqs])

    # Skill overlap features
    cand_set, job_set = set(candidate["SkillsRequired"]), set(job_reqs)
    overlap_count = len(cand_set & job_set)
    jaccard = overlap_count / len(cand_set | job_set) if (cand_set | job_set) else 0.0
    # Combine into DataFrame with correct feature names
    features = np.hstack([cand_skills, job_encoded, [[overlap_count, jaccard]]])
    features_df = pd.DataFrame(features, columns=bundle["feature_columns"])

    # Predict probability
    prob = model.predict_proba(features_df)[0][1]
    recommendations.append({
        "Job_ID": row["Job_ID"],
        "Job_Requirements": row["Job_Requirements"],
        "Match_Probability": round(prob, 3)
    })

# Sort top 5
top_recommendations = sorted(recommendations, key=lambda x: x["Match_Probability"], reverse=True)[:5]

print("\nTop 5 internship recommendations:")
for rec in top_recommendations:
    print(rec)

# Save to JSON
with open("recommendations.json", "w") as f:
    json.dump(top_recommendations, f, indent=4)

print("\n✅ Recommendations saved to recommendations.json")
