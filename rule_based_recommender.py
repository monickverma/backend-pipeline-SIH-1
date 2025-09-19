import pandas as pd
import json

# Load internships and candidate profile
df = pd.read_csv("internships.csv")
with open("candidate.json", "r") as f:
    candidate = json.load(f)

# Preprocess skills
candidate_skills = set([s.strip().lower() for s in candidate["SkillsRequired"]])
df["SkillsRequired"] = df["SkillsRequired"].apply(lambda x: set([s.strip().lower() for s in x.split(",")]))

def score_row(row):
    # Skill overlap
    skill_matches = len(candidate_skills & row["SkillsRequired"])
    # Sector, mode, location match
    sector_match = int(row["Sector"].strip().lower() == candidate["Sector"].strip().lower())
    mode_match = int(row["Mode"].strip().lower() == candidate["Mode"].strip().lower())
    location_match = int(row["Location"].strip().lower() == candidate["Location"].strip().lower())
    # Weighted score: skills (2x), sector/mode/location (1x each)
    return skill_matches * 2 + sector_match + mode_match + location_match

df["match_score"] = df.apply(score_row, axis=1)

top_recommendations = df.sort_values("match_score", ascending=False).head(5)

print("Top 5 internship recommendations (rule-based):")
print(top_recommendations[["Title", "Company", "Location", "Mode", "Sector", "match_score"]])

# Save to JSON
output = top_recommendations[["Title", "Company", "Location", "Mode", "Sector", "match_score"]].to_dict(orient="records")
with open("recommendations.json", "w") as f:
    json.dump(output, f, indent=4)

print("\nRecommendations saved to recommendations.json")
