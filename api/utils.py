# api/utils.py
import joblib
import difflib
import numpy as np
import pandas as pd
import warnings
import os

# Import your preprocess module (it should expose df, X, sector_enc, mode_enc, loc_enc)
# This will run preprocess.py at import time and provide encoders and the DataFrame.
import preprocess as pre

# Load model file (path relative to project root). Adjust filename if necessary.
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "internship_model.pkl")
_model_bundle = None

def load_model(path=MODEL_PATH):
    global _model_bundle
    if _model_bundle is None:
        # If you saved a single model object, joblib.load gives a model; if you have a dict, adjust.
        _model_bundle = joblib.load(path)
    return _model_bundle

def fuzzy_match(value: str, choices: list, cutoff=0.3):
    if value is None:
        return None
    best = difflib.get_close_matches(value, choices, n=1, cutoff=cutoff)
    return best[0] if best else None

def encode_candidate(candidate: dict):
    """
    Returns a DataFrame (1-row) with the same columns as pre.X
    """
    # Get encoders and X columns from preprocess
    sector_enc = pre.sector_enc
    mode_enc = pre.mode_enc
    loc_enc = pre.loc_enc
    X_cols = list(pre.X.columns)

    # fuzzy match Job Title to encoder classes
    all_titles = list(sector_enc.classes_)
    matched_title = fuzzy_match(candidate.get("JobTitle", ""), all_titles, cutoff=0.3)
    if matched_title:
        t_val = sector_enc.transform([matched_title])[0]
    else:
        # default to the most common class (0) or create safe fallback
        warnings.warn(f"JobTitle '{candidate.get('JobTitle')}' not matched; defaulting to 0")
        t_val = 0

    all_modes = list(mode_enc.classes_)
    matched_mode = fuzzy_match(candidate.get("Mode", ""), all_modes, cutoff=0.3)
    if matched_mode:
        m_val = mode_enc.transform([matched_mode])[0]
    else:
        m_val = 0

    all_locs = list(loc_enc.classes_)
    matched_loc = fuzzy_match(candidate.get("Location", ""), all_locs, cutoff=0.3)
    if matched_loc:
        l_val = loc_enc.transform([matched_loc])[0]
    else:
        l_val = 0

    # build 2D array in same order as X_cols (we built X as [sector_enc, mode_enc, location_enc])
    # But pre.X columns may be ['sector_enc', 'mode_enc', 'location_enc']
    row = np.array([[t_val, m_val, l_val]])
    # Build DataFrame for sklearn compatibility (same column names)
    df_feat = pd.DataFrame(row, columns=X_cols)
    return df_feat, {"matched_title": matched_title, "matched_mode": matched_mode, "matched_location": matched_loc}

def recommend(candidate: dict, top_k: int = 5):
    model = load_model()
    # if model is stored as dict (bundle), adapt
    if isinstance(model, dict) and "model" in model:
        mdl = model["model"]
    else:
        mdl = model

    df_feat, matched = encode_candidate(candidate)

    # predict for candidate
    probs = mdl.predict_proba(df_feat)[0]
    # find index of class 1 (if model.classes_ contains 0 and 1)
    if len(mdl.classes_) == 2:
        p = float(mdl.predict_proba(df_feat)[0][1])
    else:
        # fallback if single class
        p = float(mdl.predict_proba(df_feat)[0][0])

    # compute scores for all internships (use pre.X)
    all_probs = mdl.predict_proba(pre.X)[:, -1]  # last column = class 1 if present
    df_with = pre.df.copy()
    df_with["match_score"] = all_probs
    top = df_with.sort_values("match_score", ascending=False).head(top_k)

    # normalize output fields
    recs = []
    for _, r in top.iterrows():
        recs.append({
            "JobTitle": r["Job Title"],
            "CompanyName": r.get("Company Name", ""),
            "States": r.get("States", ""),
            "JobType": r.get("Job Type", ""),
            "match_score": float(r["match_score"])
        })

    return {"probability": p, "matched": matched, "recommendations": recs}
