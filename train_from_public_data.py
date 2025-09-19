# train_from_public_data.py
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score
import joblib

DATA_DIR = "../data"

def find_csv_files(data_dir):
    return [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith(".csv")]

def try_load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        print("Failed to read", path, e)
        return None

# 1) list CSVs
files = find_csv_files(DATA_DIR)
print("CSV files found:", files)

# 2) load CSVs (attempt)
dfs = {os.path.basename(f): try_load_csv(f) for f in files}
for name, df in dfs.items():
    if df is not None:
        print(f"\n{name} columns ->", df.columns.tolist())
        print(df.head(2))

# 3) Heuristics: identify interaction file (user-job outcomes) and job-posting file
interaction_candidates = []
job_candidates = []
for name, df in dfs.items():
    if df is None:
        continue
    cols = [c.lower() for c in df.columns]
    # interaction likely has user/job/apply/outcome columns
    if any(x in cols for x in ("user_id","candidate_id","applicant_id","user")) and any(x in cols for x in ("job_id","internshipid","job")):
        interaction_candidates.append((name, df))
    # job posting likely has title, skills, description
    if any(x in cols for x in ("title","jobtitle","position")) and any(x in cols for x in ("skills","job_skills","requirements","jobdescription")):
        job_candidates.append((name, df))

print("\nInteraction files:", [n for n,_ in interaction_candidates])
print("Job posting files:", [n for n,_ in job_candidates])

# Case A: we found both an interactions and a jobs file -> merge and build (best)
if interaction_candidates and job_candidates:
    inter_name, inter_df = interaction_candidates[0]
    job_name, job_df = job_candidates[0]
    # normalize common column names
    inter = inter_df.copy()
    jobs = job_df.copy()
    # Try to find job id column names
    job_id_cols = [c for c in inter.columns if c.lower() in ("job_id","internshipid","job")]
    job_post_id_cols = [c for c in jobs.columns if c.lower() in ("job_id","internshipid","job")]
    if not job_id_cols or not job_post_id_cols:
        print("Couldn't find job id columns automatically; please inspect file column names and edit the script.")
        raise SystemExit
    inter_job_col = job_id_cols[0]
    jobs_job_col = job_post_id_cols[0]

    merged = inter.merge(jobs, left_on=inter_job_col, right_on=jobs_job_col, how="left")
    print("Merged shape:", merged.shape)
    df = merged

    # Determine the target column (common names: applied, applied_flag, outcome, hired)
    target_cols = [c for c in df.columns if c.lower() in ("applied","applied_flag","applied_yn","outcome","hired","label")]
    if target_cols:
        target_col = target_cols[0]
        print("Using target column:", target_col)
        y = df[target_col].astype(int).values
    else:
        # fallback: if there's an 'action' column, map values to label
        if 'action' in (c.lower() for c in df.columns):
            # simple mapping
            df.columns = [c.lower() for c in df.columns]
            df['label'] = df['action'].map(lambda x: 1 if str(x).lower() in ('applied','applied_online','applied_cv','shortlist','interviewed','hired') else 0)
            y = df['label'].values
        else:
            print("No explicit target found. Please pick a column to use as label or collect feedback.csv.")
            raise SystemExit

    # Feature engineering: job skills + (if present) candidate skills
    # normalize skills column names
    skills_cols = [c for c in df.columns if 'skill' in c.lower()]
    print("Detected skills columns:", skills_cols)
    # prefer job skills and candidate skills if both exist
    job_skill_col = None
    cand_skill_col = None
    for c in skills_cols:
        if 'job' in c.lower() or 'required' in c.lower() or 'skill' in c.lower():
            if job_skill_col is None:
                job_skill_col = c
        if 'candidate' in c.lower() or 'resume' in c.lower() or 'applicant' in c.lower():
            cand_skill_col = c

    # if only one skills column exists, decide whether it's job skills or candidate skills
    if not job_skill_col and skills_cols:
        job_skill_col = skills_cols[0]

    # split skills into lists
    def split_skills(x):
        if pd.isna(x): 
            return []
        if isinstance(x, list):
            return x
        return [s.strip().lower() for s in str(x).split(",") if s.strip()]

    df['job_skills_list'] = df[job_skill_col].apply(split_skills) if job_skill_col else [[] for _ in range(len(df))]
    if cand_skill_col:
        df['cand_skills_list'] = df[cand_skill_col].apply(split_skills)
    else:
        # if interactions table has a 'skills' column per user, use it; else leave candidate skills empty
        df['cand_skills_list'] = df.get('candidate_skills', [[]]*len(df))
        # note: you may need to parse resume text to extract skills later

    # feature: skill overlap count / jaccard
    def overlap(a,b):
        aset = set(a); bset = set(b)
        inters = aset & bset
        union = aset | bset
        return len(inters), (len(inters)/len(union) if union else 0.0)

    df['skill_overlap_count'] = df.apply(lambda r: overlap(r['job_skills_list'], r['cand_skills_list'])[0], axis=1)
    df['skill_jaccard'] = df.apply(lambda r: overlap(r['job_skills_list'], r['cand_skills_list'])[1], axis=1)

    # Encode job sector (if present) and job location
    cat_cols = []
    if 'sector' in (c.lower() for c in df.columns):
        df['sector_norm'] = df[[c for c in df.columns if c.lower()=='sector'][0]].astype(str).fillna('')
        cat_cols.append('sector_norm')
    if 'location' in (c.lower() for c in df.columns):
        df['location_norm'] = df[[c for c in df.columns if c.lower()=='location'][0]].astype(str).fillna('')
        cat_cols.append('location_norm')

    # Use MultiLabelBinarizer on job_skills_list (optionally candidate skills as well)
    mlb = MultiLabelBinarizer(sparse_output=False)
    J = mlb.fit_transform(df['job_skills_list'])
    skills_df = pd.DataFrame(J, columns=[f"job_skill__{s}" for s in mlb.classes_])

    # Label encode categorical columns
    label_encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        df[c+'_enc'] = le.fit_transform(df[c])
        label_encoders[c] = le

    # Build final X
    feature_cols = ['skill_overlap_count','skill_jaccard']
    # add a few encoded cats if present
    feature_cols += [c+'_enc' for c in cat_cols]
    X = pd.concat([skills_df.reset_index(drop=True), df[feature_cols].reset_index(drop=True)], axis=1)
    print("Final feature matrix shape:", X.shape)
    print("y distribution:", np.bincount(y.astype(int)))

    # Train/test split & train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("\nClassification report:\n", classification_report(y_test, y_pred))
    if len(np.unique(y))==2:
        print("ROC AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))

    # Save model and artifacts
    joblib.dump({
        'model': model,
        'mlb': mlb,
        'label_encoders': label_encoders,
        'feature_columns': X.columns.tolist()
    }, "public_data_model.pkl")
    print("Saved model bundle to public_data_model.pkl")

else:
    # Case B: no interactions found -> the dataset probably only contains job postings
    # In that case you can still train a model using heuristics:
    # For example label = 1 if job requires <= N skills that candidate has (or simulate labels using HR rules).
    print("No clear interactions + jobs pair found. If your dataset is only job postings, consider using a different dataset or create heuristic labels.")
