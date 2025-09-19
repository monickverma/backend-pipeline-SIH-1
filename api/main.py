# api/main.py
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from api import schemas, db, utils
from api.db import SessionLocal, Feedback
from sqlalchemy.orm import Session
import json
import os
from typing import List

app = FastAPI(title="Internship Recommender API")

# CORS: allow Expo dev origin(s)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to your explicit origin(s) in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependency: DB session
def get_db():
    db_sess = SessionLocal()
    try:
        yield db_sess
    finally:
        db_sess.close()

@app.on_event("startup")
def startup_event():
    # ensure DB exists
    db.init_db()
    # load model once (lazy load inside utils)
    utils.load_model()

@app.get("/", tags=["status"])
def root():
    return {"status": "ok", "message": "Internship recommender API running."}

@app.get("/status", tags=["status"])
def status():
    # quick info
    mdl = utils.load_model()
    model_info = {}
    if isinstance(mdl, dict) and "model" in mdl:
        model_obj = mdl["model"]
        model_info["classes"] = list(model_obj.classes_)
    else:
        model_info["classes"] = list(mdl.classes_)
    return {"model": model_info, "num_internships": len(utils.pre.df)}

@app.post("/recommend", response_model=schemas.RecommendOut, tags=["recs"])
def recommend(candidate: schemas.CandidateIn, top_k: int = 5):
    try:
        r = utils.recommend(candidate.dict(), top_k=top_k)
        return {
            "candidate": candidate,
            "match_probability": r["probability"],
            "recommendations": [
                {
                    "id": None,
                    "JobTitle": rec["JobTitle"],
                    "CompanyName": rec["CompanyName"],
                    "States": rec["States"],
                    "JobType": rec["JobType"],
                    "match_score": rec["match_score"],
                } for rec in r["recommendations"]
            ],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/internships", tags=["data"])
def list_internships(limit: int = 50, q: str = None):
    df = utils.pre.df.copy()
    if q:
        qlow = q.lower()
        df = df[df["Job Title"].str.lower().str.contains(qlow, na=False)]
    df = df.head(limit)
    out = df[["Job Title", "Company Name", "States", "Job Type"]].to_dict(orient="records")
    return {"count": len(out), "results": out}

@app.post("/feedback", tags=["feedback"])
def post_feedback(feedback: schemas.FeedbackIn, db_sess: Session = Depends(get_db)):
    label_map = {"Applied": 1, "Shortlist": 1, "Ignored": 0, "Rejected": 0}
    label = label_map.get(feedback.action, 0)
    fb = Feedback(
        candidate_id=feedback.candidate_id,
        internship_id=feedback.internship_id,
        action=feedback.action,
        label=label,
        note=feedback.note,
    )
    db_sess.add(fb)
    db_sess.commit()
    return {"status": "ok", "id": fb.id}
