# api/schemas.py
from pydantic import BaseModel
from typing import Optional, List, Any

class CandidateIn(BaseModel):
    JobTitle: str
    Mode: str
    Location: str
    candidate_id: Optional[str] = None

class InternshipOut(BaseModel):
    id: Optional[Any] = None
    JobTitle: str
    CompanyName: str
    States: str
    JobType: str
    match_score: float

class RecommendOut(BaseModel):
    candidate: CandidateIn
    match_probability: float
    recommendations: List[InternshipOut]

class FeedbackIn(BaseModel):
    candidate_id: Optional[str]
    internship_id: str
    action: str  # "Applied" / "Ignored" / etc.
    note: Optional[str] = None
