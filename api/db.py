# api/db.py
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import datetime
import os

DB_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "feedback.db")
ENGINE = create_engine(f"sqlite:///{DB_FILE}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=ENGINE, autoflush=False, autocommit=False)
Base = declarative_base()

class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True, index=True)
    candidate_id = Column(String, index=True, nullable=True)  # optional
    internship_id = Column(String, index=True, nullable=True)
    action = Column(String, nullable=False)  # e.g., "Applied", "Ignored", "Shortlist"
    label = Column(Integer, nullable=False)  # 1 or 0
    note = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

def init_db():
    Base.metadata.create_all(bind=ENGINE)
