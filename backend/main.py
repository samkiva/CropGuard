from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List, Dict
from . import models
from .database import SessionLocal, engine
from pydantic import BaseModel
from sqlalchemy import func

# Create tables
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="CropGuard Edge API")

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

from datetime import datetime

# Pydantic Models
class ScanCreate(BaseModel):
    filename: str
    prediction: str
    confidence: float

class ScanRead(ScanCreate):
    id: int
    timestamp: datetime
    is_verified: bool

    class Config:
        from_attributes = True

# Endpoints
@app.post("/scans/", response_model=ScanRead)
def create_scan(scan: ScanCreate, db: Session = Depends(get_db)):
    db_scan = models.Scan(**scan.dict())
    db.add(db_scan)
    db.commit()
    db.refresh(db_scan)
    return db_scan

@app.get("/scans/", response_model=List[ScanRead])
def read_scans(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    scans = db.query(models.Scan).order_by(models.Scan.timestamp.desc()).offset(skip).limit(limit).all()
    # Convert timestamp to string for simple serialization if needed, 
    # but Pydantic handles datetime usually. 
    # However, to be safe and match the schema above if we used str:
    # We will let Pydantic handle the datetime -> str conversion automatically 
    # if the type in Pydantic is str and the object is datetime, it might need config.
    # Actually, let's update ScanRead to use datetime type or allow Pydantic to coerc.
    return scans

@app.get("/stats/")
def get_stats(db: Session = Depends(get_db)):
    total_scans = db.query(models.Scan).count()
    
    # Aggregation by prediction
    stats = db.query(models.Scan.prediction, func.count(models.Scan.prediction)).group_by(models.Scan.prediction).all()
    
    stats_dict = {prediction: count for prediction, count in stats}
    
    return {
        "total_scans": total_scans,
        "disease_breakdown": stats_dict
    }
