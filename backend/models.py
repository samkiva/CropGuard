from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, func
from .database import Base

class Scan(Base):
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    prediction = Column(String)
    confidence = Column(Float)
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    is_verified = Column(Boolean, default=False)
