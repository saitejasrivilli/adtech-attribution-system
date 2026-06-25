from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, ForeignKey, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


class UserJourney(Base):
    __tablename__ = "user_journeys"
    
    id = Column(Integer, primary_key=True)
    user_id = Column(String(50), unique=True, nullable=False)
    touchpoints = relationship("Touchpoint", back_populates="journey")
    converted = Column(Integer, default=0)
    conversion_value = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<UserJourney user_id={self.user_id} converted={self.converted}>"


class Touchpoint(Base):
    __tablename__ = "touchpoints"
    
    id = Column(Integer, primary_key=True)
    journey_id = Column(Integer, ForeignKey("user_journeys.id"), nullable=False)
    journey = relationship("UserJourney", back_populates="touchpoints")
    channel = Column(String(50), nullable=False)
    sequence = Column(Integer, nullable=False)
    timestamp = Column(DateTime, nullable=False)
    cost = Column(Float, default=0.0)
    
    def __repr__(self):
        return f"<Touchpoint channel={self.channel} seq={self.sequence}>"


class AttributionResult(Base):
    __tablename__ = "attribution_results"
    
    id = Column(Integer, primary_key=True)
    journey_id = Column(Integer, ForeignKey("user_journeys.id"), nullable=False)
    touchpoint_id = Column(Integer, ForeignKey("touchpoints.id"), nullable=False)
    model_name = Column(String(50), nullable=False)
    credit = Column(Float, nullable=False)
    credit_percentage = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<AttributionResult model={self.model_name} credit={self.credit}>"


class ABTest(Base):
    __tablename__ = "ab_tests"
    
    id = Column(Integer, primary_key=True)
    test_name = Column(String(100), unique=True, nullable=False)
    control_model = Column(String(50), nullable=False)
    variant_model = Column(String(50), nullable=False)
    status = Column(String(20), default="active")
    sample_size = Column(Integer, default=1000)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<ABTest {self.test_name}>"


class ABTestResult(Base):
    __tablename__ = "ab_test_results"
    
    id = Column(Integer, primary_key=True)
    test_id = Column(Integer, ForeignKey("ab_tests.id"), nullable=False)
    journey_id = Column(Integer, ForeignKey("user_journeys.id"), nullable=False)
    model_used = Column(String(50), nullable=False)
    attribution_accuracy = Column(Float, default=0.0)
    roi_impact = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<ABTestResult test_id={self.test_id}>"


class BudgetRecommendation(Base):
    __tablename__ = "budget_recommendations"
    
    id = Column(Integer, primary_key=True)
    channel = Column(String(50), nullable=False)
    current_budget = Column(Float, nullable=False)
    recommended_budget = Column(Float, nullable=False)
    roi_current = Column(Float, nullable=False)
    roi_projected = Column(Float, nullable=False)
    confidence = Column(Float, default=0.8)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<BudgetRecommendation {self.channel}>"


class ModelPerformance(Base):
    __tablename__ = "model_performance"
    
    id = Column(Integer, primary_key=True)
    model_name = Column(String(50), unique=True, nullable=False)
    accuracy = Column(Float, default=0.0)
    stability = Column(Float, default=0.0)
    agreement_score = Column(Float, default=0.0)
    inference_time_ms = Column(Float, default=0.0)
    last_updated = Column(DateTime, default=datetime.utcnow)
    metadata = Column(JSON, default={})
    
    def __repr__(self):
        return f"<ModelPerformance {self.model_name}>"


def init_db(database_url="postgresql://user:password@localhost/attribution_db"):
    engine = create_engine(database_url)
    Base.metadata.create_all(engine)
    return engine
