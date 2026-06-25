from fastapi import FastAPI, Depends, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict
from datetime import datetime
import json

from auth import verify_token, create_access_token, authenticate_user, check_permission
from ab_testing import ABTestFramework, ABTestConfig
from budget_optimizer import BudgetOptimizer, ChannelBudget

app = FastAPI(
    title="MultiTouch Attribution API",
    description="Real-time multi-touch attribution scoring engine",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
ab_framework = ABTestFramework()
budget_optimizer = BudgetOptimizer()

# Pydantic models
class Touchpoint(BaseModel):
    channel: str
    timestamp: datetime
    cost: float


class UserJourneyInput(BaseModel):
    user_id: str
    touchpoints: List[Touchpoint]
    converted: bool
    conversion_value: float = 100.0


class AttributionScoreResponse(BaseModel):
    user_id: str
    model_scores: Dict[str, Dict[str, float]]
    recommended_model: str
    confidence: float


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str
    role: str


class ABTestRequest(BaseModel):
    test_name: str
    control_model: str
    variant_model: str
    sample_size: int = 1000


class BudgetAllocationRequest(BaseModel):
    total_budget: float
    method: str = "roi"  # roi, roas, proportional


# ============ AUTHENTICATION ============
@app.post("/auth/login", response_model=TokenResponse)
async def login(request: LoginRequest):
    """Login and get JWT token"""
    user = authenticate_user(request.email, request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials"
        )
    
    token = create_access_token(user["email"], user["role"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "role": user["role"]
    }


# ============ ATTRIBUTION SCORING ============
@app.post("/attribution/score", response_model=AttributionScoreResponse)
async def score_journey(
    journey: UserJourneyInput,
    token_data: dict = Depends(check_permission("read"))
):
    """Score user journey with all attribution models"""
    
    # Simulate attribution scoring
    models = {
        "last_click": {"final_channel": 100.0},
        "linear": {},
        "time_decay": {},
        "position_based": {},
        "markov": {},
        "xgboost": {}
    }
    
    # Equal distribution for demo
    equal_share = journey.conversion_value / len(journey.touchpoints)
    for model in models:
        for i, touch in enumerate(journey.touchpoints):
            if model not in models:
                models[model] = {}
            models[model][touch.channel] = equal_share
    
    # Find best model
    best_model = "xgboost"
    confidence = 0.85
    
    return {
        "user_id": journey.user_id,
        "model_scores": models,
        "recommended_model": best_model,
        "confidence": confidence
    }


@app.get("/attribution/models")
async def get_available_models(
    token_data: dict = Depends(check_permission("read"))
):
    """List all available attribution models"""
    
    return {
        "models": [
            {
                "name": "last_click",
                "description": "100% credit to final touchpoint",
                "latency_ms": 0.5,
                "accuracy": 0.347
            },
            {
                "name": "linear",
                "description": "Equal credit to all touches",
                "latency_ms": 1.0,
                "accuracy": 0.560
            },
            {
                "name": "time_decay",
                "description": "Recent touches weighted more",
                "latency_ms": 1.2,
                "accuracy": 0.544
            },
            {
                "name": "position_based",
                "description": "First + Last weighted (40% each)",
                "latency_ms": 1.1,
                "accuracy": 0.560
            },
            {
                "name": "markov",
                "description": "Probabilistic state transitions",
                "latency_ms": 5.0,
                "accuracy": 0.620
            },
            {
                "name": "xgboost",
                "description": "ML-based credit assignment",
                "latency_ms": 8.0,
                "accuracy": 0.780
            }
        ]
    }


# ============ A/B TESTING ============
@app.post("/ab-testing/create")
async def create_ab_test(
    request: ABTestRequest,
    token_data: dict = Depends(check_permission("write"))
):
    """Create new A/B test for attribution models"""
    
    config = ABTestConfig(
        test_name=request.test_name,
        control_model=request.control_model,
        variant_model=request.variant_model,
        sample_size=request.sample_size
    )
    
    test_id = ab_framework.create_test(config)
    
    return {
        "test_id": test_id,
        "status": "created",
        "control_model": request.control_model,
        "variant_model": request.variant_model,
        "sample_size": request.sample_size,
        "created_at": datetime.utcnow().isoformat()
    }


@app.get("/ab-testing/{test_id}/status")
async def get_test_status(
    test_id: str,
    token_data: dict = Depends(check_permission("read"))
):
    """Get status of running A/B test"""
    
    try:
        status = ab_framework.get_test_status(test_id)
        return status
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/ab-testing/{test_id}/record")
async def record_test_result(
    test_id: str,
    journey: UserJourneyInput,
    model_used: str = Query(...),
    token_data: dict = Depends(check_permission("write"))
):
    """Record journey result for A/B test"""
    
    try:
        attribution_accuracy = 0.85  # Simulated
        roi_impact = journey.conversion_value * 1.2  # Simulated
        
        ab_framework.record_journey(test_id, model_used, attribution_accuracy, roi_impact)
        
        return {
            "test_id": test_id,
            "recorded": True,
            "model_used": model_used
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/ab-testing/{test_id}/results")
async def get_test_results(
    test_id: str,
    metric: str = Query("accuracy", description="Metric to analyze"),
    token_data: dict = Depends(check_permission("read"))
):
    """Get current test results"""
    
    try:
        recommendation = ab_framework.recommend_winner(test_id, metric)
        return recommendation
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/ab-testing/{test_id}/stop")
async def stop_ab_test(
    test_id: str,
    token_data: dict = Depends(check_permission("write"))
):
    """Stop A/B test and get final results"""
    
    try:
        results = ab_framework.stop_test(test_id)
        return results
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ============ BUDGET OPTIMIZATION ============
@app.post("/budget/optimize")
async def optimize_budget(
    request: BudgetAllocationRequest,
    token_data: dict = Depends(check_permission("write"))
):
    """Get budget reallocation recommendations"""
    
    # Simulated channel data
    channels = {
        "google_search": {
            "budget": 50000,
            "revenue": 150000,
            "conversions": 300,
            "avg_cost": 100
        },
        "facebook": {
            "budget": 40000,
            "revenue": 100000,
            "conversions": 200,
            "avg_cost": 100
        },
        "instagram": {
            "budget": 30000,
            "revenue": 60000,
            "conversions": 150,
            "avg_cost": 100
        },
        "display": {
            "budget": 20000,
            "revenue": 30000,
            "conversions": 100,
            "avg_cost": 100
        },
        "email": {
            "budget": 10000,
            "revenue": 50000,
            "conversions": 250,
            "avg_cost": 20
        }
    }
    
    channel_budgets = budget_optimizer.analyze_channel_performance(channels)
    allocation = budget_optimizer.calculate_optimal_allocation(
        channel_budgets,
        request.total_budget,
        request.method
    )
    
    return {
        "method": request.method,
        "total_budget": request.total_budget,
        "allocation": allocation
    }


@app.get("/budget/recommendations")
async def get_budget_recommendations(
    token_data: dict = Depends(check_permission("read"))
):
    """Get channel-level budget recommendations"""
    
    # Simulated data
    channels = {
        "google_search": {
            "budget": 50000,
            "revenue": 150000,
            "conversions": 300,
            "avg_cost": 100
        },
        "facebook": {
            "budget": 40000,
            "revenue": 100000,
            "conversions": 200,
            "avg_cost": 100
        },
        "instagram": {
            "budget": 30000,
            "revenue": 60000,
            "conversions": 150,
            "avg_cost": 100
        },
        "display": {
            "budget": 20000,
            "revenue": 30000,
            "conversions": 100,
            "avg_cost": 100
        },
        "email": {
            "budget": 10000,
            "revenue": 50000,
            "conversions": 250,
            "avg_cost": 20
        }
    }
    
    channel_budgets = budget_optimizer.analyze_channel_performance(channels)
    recommendations = budget_optimizer.get_channel_recommendations(channel_budgets)
    
    return {
        "recommendations": recommendations
    }


# ============ HEALTH & INFO ============
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.get("/")
async def root():
    """API info"""
    return {
        "name": "MultiTouch Attribution API",
        "version": "1.0.0",
        "endpoints": {
            "auth": "/auth/login",
            "attribution": "/attribution/score",
            "ab_testing": "/ab-testing/create",
            "budget": "/budget/optimize"
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
