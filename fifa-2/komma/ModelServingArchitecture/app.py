from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from typing import Dict, Any, List
import pandas as pd
import numpy as np
from datetime import datetime
import json
import os

import sys
sys.path.insert(0, os.path.dirname(__file__))

from data_collection import collect_all_data
from preprocessing import MatchPreprocessor
from model_trainer import FIFAMatchPredictor
from monte_carlo import FIFA2026Simulator
from models import init_db

app = FastAPI(
    title="FIFA 2026 Prediction API",
    description="Backend service for match predictions and tournament simulation."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_CACHED_DATA = {}
_CACHED_MODEL = None
_CACHED_PREPROCESSOR = None


def load_data() -> Dict[str, Any]:
    """Load and cache all data"""
    global _CACHED_DATA
    if not _CACHED_DATA:
        print("🌐 Fetching and caching FIFA data...")
        _CACHED_DATA = collect_all_data()
    return _CACHED_DATA


def load_model():
    """Train or load model (cached)"""
    global _CACHED_MODEL, _CACHED_PREPROCESSOR
    if _CACHED_MODEL is None:
        data = load_data()
        _CACHED_PREPROCESSOR = MatchPreprocessor()
        processed_df = _CACHED_PREPROCESSOR.prepare_training_data(data['matches'], data['rankings'])
        train_df, test_df = _CACHED_PREPROCESSOR.split_temporal(processed_df, test_size=0.2)
        
        _CACHED_MODEL = FIFAMatchPredictor()
        if not _CACHED_MODEL.load_model():
            _CACHED_MODEL.train(train_df, _CACHED_PREPROCESSOR.get_feature_columns())
    
    return _CACHED_MODEL, _CACHED_PREPROCESSOR


@app.on_event("startup")
async def startup_event():
    """Initialize database and load model on startup"""
    print("🚀 Starting FIFA 2026 Prediction API...")
    init_db()
    load_model()
    print("✅ API ready!")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "online", "message": "FIFA 2026 Prediction API is running"}


@app.get("/api/data")
async def get_data():
    """Get all rankings and qualified teams data"""
    try:
        data = load_data()
        return {
            "rankings": json.loads(data['rankings'].to_json(orient='records')),
            "qualified_teams": data['qualified_teams'],
            "total_teams": len(data['rankings']),
            "total_matches": len(data['matches']),
            "qualified_count": len(data['qualified_teams'])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/rankings")
async def get_rankings(limit: int = 50):
    """Get FIFA rankings (top N teams)"""
    try:
        data = load_data()
        rankings = data['rankings'].head(limit)
        return {
            "rankings": json.loads(rankings.to_json(orient='records')),
            "total": len(data['rankings'])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/teams")
async def get_teams():
    """Get list of all teams"""
    try:
        data = load_data()
        teams = sorted(data['rankings']['team'].tolist())
        return {"teams": teams}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict")
async def predict_match(payload: Dict[str, str]):
    """Predict match outcome between two teams"""
    try:
        home_team = payload.get('home_team')
        away_team = payload.get('away_team')
        
        if not home_team or not away_team:
            raise HTTPException(status_code=400, detail="Both home_team and away_team are required")
        
        if home_team == away_team:
            raise HTTPException(status_code=400, detail="Teams must be different")
        
        data = load_data()
        predictor, preprocessor = load_model()
        
        features = preprocessor.prepare_prediction_features(home_team, away_team, data['rankings'])
        prediction = predictor.predict_match(home_team, away_team, features)
        
        home_rank = data['rankings'][data['rankings']['team'] == home_team]['rank'].values
        away_rank = data['rankings'][data['rankings']['team'] == away_team]['rank'].values
        
        return {
            "prediction": prediction,
            "home_team": {
                "name": home_team,
                "rank": int(home_rank[0]) if len(home_rank) > 0 else None,
                "qualified": home_team in data['qualified_teams']
            },
            "away_team": {
                "name": away_team,
                "rank": int(away_rank[0]) if len(away_rank) > 0 else None,
                "qualified": away_team in data['qualified_teams']
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/simulate")
async def run_simulation(payload: Dict[str, int]):
    """Run Monte Carlo tournament simulation"""
    try:
        n_simulations = payload.get('n_simulations', 1000)
        
        if n_simulations < 100 or n_simulations > 10000:
            raise HTTPException(status_code=400, detail="n_simulations must be between 100 and 10000")
        
        data = load_data()
        predictor, preprocessor = load_model()
        
        simulator = FIFA2026Simulator(predictor, preprocessor, data['rankings'])
        groups = simulator.create_groups(data['qualified_teams'])
        results = simulator.run_full_simulation(groups, n_simulations)
        
        finalist_probs = [
            {"team": team, "probability": float(prob)}
            for team, prob in sorted(results.finalist_probabilities.items(), 
                                   key=lambda x: x[1], reverse=True)
        ]
        
        groups_data = [
            {
                "name": group.name,
                "teams": group.teams
            }
            for group in groups
        ]
        
        return {
            "n_simulations": n_simulations,
            "finalist_probabilities": finalist_probs,
            "groups": groups_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/overview")
async def get_overview():
    """Get overview statistics"""
    try:
        data = load_data()
        predictor, preprocessor = load_model()
        
        return {
            "qualified_teams": len(data['qualified_teams']),
            "total_teams": len(data['rankings']),
            "historical_matches": len(data['matches']),
            "model_accuracy": "~65%",
            "remaining_slots": 48 - len(data['qualified_teams'])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
