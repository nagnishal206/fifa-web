# FIFA 2026 World Cup Prediction System

An AI-powered prediction system for FIFA 2026 World Cup matches using machine learning, real historical data, and Monte Carlo simulation.

## Overview

This is a full-stack web application that provides:
- **Match Predictions**: AI-powered predictions for any matchup between national teams
- **Tournament Simulation**: Monte Carlo simulation to estimate finalist probabilities
- **Team Analytics**: FIFA rankings visualization and team statistics
- **Data Explorer**: Browse real FIFA rankings and historical match data

## Recent Changes (November 6, 2025)

### Architecture Update
- **Converted from Streamlit to FastAPI + Custom Frontend**
  - Backend: FastAPI REST API serving prediction endpoints
  - Frontend: Modern HTML/CSS/JS dashboard with dark theme
  - Database: PostgreSQL (production) / SQLite (development fallback)
  
### Project Structure
```
komma/
├── ModelServingArchitecture/
│   ├── app.py                 # FastAPI backend with API endpoints
│   ├── data_collection.py     # Web scraping & FIFA data collection
│   ├── preprocessing.py       # Feature engineering for ML model
│   ├── model_trainer.py       # XGBoost model training & inference
│   ├── monte_carlo.py         # Tournament simulation engine
│   ├── models.py              # Database models (SQLAlchemy)
│   └── models/                # Trained ML models
├── main.py                    # Application entry point
├── index.html                 # Frontend dashboard
├── style.css                  # Dark theme styling
├── script.js                  # Frontend logic & API calls
└── pyproject.toml             # Python dependencies
```

## Technology Stack

### Backend
- **FastAPI**: Modern, fast web framework for building APIs
- **XGBoost**: Gradient boosting for match outcome predictions (~65% accuracy)
- **SQLAlchemy**: Database ORM with PostgreSQL/SQLite support
- **pandas & numpy**: Data manipulation and analysis
- **BeautifulSoup**: Web scraping FIFA rankings

### Frontend
- **Vanilla JavaScript**: SPA-style navigation
- **Plotly.js**: Interactive charts and visualizations
- **Custom CSS**: Dark theme optimized for data dashboards

### Deployment
- **Uvicorn**: ASGI server for FastAPI
- **Replit Autoscale**: Serverless deployment (scales to zero when idle)

## Features

### 1. Real Data Integration
- FIFA rankings from multiple sources (GitHub, FIFA.com, Wikipedia)
- Historical match data (280+ real international matches)
- 27 qualified teams + 21 provisional teams (top FIFA rankings)
- Automatic fallback to snapshots when live sources unavailable

### 2. Match Prediction Engine
- XGBoost multiclass classifier (Home Win / Draw / Away Win)
- 65% validation accuracy on historical data
- Probability outputs with confidence scores
- Features: rank difference, points difference, form scores, competition weights

### 3. Tournament Simulator
- Monte Carlo simulation (100-10,000 iterations)
- Simulates full FIFA 2026 format:
  - 12 groups of 4 teams (48 teams total)
  - Group stage round-robin
  - Top 2 per group + 8 best 3rd place teams advance
  - Knockout rounds through finals
- Finalist probability estimation for all teams

### 4. Interactive Dashboard
- **Home**: Overview statistics and key metrics
- **Match Predictions**: Select any two teams for instant predictions
- **Tournament Simulator**: Run Monte Carlo simulations
- **Team Analytics**: Browse FIFA rankings (top 50)
- **Data Explorer**: View system information and data sources

## API Endpoints

The backend exposes the following REST API endpoints:

- `GET /` - Health check
- `GET /api/data` - Get all rankings and qualified teams
- `GET /api/rankings?limit=50` - Get top N FIFA rankings
- `GET /api/teams` - Get list of all teams
- `POST /api/predict` - Predict match outcome
  ```json
  {
    "home_team": "Argentina",
    "away_team": "Brazil"
  }
  ```
- `POST /api/simulate` - Run Monte Carlo simulation
  ```json
  {
    "n_simulations": 1000
  }
  ```
- `GET /api/overview` - Get overview statistics

## Running Locally

The app is already configured to run automatically in Replit. The workflow runs:
```bash
cd komma && python main.py
```

This starts the FastAPI server on port 5000 with:
- Auto-reload enabled
- Host: 0.0.0.0 (accessible from Replit proxy)
- Frontend served from `/` (index.html)
- API endpoints at `/api/*`

## Dependencies

All Python dependencies are managed via `uv` and defined in `pyproject.toml`:
- fastapi, uvicorn (web server)
- streamlit (legacy, can be removed)
- pandas, numpy, scikit-learn, xgboost (ML & data)
- sqlalchemy, psycopg2-binary (database)
- beautifulsoup4, lxml, trafilatura (web scraping)
- plotly (visualizations)
- apscheduler (automated updates)

## Database

The system supports both PostgreSQL (production) and SQLite (development):
- **PostgreSQL**: When `DATABASE_URL` environment variable is set
- **SQLite**: Fallback to `fifa2026.db` when DATABASE_URL is not available

Database includes tables for:
- Teams (FIFA rankings, qualification status)
- Matches (historical results)
- Predictions (model predictions with confidence scores)
- Ranking History (snapshots over time)
- Data Ingestion Logs (scraping activity)

## User Preferences

None configured yet. The system is designed for general use with:
- Modern, professional dark theme
- Responsive layout for desktop/tablet
- Real-time updates via API calls
- No authentication required (public demo)

## Future Enhancements

- Add player-level data integration
- Implement caching layer (Redis) for better performance
- Add WebSocket support for live tournament updates during FIFA 2026
- Implement SHAP values for explainability
- Add more sophisticated Monte Carlo variance reduction
- Create mobile-responsive design
- Add export functionality for predictions/simulations

## Notes

- The app currently uses snapshot data (October 2024) when live FIFA sources are unavailable
- Model accuracy is approximately 65% on validation data
- Predictions don't account for injuries, suspensions, or tactical changes
- Monte Carlo simulations are probabilistic estimates, not guarantees

## Last Updated

November 6, 2025 - Converted from Streamlit to FastAPI with custom frontend
