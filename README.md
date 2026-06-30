# FleetMind AI — Multi-Agent Fleet Maintenance Platform

A full-stack AI system that predicts vehicle failures, answers maintenance questions, and generates cost reports through a 5-agent orchestration pipeline. Combines an **XGBoost** failure-prediction model, a **retrieval-augmented generation (RAG)** system over maintenance manuals, and a **FastAPI** backend — all served through a live dashboard.

**Live demo:** [https://myfleetai-production.up.railway.app/]

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                  FleetMind AI Stack                   │
├──────────────┬──────────────────┬─────────────────────┤
│  HTML/JS UI  │  FastAPI         │  5-Agent             │
│  Dashboard   │  REST API        │  Orchestration        │
├──────────────┼──────────────────┼─────────────────────┤
│  XGBoost +   │  TF-IDF RAG      │  Docker /             │
│  RandomForest│  Retrieval       │  Railway Deploy        │
└──────────────┴──────────────────┴─────────────────────┘
```

No external database, vector store, or message queue is required — the app runs as a single self-contained service with all data and models bundled in the repo (CSV telemetry data, pre-trained `.pkl` model files, and JSON-based maintenance manuals).

## Multi-Agent Pipeline

5 agents run sequentially, each reading from and writing to a shared state object, coordinated by a custom `FleetMindOrchestrator` (a hand-built orchestration pattern inspired by LangGraph's `StateGraph`, implemented without the LangGraph dependency).

| Agent | Role |
|-------|------|
| **FleetAgent** | Analyzes raw vehicle telemetry (engine temp, vibration, battery, oil pressure) and computes a health score (0–100) with active alerts |
| **MaintenanceAgent** | Converts the ML failure prediction into a maintenance schedule, priority level, and work order |
| **CostAgent** | Calculates total cost of ownership (TCO) — fuel, insurance, driver, and maintenance costs — and estimated savings from preventive maintenance |
| **RAGAgent** | Retrieves relevant maintenance manual content and generates a grounded answer to a user's query |
| **ReportAgent** | Synthesizes all four agents' outputs into one executive report with pipeline performance metrics (latency, token usage, tool call count) |

Pipeline: `FleetAgent → MaintenanceAgent → CostAgent → RAGAgent → ReportAgent`

## ML Predictive Maintenance

Trained on 500 synthetic vehicle telemetry records with 9 features (age, mileage, engine temp, vibration, battery health, RPM, oil pressure, tire pressure, coolant level).

| Model | Accuracy | ROC-AUC | F1 |
|-------|----------|---------|-----|
| RandomForest | 0.800 | 0.853 | 0.667 |
| **XGBoost ✓** | **0.810** | **0.870** | **0.678** |

**Top predictive features:** age_years (26.8%), engine_temp_c (16.0%), mileage (13.3%), vibration_level (12.5%)

## RAG Pipeline

- **Documents:** 6 vehicle manual / SOP documents, chunked into 8 retrievable sections
- **Retrieval method:** TF-IDF vectorization with cosine similarity (lightweight, dependency-free — designed to be swapped for a vector DB like ChromaDB + sentence-transformer embeddings in a production deployment)
- **Evaluation metrics:** Mean Reciprocal Rank 0.75, Faithfulness 0.85, Answer Relevance 0.85, Hallucination Rate 3.6%

## Quick Start

### Run locally with Python
```bash
git clone https://github.com/yourusername/fleetmind-ai
cd fleetmind-ai
pip install -r requirements.txt

# (Optional) Regenerate synthetic datasets
python datasets/generate_data.py

# (Optional) Retrain ML models
python backend/ml/train_model.py

# Run the API (models/data are already included pre-built)
uvicorn backend.api.main:app --reload
```
Visit `http://localhost:8000` for the dashboard, `http://localhost:8000/docs` for the interactive API explorer.

### Run with Docker
```bash
docker build -t fleetmind-ai .
docker run -p 8000:8000 -e PORT=8000 fleetmind-ai
```

### Deploy to Railway
The repo includes `Dockerfile` and `railway.json` pre-configured for Railway — connect the GitHub repo, no environment variables required, and Railway builds and deploys automatically.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Service health check (ML/RAG/data status) |
| GET | `/api/fleet/overview` | Fleet-wide health dashboard stats |
| GET | `/api/fleet/vehicles` | Paginated vehicle list with health scores |
| GET | `/api/fleet/vehicles/{id}` | Single vehicle detail |
| POST | `/api/ml/predict` | Predict failure probability for a vehicle |
| GET | `/api/ml/metrics` | Model performance metrics |
| GET | `/api/ml/fleet-risk-distribution` | Fleet-wide risk breakdown |
| POST | `/api/rag/query` | Ask a maintenance question, get a grounded answer |
| POST | `/api/agents/analyze` | Run the full 5-agent pipeline on a vehicle |
| GET | `/api/maintenance/logs` | Maintenance history logs |
| GET | `/api/maintenance/cost-analysis` | Fleet-wide cost breakdown |
| GET | `/api/evaluation/summary` | All retrieval/generation/ML/system metrics |

## Project Structure

```
fleetmind-ai/
├── backend/
│   ├── api/main.py            # FastAPI application & all routes
│   ├── agents/orchestrator.py # 5-agent pipeline + orchestrator
│   ├── ml/train_model.py      # XGBoost + RandomForest training
│   ├── ml/*.pkl                # Pre-trained model artifacts
│   └── rag/rag_pipeline.py    # TF-IDF retrieval + answer generation
├── datasets/
│   ├── generate_data.py       # Synthetic data generator
│   ├── telemetry.csv          # 500 vehicle telemetry records
│   ├── maintenance_logs.csv   # Maintenance history
│   └── manuals.json           # Vehicle manual / SOP documents
├── frontend/
│   └── index.html             # Dashboard (served by FastAPI)
├── tests/
├── Dockerfile
├── railway.json
├── requirements.txt
└── README.md
```

## Tech Stack

`FastAPI` `XGBoost` `scikit-learn` `pandas` `TF-IDF / cosine similarity` `Docker` `Railway` `Uvicorn`
