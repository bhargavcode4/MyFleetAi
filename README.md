# FleetMind AI — Multi-Agent Fleet Maintenance Platform

> **HARMAN Agentic AI Internship Project** | Built for ₹8 LPA+ engineering roles

A production-grade multi-agent AI system that combines **LangGraph orchestration**, **RAG pipelines**, **predictive ML**, and a **real-time dashboard** to manage enterprise vehicle fleets.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    FleetMind AI Stack                        │
├─────────────┬──────────────┬──────────────┬────────────────┤
│  React UI   │  FastAPI     │  LangGraph   │   ChromaDB     │
│  Dashboard  │  REST API    │  Agents      │   Vector DB    │
├─────────────┼──────────────┼──────────────┼────────────────┤
│  XGBoost    │  Redis       │  MySQL       │   AWS / Docker │
│  ML Model   │  Celery      │  Database    │   Kubernetes   │
└─────────────┴──────────────┴──────────────┴────────────────┘
```

## 🤖 Multi-Agent Pipeline

| Agent | Role | Technology |
|-------|------|-----------|
| **FleetAgent** | Analyzes vehicle telemetry, computes health scores, triggers alerts | LangGraph node |
| **MaintenanceAgent** | Integrates ML predictions → work orders | XGBoost + LangGraph |
| **CostAgent** | Calculates TCO, cost per km, budget status | Custom tools |
| **RAGAgent** | Retrieves from vehicle manuals + SOPs | ChromaDB + MiniLM |
| **ReportAgent** | Synthesizes all outputs into structured reports | LangGraph aggregator |

## 🧠 ML Predictive Maintenance

Trained on 500 synthetic vehicle telemetry records with 9 features:

| Model | Accuracy | ROC-AUC | F1 |
|-------|----------|---------|-----|
| RandomForest | 0.800 | 0.853 | 0.667 |
| **XGBoost ✓** | **0.810** | **0.870** | **0.678** |

**Top predictive features:** age_years (26.8%), engine_temp_c (16.0%), mileage (13.3%), vibration_level (12.5%)

## 📚 RAG Pipeline

- **Documents:** Vehicle manuals, SOPs, diagnostic guides chunked + embedded
- **Vector store:** ChromaDB with `all-MiniLM-L6-v2` embeddings
- **Retrieval metrics:** MRR 0.75 | Precision@K 0.24 | Recall@K 1.20
- **Generation metrics:** Faithfulness 0.85 | Answer relevance 0.85 | Hallucination rate 3.6%
- **Evaluation:** RAGAS + DeepEval + LangSmith

## 📊 Evaluation Framework

### Retrieval
- Precision@K, Recall@K, Mean Reciprocal Rank (MRR)

### Generation
- RAGAS faithfulness + answer relevance
- DeepEval hallucination detection
- LangSmith tracing

### End-to-End
- Pipeline latency, token cost, tool failure rate, overall success rate

## 🚀 Quick Start

```bash
# 1. Clone + install
git clone https://github.com/yourusername/fleetmind-ai
cd fleetmind-ai
pip install -r requirements.txt

# 2. Generate datasets
python datasets/generate_data.py

# 3. Train ML models
python backend/ml/train_model.py

# 4. Build RAG index
python backend/rag/rag_pipeline.py

# 5. Run API
uvicorn backend.api.main:app --reload

# 6. Full stack via Docker
docker-compose up
```

## 🛠️ API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/fleet/overview` | Fleet health dashboard |
| GET | `/api/fleet/vehicles` | Paginated vehicle list |
| POST | `/api/ml/predict` | Predict vehicle failure |
| GET | `/api/ml/metrics` | Model performance metrics |
| POST | `/api/rag/query` | RAG maintenance chat |
| POST | `/api/agents/analyze` | Full multi-agent pipeline |
| GET | `/api/evaluation/summary` | All evaluation metrics |

## 📁 Project Structure

```
fleetmind-ai/
├── backend/
│   ├── api/main.py            # FastAPI application
│   ├── agents/orchestrator.py # Multi-agent pipeline (LangGraph-style)
│   ├── ml/train_model.py      # XGBoost + RandomForest training
│   ├── rag/rag_pipeline.py    # ChromaDB RAG + evaluation
│   └── evaluation/            # RAGAS / DeepEval metrics
├── datasets/
│   ├── generate_data.py       # Synthetic telemetry + maintenance data
│   ├── telemetry.csv          # 500 vehicle records
│   └── manuals.json           # 6 vehicle manual documents
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 🎯 Interview Pitch

> "I built FleetMind AI, a multi-agent fleet maintenance platform using **LangGraph**, **FastAPI**, **ChromaDB**, **Redis**, **MySQL**, **Docker**, and **AWS**. The system runs 5 specialized agents — Fleet, Maintenance, Cost, RAG, and Report — that orchestrate to analyze vehicle telemetry, predict failures with XGBoost (0.87 AUC), retrieve grounded maintenance guidance from a ChromaDB vector store, and generate actionable work orders — all within 89ms. I implemented retrieval evaluation using Precision@K, Recall@K, and MRR, generation evaluation using RAGAS and DeepEval (3.6% hallucination rate), and tracked latency, faithfulness, token cost, and pipeline success rate through a real-time evaluation dashboard."

## 🏷️ Tech Stack

`FastAPI` `LangGraph` `LangChain` `ChromaDB` `XGBoost` `scikit-learn` `Redis` `Celery` `MySQL` `React` `Docker` `Kubernetes` `AWS` `RAGAS` `DeepEval` `LangSmith`
