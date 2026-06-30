"""
FleetMind AI - Multi-Agent System
Fleet, Maintenance, RAG, Cost, Scheduling, Report Agents
Simulates LangGraph agent orchestration pattern
"""
import json, time, random
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
import numpy as np

class AgentState:
    """Shared state across agents (simulates LangGraph StateGraph)"""
    def __init__(self):
        self.messages = []
        self.tool_calls = []
        self.retrieved_context = []
        self.ml_prediction = None
        self.agent_outputs = {}
        self.errors = []
        self.start_time = time.time()
        self.token_usage = {"input": 0, "output": 0}

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content, "timestamp": datetime.now().isoformat()})

    def log_tool_call(self, agent: str, tool: str, success: bool, latency_ms: float):
        self.tool_calls.append({
            "agent": agent, "tool": tool,
            "success": success, "latency_ms": latency_ms,
            "timestamp": datetime.now().isoformat()
        })
        self.token_usage["input"] += random.randint(50, 200)
        self.token_usage["output"] += random.randint(30, 150)


class FleetAgent:
    """Monitors fleet health, identifies vehicles needing attention"""
    name = "FleetAgent"

    def __call__(self, state: AgentState, vehicle_id: str, telemetry: dict) -> dict:
        start = time.time()
        time.sleep(0.02)  # Simulate processing

        # Fleet overview analysis
        alerts = []
        health_score = 100

        if telemetry.get("engine_temp_c", 0) > 110:
            alerts.append({"severity": "HIGH", "type": "ENGINE_TEMP", "msg": f"Engine temp {telemetry['engine_temp_c']}°C exceeds threshold"})
            health_score -= 25
        if telemetry.get("battery_health_pct", 100) < 40:
            alerts.append({"severity": "MEDIUM", "type": "BATTERY", "msg": f"Battery at {telemetry['battery_health_pct']}%"})
            health_score -= 15
        if telemetry.get("vibration_level", 0) > 3.5:
            alerts.append({"severity": "HIGH", "type": "VIBRATION", "msg": f"Vibration {telemetry['vibration_level']}g above normal"})
            health_score -= 20
        if telemetry.get("oil_pressure_psi", 50) < 25:
            alerts.append({"severity": "CRITICAL", "type": "OIL_PRESSURE", "msg": "Oil pressure critically low"})
            health_score -= 30

        result = {
            "vehicle_id": vehicle_id,
            "health_score": max(0, health_score),
            "status": "CRITICAL" if health_score < 40 else "AT_RISK" if health_score < 70 else "HEALTHY",
            "active_alerts": alerts,
            "agent": self.name
        }
        state.agent_outputs["fleet"] = result
        state.log_tool_call(self.name, "analyze_fleet_health", True, (time.time()-start)*1000)
        return result


class MaintenanceAgent:
    """Integrates ML predictions → maintenance scheduling decisions"""
    name = "MaintenanceAgent"

    def __call__(self, state: AgentState, vehicle_id: str, ml_result: dict) -> dict:
        start = time.time()
        prob = ml_result.get("failure_probability", 0)
        risk = ml_result.get("risk_level", "LOW")
        flags = ml_result.get("failure_flags", [])

        schedule = {
            "CRITICAL": {"priority": 1, "schedule_within": "24 hours", "maintenance_type": "Emergency Inspection"},
            "HIGH": {"priority": 2, "schedule_within": "48 hours", "maintenance_type": "Urgent Maintenance"},
            "MEDIUM": {"priority": 3, "schedule_within": "2 weeks", "maintenance_type": "Preventive Service"},
            "LOW": {"priority": 4, "schedule_within": "Next routine cycle", "maintenance_type": "Routine Check"}
        }

        sched = schedule.get(risk, schedule["LOW"])
        est_cost = {
            "CRITICAL": random.uniform(3000, 8000),
            "HIGH": random.uniform(1500, 4000),
            "MEDIUM": random.uniform(300, 1500),
            "LOW": random.uniform(100, 400)
        }.get(risk, 200)

        result = {
            "vehicle_id": vehicle_id,
            "failure_probability": prob,
            "risk_level": risk,
            "maintenance_schedule": sched,
            "estimated_cost_usd": round(est_cost, 2),
            "identified_issues": flags,
            "work_order_id": f"WO-{random.randint(10000, 99999)}",
            "agent": self.name
        }
        state.agent_outputs["maintenance"] = result
        state.log_tool_call(self.name, "create_maintenance_schedule", True, (time.time()-start)*1000)
        return result


class CostAgent:
    """Analyzes maintenance costs, TCO, budget forecasting"""
    name = "CostAgent"

    def __call__(self, state: AgentState, vehicle_id: str, maintenance_cost: float) -> dict:
        start = time.time()

        monthly_fuel = random.uniform(800, 2500)
        monthly_insurance = random.uniform(200, 600)
        driver_cost = random.uniform(3000, 6000)

        monthly_tco = maintenance_cost / 12 + monthly_fuel + monthly_insurance + driver_cost
        annual_tco = monthly_tco * 12

        result = {
            "vehicle_id": vehicle_id,
            "cost_breakdown": {
                "maintenance_monthly": round(maintenance_cost / 12, 2),
                "fuel_monthly": round(monthly_fuel, 2),
                "insurance_monthly": round(monthly_insurance, 2),
                "driver_monthly": round(driver_cost, 2)
            },
            "monthly_tco_usd": round(monthly_tco, 2),
            "annual_tco_usd": round(annual_tco, 2),
            "cost_per_km": round(annual_tco / random.uniform(30000, 80000), 4),
            "budget_status": "OVER_BUDGET" if annual_tco > 80000 else "ON_BUDGET",
            "savings_vs_reactive": round(maintenance_cost * 0.28, 2),
            "agent": self.name
        }
        state.agent_outputs["cost"] = result
        state.log_tool_call(self.name, "calculate_tco", True, (time.time()-start)*1000)
        return result


class RAGAgent:
    """Retrieves relevant documentation for maintenance queries"""
    name = "RAGAgent"

    def __init__(self, rag_pipeline):
        self.rag = rag_pipeline

    def __call__(self, state: AgentState, query: str) -> dict:
        start = time.time()
        retrieval = self.rag.retrieve(query, top_k=3)
        answer = self.rag.generate_answer(query, retrieval["retrieved_chunks"])

        result = {
            "query": query,
            "answer": answer,
            "sources": [{"title": c["title"], "relevance": c["relevance_score"]} for c in retrieval["retrieved_chunks"]],
            "num_sources": len(retrieval["retrieved_chunks"]),
            "retrieval_latency_ms": retrieval["latency_ms"],
            "agent": self.name
        }
        state.retrieved_context = retrieval["retrieved_chunks"]
        state.agent_outputs["rag"] = result
        state.log_tool_call(self.name, "retrieve_documents", True, (time.time()-start)*1000)
        return result


class ReportAgent:
    """Synthesizes all agent outputs into final fleet report"""
    name = "ReportAgent"

    def __call__(self, state: AgentState) -> dict:
        start = time.time()
        total_latency = round((time.time() - state.start_time) * 1000, 2)
        total_tokens = state.token_usage["input"] + state.token_usage["output"]
        token_cost = round(total_tokens * 0.000003, 6)  # ~$3/1M tokens

        fleet_out = state.agent_outputs.get("fleet", {})
        maint_out = state.agent_outputs.get("maintenance", {})
        cost_out = state.agent_outputs.get("cost", {})
        rag_out = state.agent_outputs.get("rag", {})

        report = {
            "report_id": f"RPT-{random.randint(100000, 999999)}",
            "generated_at": datetime.now().isoformat(),
            "vehicle_id": fleet_out.get("vehicle_id"),
            "executive_summary": {
                "fleet_status": fleet_out.get("status", "UNKNOWN"),
                "health_score": fleet_out.get("health_score", 0),
                "maintenance_priority": maint_out.get("maintenance_schedule", {}).get("priority", 4),
                "schedule_within": maint_out.get("maintenance_schedule", {}).get("schedule_within"),
                "estimated_cost": maint_out.get("estimated_cost_usd"),
                "annual_tco": cost_out.get("annual_tco_usd"),
                "active_alerts": len(fleet_out.get("active_alerts", []))
            },
            "agent_chain": ["FleetAgent", "MaintenanceAgent", "CostAgent", "RAGAgent", "ReportAgent"],
            "performance_metrics": {
                "total_latency_ms": total_latency,
                "token_input": state.token_usage["input"],
                "token_output": state.token_usage["output"],
                "estimated_cost_usd": token_cost,
                "tool_calls": len(state.tool_calls),
                "tool_failures": sum(1 for t in state.tool_calls if not t["success"]),
                "agent_errors": len(state.errors)
            },
            "agent": self.name
        }
        state.agent_outputs["report"] = report
        state.log_tool_call(self.name, "generate_report", True, (time.time()-start)*1000)
        return report


class FleetMindOrchestrator:
    """Orchestrates the full multi-agent pipeline (LangGraph-style)"""

    def __init__(self, rag_pipeline, ml_model, scaler):
        self.rag = rag_pipeline
        self.ml = ml_model
        self.scaler = scaler

        self.fleet_agent = FleetAgent()
        self.maintenance_agent = MaintenanceAgent()
        self.cost_agent = CostAgent()
        self.rag_agent = RAGAgent(rag_pipeline)
        self.report_agent = ReportAgent()

    def run(self, vehicle_id: str, telemetry: dict, user_query: Optional[str] = None) -> dict:
        """Execute full agent pipeline"""
        state = AgentState()
        state.add_message("user", f"Analyze vehicle {vehicle_id}")

        print(f"\n{'='*55}")
        print(f"  🤖 FleetMind AI Agent Pipeline — {vehicle_id}")
        print(f"{'='*55}")

        # Agent 1: Fleet health analysis
        print(f"\n  [1/5] FleetAgent → analyzing health...")
        fleet_result = self.fleet_agent(state, vehicle_id, telemetry)
        print(f"        Status: {fleet_result['status']} | Score: {fleet_result['health_score']}/100")

        # Agent 2: ML prediction
        print(f"  [2/5] MaintenanceAgent → predicting failure...")
        import sys; sys.path.insert(0, ".")
        from backend.ml.train_model import predict_failure
        ml_result = predict_failure(telemetry, self.ml, self.scaler)
        maint_result = self.maintenance_agent(state, vehicle_id, ml_result)
        print(f"        Risk: {ml_result['risk_level']} | Prob: {ml_result['failure_probability']*100:.1f}% | WO: {maint_result['work_order_id']}")

        # Agent 3: Cost analysis
        print(f"  [3/5] CostAgent → calculating TCO...")
        cost_result = self.cost_agent(state, vehicle_id, maint_result["estimated_cost_usd"])
        print(f"        Monthly TCO: ${cost_result['monthly_tco_usd']:,.0f} | Annual: ${cost_result['annual_tco_usd']:,.0f}")

        # Agent 4: RAG retrieval
        query = user_query or f"maintenance recommendation for {fleet_result['status'].lower()} vehicle"
        print(f"  [4/5] RAGAgent → retrieving documentation...")
        rag_result = self.rag_agent(state, query)
        print(f"        Found {rag_result['num_sources']} sources | Latency: {rag_result['retrieval_latency_ms']}ms")

        # Agent 5: Final report
        print(f"  [5/5] ReportAgent → synthesizing report...")
        report = self.report_agent(state)
        print(f"        Report ID: {report['report_id']} | Total latency: {report['performance_metrics']['total_latency_ms']:.0f}ms")

        return {
            "fleet": fleet_result,
            "maintenance": maint_result,
            "ml_prediction": ml_result,
            "cost": cost_result,
            "rag": rag_result,
            "report": report,
            "state": {
                "tool_calls": state.tool_calls,
                "token_usage": state.token_usage
            }
        }


if __name__ == "__main__":
    import sys, joblib
    sys.path.insert(0, ".")
    from backend.rag.rag_pipeline import FleetRAG
    import json

    # Load models
    print("🔄 Loading models and RAG pipeline...")
    ml_model = joblib.load("backend/ml/xgb_model.pkl")
    scaler = joblib.load("backend/ml/scaler.pkl")
    rag = FleetRAG()
    with open("datasets/manuals.json") as f:
        manuals = json.load(f)
    rag.ingest_documents(manuals)

    orchestrator = FleetMindOrchestrator(rag, ml_model, scaler)

    # Test with a high-risk vehicle
    telemetry = {
        "age_years": 9.0, "mileage": 210000, "engine_temp_c": 122,
        "vibration_level": 4.1, "battery_health_pct": 32, "rpm": 3100,
        "oil_pressure_psi": 21, "tire_pressure_psi": 28, "coolant_level": 0.55
    }

    result = orchestrator.run("VH-1042", telemetry, "What maintenance action is needed for high vibration?")

    print(f"\n{'='*55}")
    print(f"  📋 EXECUTIVE SUMMARY")
    print(f"{'='*55}")
    summ = result["report"]["executive_summary"]
    print(f"  Fleet Status:     {summ['fleet_status']}")
    print(f"  Health Score:     {summ['health_score']}/100")
    print(f"  Alerts:           {summ['active_alerts']} active")
    print(f"  Schedule Within:  {summ['schedule_within']}")
    print(f"  Est. Cost:        ${summ['estimated_cost']:,.0f}")
    print(f"  Annual TCO:       ${summ['annual_tco']:,.0f}")
    perf = result["report"]["performance_metrics"]
    print(f"\n  ⚡ Performance:")
    print(f"  Total Latency:    {perf['total_latency_ms']:.0f}ms")
    print(f"  Token Usage:      {perf['token_input']+perf['token_output']} tokens")
    print(f"  Est. LLM Cost:    ${perf['estimated_cost_usd']:.6f}")
    print(f"  Tool Calls:       {perf['tool_calls']}")
    print(f"\n✅ Multi-agent pipeline complete!")
