"""
FleetMind AI - Dataset Generator
Generates realistic vehicle telemetry + maintenance records
"""
import pandas as pd
import numpy as np
from faker import Faker
import json, random, os
from datetime import datetime, timedelta

fake = Faker()
np.random.seed(42)
random.seed(42)

VEHICLE_TYPES = ["Truck", "Van", "Bus", "SUV", "Sedan"]
MAKES = ["Ford", "Toyota", "Mercedes", "Volvo", "MAN"]

def generate_telemetry(n=500):
    records = []
    for i in range(n):
        age = random.uniform(0.5, 15)
        mileage = age * random.uniform(8000, 25000)
        temp = random.uniform(70, 130)
        vibration = random.uniform(0.1, 5.0)
        battery = random.uniform(30, 100)
        rpm = random.uniform(500, 4500)
        oil_pressure = random.uniform(20, 80)
        tire_pressure = random.uniform(25, 45)
        coolant_level = random.uniform(0.5, 1.0)

        # Failure probability model (realistic)
        risk = (
            (age / 15) * 0.3 +
            (max(0, temp - 100) / 30) * 0.25 +
            (vibration / 5.0) * 0.2 +
            (max(0, 60 - battery) / 60) * 0.15 +
            (max(0, mileage - 150000) / 150000) * 0.1
        )
        failure = int(risk + random.gauss(0, 0.1) > 0.45)

        records.append({
            "vehicle_id": f"VH-{1000 + i}",
            "vehicle_type": random.choice(VEHICLE_TYPES),
            "make": random.choice(MAKES),
            "age_years": round(age, 2),
            "mileage": int(mileage),
            "engine_temp_c": round(temp, 2),
            "vibration_level": round(vibration, 3),
            "battery_health_pct": round(battery, 2),
            "rpm": int(rpm),
            "oil_pressure_psi": round(oil_pressure, 2),
            "tire_pressure_psi": round(tire_pressure, 2),
            "coolant_level": round(coolant_level, 3),
            "failure_within_30d": failure,
            "timestamp": (datetime.now() - timedelta(days=random.randint(0, 90))).isoformat()
        })
    df = pd.DataFrame(records)
    df.to_csv("datasets/telemetry.csv", index=False)
    print(f"✅ Generated {n} telemetry records → datasets/telemetry.csv")
    return df

def generate_maintenance_logs(n=200):
    logs = []
    types = ["Oil Change", "Brake Replacement", "Battery Replacement",
             "Tire Rotation", "Engine Overhaul", "Filter Change", "Coolant Flush"]
    for i in range(n):
        cost = random.uniform(100, 8000)
        logs.append({
            "log_id": f"LOG-{5000 + i}",
            "vehicle_id": f"VH-{random.randint(1000, 1499)}",
            "maintenance_type": random.choice(types),
            "technician": fake.name(),
            "date": (datetime.now() - timedelta(days=random.randint(0, 365))).strftime("%Y-%m-%d"),
            "cost_usd": round(cost, 2),
            "duration_hours": round(random.uniform(0.5, 12), 1),
            "parts_replaced": random.choice(["Yes", "No"]),
            "next_service_km": random.randint(5000, 20000),
            "notes": random.choice([
                "Routine check completed successfully.",
                "Found minor wear on brake pads.",
                "Engine mounts showing fatigue — monitor.",
                "All systems nominal post-service.",
                "Coolant leak detected and sealed."
            ])
        })
    df = pd.DataFrame(logs)
    df.to_csv("datasets/maintenance_logs.csv", index=False)
    print(f"✅ Generated {n} maintenance logs → datasets/maintenance_logs.csv")
    return df

def generate_manuals():
    """Generate sample vehicle manual chunks for RAG"""
    manuals = [
        {
            "doc_id": "MAN-001",
            "title": "Ford Transit Engine Maintenance",
            "content": "The Ford Transit engine requires oil changes every 10,000 km or 6 months. Use 5W-30 synthetic oil. Check coolant levels monthly. Engine temperature should not exceed 105°C under normal operating conditions. If the check engine light activates, perform an OBD-II scan immediately.",
            "category": "engine"
        },
        {
            "doc_id": "MAN-002",
            "title": "Battery Health Guidelines",
            "content": "Battery health below 40% indicates imminent replacement risk. Test battery voltage monthly — healthy range is 12.4V to 12.7V at rest. Batteries in fleet vehicles typically last 3-5 years. High temperature environments accelerate degradation. Always test alternator output when replacing battery.",
            "category": "electrical"
        },
        {
            "doc_id": "MAN-003",
            "title": "Brake System Inspection SOP",
            "content": "Inspect brake pads every 20,000 km. Replace when pad thickness is below 3mm. Check brake fluid level in the reservoir — it should be between MIN and MAX. Brake fluid should be flushed every 2 years. Vibration during braking indicates warped rotors requiring immediate attention.",
            "category": "brakes"
        },
        {
            "doc_id": "MAN-004",
            "title": "Tire Pressure and Rotation",
            "content": "Maintain tire pressure between 32-36 PSI for vans and 80-100 PSI for heavy trucks. Rotate tires every 10,000 km. Uneven wear indicates wheel alignment issues. Replace tires when tread depth drops below 1.6mm. Cold weather reduces tire pressure by approximately 1 PSI per 10°F temperature drop.",
            "category": "tires"
        },
        {
            "doc_id": "MAN-005",
            "title": "Predictive Failure Diagnostic Guide",
            "content": "High vibration (>4.0 g) combined with elevated temperature (>115°C) is a strong indicator of bearing failure. Sudden RPM fluctuations above 20% variance suggest fuel injection issues. Oil pressure below 25 PSI at idle indicates oil pump failure risk. Battery voltage drop of more than 0.5V under load signals charging system fault.",
            "category": "diagnostics"
        },
        {
            "doc_id": "MAN-006",
            "title": "Fleet Cost Management Best Practices",
            "content": "Preventive maintenance reduces total fleet cost by 25-40% compared to reactive repairs. Track Total Cost of Ownership (TCO) per vehicle. Schedule maintenance during low-utilization periods to minimize downtime. Group maintenance tasks by location to reduce technician travel costs. Analyze cost per mile metric monthly for budget forecasting.",
            "category": "cost"
        }
    ]
    with open("datasets/manuals.json", "w") as f:
        json.dump(manuals, f, indent=2)
    print(f"✅ Generated {len(manuals)} manual docs → datasets/manuals.json")
    return manuals

if __name__ == "__main__":
    os.makedirs("datasets", exist_ok=True)
    generate_telemetry(500)
    generate_maintenance_logs(200)
    generate_manuals()
    print("\n🚀 All datasets ready!")
