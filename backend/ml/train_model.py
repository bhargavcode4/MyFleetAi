"""
FleetMind AI - Predictive Maintenance ML Module
Trains RandomForest + XGBoost, evaluates, saves model
"""
import pandas as pd
import numpy as np
import json, joblib, os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (classification_report, roc_auc_score,
                              confusion_matrix, precision_score, recall_score, f1_score)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")

FEATURES = [
    "age_years", "mileage", "engine_temp_c", "vibration_level",
    "battery_health_pct", "rpm", "oil_pressure_psi",
    "tire_pressure_psi", "coolant_level"
]
TARGET = "failure_within_30d"

def load_data():
    df = pd.read_csv("datasets/telemetry.csv")
    X = df[FEATURES]
    y = df[TARGET]
    return X, y, df

def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- Random Forest ---
    rf = RandomForestClassifier(
        n_estimators=150, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train_s, y_train)
    rf_pred = rf.predict(X_test_s)
    rf_proba = rf.predict_proba(X_test_s)[:, 1]

    # --- XGBoost ---
    xgb = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        random_state=42, eval_metric="logloss", verbosity=0
    )
    xgb.fit(X_train_s, y_train)
    xgb_pred = xgb.predict(X_test_s)
    xgb_proba = xgb.predict_proba(X_test_s)[:, 1]

    # Use XGBoost as primary (usually better)
    metrics = {
        "random_forest": {
            "accuracy": float(rf.score(X_test_s, y_test)),
            "precision": float(precision_score(y_test, rf_pred)),
            "recall": float(recall_score(y_test, rf_pred)),
            "f1": float(f1_score(y_test, rf_pred)),
            "roc_auc": float(roc_auc_score(y_test, rf_proba)),
            "confusion_matrix": confusion_matrix(y_test, rf_pred).tolist()
        },
        "xgboost": {
            "accuracy": float(xgb.score(X_test_s, y_test)),
            "precision": float(precision_score(y_test, xgb_pred)),
            "recall": float(recall_score(y_test, xgb_pred)),
            "f1": float(f1_score(y_test, xgb_pred)),
            "roc_auc": float(roc_auc_score(y_test, xgb_proba)),
            "confusion_matrix": confusion_matrix(y_test, xgb_pred).tolist()
        },
        "feature_importance": dict(zip(FEATURES, xgb.feature_importances_.tolist())),
        "test_size": len(y_test),
        "train_size": len(y_train),
        "failure_rate_pct": round(float(y.mean()) * 100, 2)
    }
    return rf, xgb, scaler, metrics, X_test_s, y_test

def predict_failure(vehicle_data: dict, model, scaler) -> dict:
    """Predict failure probability for a single vehicle"""
    X = pd.DataFrame([{f: vehicle_data.get(f, 0) for f in FEATURES}])
    X_s = scaler.transform(X)
    prob = model.predict_proba(X_s)[0][1]
    risk_level = "HIGH" if prob > 0.7 else "MEDIUM" if prob > 0.4 else "LOW"
    
    # Feature contributions
    feat_vals = X.iloc[0].to_dict()
    flags = []
    if feat_vals["engine_temp_c"] > 110: flags.append("High engine temperature")
    if feat_vals["vibration_level"] > 3.5: flags.append("Excessive vibration")
    if feat_vals["battery_health_pct"] < 40: flags.append("Low battery health")
    if feat_vals["oil_pressure_psi"] < 25: flags.append("Low oil pressure")
    if feat_vals["age_years"] > 10: flags.append("Vehicle age concern")
    
    return {
        "failure_probability": round(float(prob), 4),
        "risk_level": risk_level,
        "failure_flags": flags,
        "recommended_action": {
            "HIGH": "Schedule immediate inspection within 48 hours",
            "MEDIUM": "Schedule maintenance within 2 weeks",
            "LOW": "Continue routine monitoring"
        }[risk_level]
    }

if __name__ == "__main__":
    os.makedirs("backend/ml", exist_ok=True)
    print("🔄 Loading telemetry data...")
    X, y, df = load_data()
    print(f"   Dataset: {len(df)} records | Failure rate: {y.mean()*100:.1f}%")

    print("\n🤖 Training models...")
    rf, xgb, scaler, metrics, X_test, y_test = train_models(X, y)

    # Save artifacts
    joblib.dump(xgb, "backend/ml/xgb_model.pkl")
    joblib.dump(rf, "backend/ml/rf_model.pkl")
    joblib.dump(scaler, "backend/ml/scaler.pkl")
    with open("backend/ml/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n📊 Model Performance:")
    print(f"   Random Forest  | Acc: {metrics['random_forest']['accuracy']:.3f} | "
          f"AUC: {metrics['random_forest']['roc_auc']:.3f} | "
          f"F1: {metrics['random_forest']['f1']:.3f}")
    print(f"   XGBoost        | Acc: {metrics['xgboost']['accuracy']:.3f} | "
          f"AUC: {metrics['xgboost']['roc_auc']:.3f} | "
          f"F1: {metrics['xgboost']['f1']:.3f}")

    print("\n🔍 Feature Importance (XGBoost):")
    for feat, imp in sorted(metrics["feature_importance"].items(), key=lambda x: -x[1]):
        bar = "█" * int(imp * 50)
        print(f"   {feat:<22} {bar} {imp:.3f}")

    # Demo prediction
    sample = {
        "age_years": 8.5, "mileage": 190000, "engine_temp_c": 118,
        "vibration_level": 4.2, "battery_health_pct": 35, "rpm": 2800,
        "oil_pressure_psi": 22, "tire_pressure_psi": 30, "coolant_level": 0.6
    }
    result = predict_failure(sample, xgb, scaler)
    print(f"\n🚨 Demo Prediction (High-Risk Vehicle):")
    print(f"   Failure Probability: {result['failure_probability']*100:.1f}%")
    print(f"   Risk Level: {result['risk_level']}")
    print(f"   Flags: {', '.join(result['failure_flags'])}")
    print(f"   Action: {result['recommended_action']}")
    print("\n✅ Models saved → backend/ml/")
