import json
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEATURES = [
    "age_years",
    "mileage",
    "engine_temp_c",
    "vibration_level",
    "battery_health_pct",
    "rpm",
    "oil_pressure_psi",
    "tire_pressure_psi",
    "coolant_level",
]
TARGET = "failure_within_30d"

os.makedirs("backend/ml", exist_ok=True)

print("Loading telemetry data...")
df = pd.read_csv("datasets/telemetry.csv")
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("Training models...")
rf = RandomForestClassifier(
    n_estimators=120,
    max_depth=8,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train_s, y_train)

xgb = XGBClassifier(
    n_estimators=120,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
    random_state=42,
    eval_metric="logloss",
    verbosity=0,
)
xgb.fit(X_train_s, y_train)

joblib.dump(xgb, "backend/ml/xgb_model.pkl")
joblib.dump(rf, "backend/ml/rf_model.pkl")
joblib.dump(scaler, "backend/ml/scaler.pkl")

metrics = {
    "random_forest": {
        "accuracy": float(rf.score(X_test_s, y_test)),
        "precision": float(precision_score(y_test, rf.predict(X_test_s))),
        "recall": float(recall_score(y_test, rf.predict(X_test_s))),
        "f1": float(f1_score(y_test, rf.predict(X_test_s))),
        "roc_auc": float(roc_auc_score(y_test, rf.predict_proba(X_test_s)[:, 1])),
        "confusion_matrix": confusion_matrix(y_test, rf.predict(X_test_s)).tolist(),
    },
    "xgboost": {
        "accuracy": float(xgb.score(X_test_s, y_test)),
        "precision": float(precision_score(y_test, xgb.predict(X_test_s))),
        "recall": float(recall_score(y_test, xgb.predict(X_test_s))),
        "f1": float(f1_score(y_test, xgb.predict(X_test_s))),
        "roc_auc": float(roc_auc_score(y_test, xgb.predict_proba(X_test_s)[:, 1])),
        "confusion_matrix": confusion_matrix(y_test, xgb.predict(X_test_s)).tolist(),
    },
}

with open("backend/ml/metrics.json", "w") as fh:
    json.dump(metrics, fh, indent=2)

print("Saved model artifacts and metrics.")
