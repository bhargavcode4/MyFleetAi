from pathlib import Path

import joblib


def test_model_artifacts_load_successfully():
    model_path = Path("backend/ml/xgb_model.pkl")
    scaler_path = Path("backend/ml/scaler.pkl")

    assert model_path.exists(), "Expected XGBoost model artifact to exist"
    assert scaler_path.exists(), "Expected scaler artifact to exist"

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    assert model is not None
    assert scaler is not None
