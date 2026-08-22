import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

model = joblib.load(MODELS_DIR / "random_forest_model.pkl")
encoders = joblib.load(MODELS_DIR / "label_encoders.pkl")          # dict: {column_name: LabelEncoder}
feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")   # list, exact training column order
target_encoder = joblib.load(MODELS_DIR / "target_encoder.pkl")     # LabelEncoder for the attack label

def preprocess(input_dict: dict) -> pd.DataFrame:
    df = pd.DataFrame([input_dict])

    # Apply the same LabelEncoders used during training, per column
    for col, le in encoders.items():
        if col in df.columns:
            df[col] = le.transform(df[col])

    # Enforce exact column order the model was trained on
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    return df[feature_columns]

def predict(input_dict: dict):
    df = preprocess(input_dict)
    pred_encoded = model.predict(df)[0]
    prob = model.predict_proba(df).max()
    pred_label = target_encoder.inverse_transform([pred_encoded])[0]
    return str(pred_label), float(prob)