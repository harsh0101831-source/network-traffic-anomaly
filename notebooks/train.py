import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import matplotlib.pyplot as plt
import seaborn as sns

import joblib

# ==========================
# Helper Function
# ==========================

def print_heading(title):
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "KDDTrain+.txt"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ==========================
# Load Dataset
# ==========================

print_heading("Load Dataset")

column_names = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "attack",
    "difficulty"
]

df = pd.read_csv(DATA_PATH, names=column_names)
print("Dataset loaded successfully!")
print(df.head())

# ==========================
# Dataset Exploration
# ==========================

print_heading("Dataset Exploration")

print("\nDataset Shape:")
print("-" * 20)
print(df.shape)

print("\nDataset Info:")
print("-" * 20)
print(df.info())

print("\nStatistical Summary:")
print("-" * 20)
print(df.describe())

# ==========================
# Missing Values
# ==========================

print_heading("Missing Values")
print(df.isnull().sum())

# ==========================
# Check Data Types
# ==========================

print_heading("Data Types")
print(df.dtypes)

# ==========================
# Identify Categorical Columns
# ==========================

print_heading("Categorical Columns")
categorical_columns = df.select_dtypes(include=["object"]).columns
print(categorical_columns)

# ==========================
# Remove Unnecessary Columns
# ==========================

print_heading("Remove Unnecessary Columns")
df.drop("difficulty", axis=1, inplace=True)
print("'difficulty' column removed!")

print("\nCurrent Columns:")
print(df.columns)

# ==========================
# Label Encoding
# ==========================

print_heading("Label Encoding")
categorical_columns = [
    "protocol_type",
    "service",
    "flag",
    "attack"
]

encoders = {}
for column in categorical_columns:
    le = LabelEncoder()
    df[column] = le.fit_transform(df[column])
    encoders[column] = le

print("Categorical columns encoded successfully!")
print("\nUpdated Data Types:")
print(df.dtypes)

# ==========================
# Separate Features and Target
# ==========================

print_heading("Separate Features and Target")

X = df.drop("attack", axis=1)
y = df["attack"]

print(f"Number of Features : {X.shape[1]}")
print(f"Number of Samples : {X.shape[0]}")
print(f"Target Shape : {y.shape}")

# ==========================
# Train-Test Split
# ==========================

print_heading("TRAIN TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(f"Training Samples : {X_train.shape[0]}")
print(f"Testing Samples : {X_test.shape[0]}")

# ==========================
# Training Random Forest Model
# ==========================

print_heading("MODEL TRAINING")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)
print("Random Forest model trained successfully!")

# ==========================
# Make Predictions
# ==========================

print_heading("MODEL PREDICTIONS")

y_pred = model.predict(X_test)

print("Predictions generated successfully!")
print(f"Total Predictions : {len(y_pred)}")

# ==========================
# Model Accuracy
# ==========================

print_heading("MODEL ACCURACY")

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy : {accuracy:.4f}")
print(f"Accuracy Percentage : {accuracy * 100:.2f}%")

# ==========================
# Confusion Matrix
# ==========================

print_heading("CONFUSION MATRIX")

cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

# ==========================
# Classification Report
# ==========================

print_heading("CLASSIFICATION REPORT")

report = classification_report(y_test, y_pred)

print(report)

# ==========================
# Feature Importance
# ==========================

print_heading("FEATURE IMPORTANCE")

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(10))

# ==========================
# Save Model
# ==========================

print_heading("SAVE MODEL")
joblib.dump(model, MODEL_DIR / "random_forest_model.pkl")
print(f"Model saved to {MODEL_DIR / 'random_forest_model.pkl'}")

joblib.dump(encoders, MODEL_DIR / "label_encoders.pkl")
print(f"Encoders saved to {MODEL_DIR / 'label_encoders.pkl'}")

joblib.dump(list(X.columns), MODEL_DIR / "feature_columns.pkl")
print(f"Feature column order saved to {MODEL_DIR / 'feature_columns.pkl'}")

joblib.dump(encoders["attack"], MODEL_DIR / "target_encoder.pkl")
print(f"Target encoder saved to {MODEL_DIR / 'target_encoder.pkl'}")

#print(y_train.unique())        # if y_train is a pandas Series
# or
print(set(y_train))            # if it's a numpy array/list

