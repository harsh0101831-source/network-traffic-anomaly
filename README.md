# NetGuard — Network Traffic Anomaly Detection

A machine learning system that detects and classifies network intrusions using the NSL-KDD dataset, served through a FastAPI backend with a live prediction dashboard.

## Overview

This project trains a Random Forest classifier to distinguish normal network traffic from 22 distinct attack types (grouped into DoS, Probe, R2L, and U2R categories), then exposes it through a REST API and an interactive web dashboard. Users can submit traffic feature values, get a real-time classification with a confidence score, and see a running history of detected traffic patterns visualized as a bar chart.

## Features

- Multi-class classification across 23 traffic categories (normal + 22 attack types)
- REST API built with FastAPI, with interactive Swagger docs at `/docs`
- Web dashboard with dropdown-based sample scenarios for DoS, Probe, R2L, U2R, and normal traffic
- Prediction history logged to SQLite and visualized live with matplotlib
- Input validation via Pydantic schemas

## Tech stack

| Layer | Tools |
|---|---|
| Model | scikit-learn (Random Forest) |
| Data | NSL-KDD (KDDTrain+) |
| Backend | FastAPI, Uvicorn |
| Validation | Pydantic |
| Storage | SQLite |
| Visualization | Matplotlib |
| Frontend | HTML, vanilla JS, Jinja2 templates |

## Model performance

- **Overall accuracy:** 99.80%
- Trained on the full NSL-KDD feature set (41 features) using `RandomForestClassifier(n_estimators=100)`

**Known limitation:** NSL-KDD is heavily imbalanced. `normal` and DoS attacks like `neptune` have tens of thousands of training examples, while U2R attacks (e.g. `buffer_overflow`, `rootkit`) have only a few dozen. As a result, per-class recall on U2R and R2L attacks is meaningfully lower than the headline accuracy suggests — the model is far more confident and accurate on DoS/Probe/normal traffic than on rare attack types. This is a well-documented characteristic of the NSL-KDD dataset itself, not specific to this implementation.

## Project structure

```
network-traffic-anomaly/
├── app/
│   ├── main.py              # FastAPI app and routes
│   ├── schemas.py           # Pydantic input schema
│   ├── model.py              # Model loading and prediction logic
│   ├── database.py           # SQLite logging
│   ├── chart.py               # Matplotlib chart generation
│   └── templates/
│       └── index.html        # Dashboard UI
├── models/
│   ├── random_forest_model.pkl
│   ├── label_encoders.pkl
│   ├── target_encoder.pkl
│   └── feature_columns.pkl
├── notebooks/
│   └── train.py               # Training script
├── data/
│   └── KDDTrain+.txt
├── requirements.txt
└── README.md
```

## Setup

**1. Clone the repository**
```bash
git clone https://github.com/harsh0101831-source/network-traffic-anomaly.git
cd network-traffic-anomaly
```

**2. Create and activate a virtual environment**
```bash
python -m venv venv
# Windows
.\venv\Scripts\Activate.ps1
# macOS/Linux
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. (Optional) Retrain the model**

Pre-trained model files are already included in `models/`. To retrain from scratch:
```bash
python notebooks/train.py
```

**5. Run the app**
```bash
uvicorn app.main:app --reload
```

Visit `http://127.0.0.1:8000/` for the dashboard, or `http://127.0.0.1:8000/docs` for the API reference.

## API

**POST `/predict`**

Accepts a JSON object of traffic features and returns a classification.

```json
{
  "protocol_type": "tcp",
  "service": "private",
  "flag": "S0",
  "src_bytes": 0,
  "dst_bytes": 0,
  "count": 200,
  "srv_count": 200,
  "duration": 0
}
```

Response:
```json
{
  "prediction": "neptune",
  "confidence": 0.87
}
```

**GET `/history-chart`**

Returns a PNG image summarizing prediction history by class.

## Future enhancements

- **Live packet capture:** Replace manual form input with a live packet-sniffing pipeline (e.g. scapy/pyshark) that aggregates raw packets into connection-level flow features and feeds them into the model in real time via WebSockets. The hardest part of this — flow feature extraction — is a substantial undertaking on its own, comparable to tools like CICFlowMeter.
- **LLM-based prediction explanations:** Add a retrieval step that looks up a short knowledge-base entry for the predicted attack type (what it does, typical impact, mitigation) and passes it to an LLM alongside the triggering feature values, to generate a plain-English explanation of *why* a given connection was flagged — rather than just returning a raw label and confidence score.
- **Class imbalance mitigation:** Explore `class_weight='balanced'` or SMOTE oversampling to improve recall on underrepresented attack types (U2R, R2L).

## Dataset

[NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html) — an improved version of the original KDD Cup 1999 dataset, addressing known redundancy issues in the source data.
