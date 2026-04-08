"""
FastAPI Backend — Fraud Detection Web App (Fixed)
Run: uvicorn main:app --reload
"""
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import numpy as np
import joblib, os

app = FastAPI(title="Fraud Detection API")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

MODEL_PATH    = "model/fraud_model.pkl"
FEATURES_PATH = "model/feature_names.pkl"
model = None
feature_names = []

def load_model():
    global model, feature_names
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        feature_names = joblib.load(FEATURES_PATH)
        print(f"✅ Model loaded. Features: {feature_names}")
    else:
        print("⚠️  Model not found. Run train_model.py first.")

load_model()

class TransactionInput(BaseModel):
    amount: float
    hour: int
    day_of_week: int
    merchant_risk: float
    location_match: int
    prev_txn_count: int
    velocity: float
    device_trust: float

class QuizInput(BaseModel):
    q_amount: float
    q_hour: int
    q_day: int
    q_merchant_known: str
    q_location: str
    q_txn_today: int
    q_avg_spend: float
    q_device: str


def human_to_model_features(amount, hour, day_of_week, merchant_risk,
                              location_match, prev_txn_count, velocity, device_trust):
    """
    Maps human-readable inputs → V1-V28 + Amount feature vector.
    The real model was trained on PCA features V1-V28 from bank data.
    We reconstruct a plausible PCA vector from risk signals.
    """
    v = np.zeros(29)  # indices 0-27 = V1-V28, index 28 = Amount
    v[28] = amount

    # Normalize
    norm_amount    = np.clip((amount - 100) / 500, -3, 3)
    norm_hour      = np.sin(2 * np.pi * hour / 24)
    norm_merchant  = (merchant_risk - 0.5) * 4
    norm_location  = (1 - location_match) * 2
    norm_device    = (1 - device_trust) * 2
    norm_velocity  = np.clip((velocity - 500) / 1000, -2, 2)
    norm_txn       = np.clip((prev_txn_count - 3) / 5, -2, 2)

    # Map to key PCA features (V14, V4, V12, V10 are top fraud indicators)
    v[3]  = -norm_merchant * 2
    v[13] = -norm_location * 2
    v[11] = -norm_merchant - norm_location
    v[9]  = -norm_velocity
    v[16] =  norm_hour
    v[2]  = -norm_amount * 0.5
    v[6]  = -norm_device
    v[1]  =  norm_txn * 0.5

    # Night-time + high amount boost fraud signal
    if hour in range(0, 5) and amount > 5000:
        v[13] -= 1.5
        v[3]  -= 1.0

    # Risky merchant + unusual location = strong fraud signal
    if merchant_risk > 0.6 and location_match == 0:
        v[13] -= 2.0
        v[3]  -= 1.5

    return v


def make_prediction(v_array):
    if model is None:
        return {"error": "Model not loaded. Run train_model.py first."}

    features_dict = {}
    for fname in feature_names:
        if fname == 'Amount':
            features_dict[fname] = v_array[28]
        elif fname.startswith('V'):
            idx = int(fname[1:]) - 1
            features_dict[fname] = v_array[idx]

    vals  = np.array([[features_dict[f] for f in feature_names]])
    proba = float(model.predict_proba(vals)[0][1])
    pred  = int(proba >= 0.5)
    risk  = "HIGH" if proba >= 0.7 else "MEDIUM" if proba >= 0.4 else "LOW"

    return {
        "prediction":        pred,
        "fraud_probability": round(proba * 100, 2),
        "risk_level":        risk,
        "is_fraud":          bool(pred),
        "message": (
            "🚨 FRAUD DETECTED — This transaction has been flagged and blocked."
            if pred else
            "✅ LEGITIMATE — Transaction appears safe to proceed."
        )
    }


def quiz_to_features(q: QuizInput):
    merchant_map = {"yes": 0.1, "no": 0.6, "new": 0.8}
    location_map = {"yes": 1,   "no": 0}
    device_map   = {"yes": 1.0, "shared": 0.5, "new": 0.2}
    velocity     = q.q_avg_spend / max(q.q_txn_today, 1)
    return human_to_model_features(
        amount         = q.q_amount,
        hour           = q.q_hour,
        day_of_week    = q.q_day,
        merchant_risk  = merchant_map.get(q.q_merchant_known, 0.5),
        location_match = location_map.get(q.q_location, 1),
        prev_txn_count = q.q_txn_today,
        velocity       = velocity,
        device_trust   = device_map.get(q.q_device, 0.5),
    )


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict/transaction")
async def predict_transaction(data: TransactionInput):
    v = human_to_model_features(
        amount         = data.amount,
        hour           = data.hour,
        day_of_week    = data.day_of_week,
        merchant_risk  = data.merchant_risk,
        location_match = data.location_match,
        prev_txn_count = data.prev_txn_count,
        velocity       = data.velocity,
        device_trust   = data.device_trust,
    )
    return JSONResponse(make_prediction(v))

@app.post("/predict/quiz")
async def predict_quiz(data: QuizInput):
    v = quiz_to_features(data)
    return JSONResponse(make_prediction(v))

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}
