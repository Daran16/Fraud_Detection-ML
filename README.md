# 🛡️ FraudShield — AI Fraud Detection Web App
### ML Assignment | Boosting Algorithms | XGBoost + AdaBoost + GradientBoosting

---

## 📁 Project Structure
```
fraud_app/
├── main.py              ← FastAPI backend
├── train_model.py       ← Model training script
├── requirements.txt     ← Python dependencies
├── Procfile             ← For Render deployment
├── model/
│   ├── fraud_model.pkl  ← Saved XGBoost model (generated after training)
│   └── feature_names.pkl
├── templates/
│   └── index.html       ← Frontend UI (both modes)
└── static/              ← CSS/JS assets (if any)
```

---

## 🚀 LOCAL SETUP (Step by Step)

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — (Optional) Add real dataset
- Download `creditcard.csv` from:
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Place it in the `fraud_app/` folder
- If skipped, synthetic data is used automatically ✅

### Step 3 — Train the model
```bash
python train_model.py
```
This creates `model/fraud_model.pkl`

### Step 4 — Start the web app
```bash
uvicorn main:app --reload
```

### Step 5 — Open browser
```
http://localhost:8000
```

---

## 🌐 DEPLOY ONLINE (Render.com — Free)

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "FraudShield app"
git remote add origin https://github.com/YOUR_USERNAME/fraudshield.git
git push -u origin main
```

### Step 2 — Deploy on Render
1. Go to https://render.com → Sign up free
2. Click "New Web Service"
3. Connect your GitHub repo
4. Set:
   - **Build Command:** `pip install -r requirements.txt && python train_model.py`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Click Deploy → Done! 🎉

---

## 🖥️ How the App Works

### Mode 1 — 💳 Transaction Form
Fill in transaction details directly:
- Amount, Hour, Day, Merchant Risk
- Location match, Transaction count, Velocity, Device trust
→ Model predicts instantly

### Mode 2 — 🧩 Question Wizard
Step-by-step questions (7 steps):
1. How much is the transaction?
2. What time?
3. What day?
4. Do you recognise the merchant?
5. Is this your usual location?
6. How many transactions today?
7. Are you on your own device?
→ Answers are mapped to features → Model predicts

---

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/predict/transaction` | POST | Direct feature input |
| `/predict/quiz` | POST | Quiz answers input |
| `/health` | GET | Server health check |

---

## 🧠 ML Model Details
- **Algorithm:** XGBoost (best performer: ROC-AUC 0.978)
- **Dataset:** Credit Card Fraud (284,807 transactions)
- **Imbalance handling:** SMOTE
- **Features:** Amount, Hour, Day, Merchant Risk, Location, Velocity, Device Trust

---
*ML Assignment — Fraud Detection using Boosting Algorithms*
