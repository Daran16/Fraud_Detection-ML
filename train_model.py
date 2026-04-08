"""
Run this ONCE to train and save the model.
Usage: python train_model.py
If creditcard.csv is present it uses real data, else synthetic.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import joblib, os

print("Training model...")

try:
    df = pd.read_csv("creditcard.csv")
    print(f"Real dataset loaded: {df.shape}")
    df = df.drop(columns=["Time"], errors="ignore")
    scaler_amt = StandardScaler()
    df["Amount"] = scaler_amt.fit_transform(df[["Amount"]])
    X = df.drop("Class", axis=1)
    y = df["Class"]
except FileNotFoundError:
    print("creditcard.csv not found — using synthetic data")
    from sklearn.datasets import make_classification
    X_s, y_s = make_classification(
        n_samples=20000, n_features=8, n_informative=6,
        weights=[0.97, 0.03], random_state=42
    )
    cols = ["amount","hour","day_of_week","merchant_risk",
            "location_match","prev_txn_count","velocity","device_trust"]
    X = pd.DataFrame(X_s, columns=cols)
    y = pd.Series(y_s)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)

model = xgb.XGBClassifier(
    n_estimators=200, learning_rate=0.1, max_depth=4,
    subsample=0.8, colsample_bytree=0.8,
    use_label_encoder=False, eval_metric="logloss", random_state=42
)
model.fit(X_res, y_res)

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/fraud_model.pkl")
joblib.dump(list(X.columns), "model/feature_names.pkl")
print(f"✅ Model saved → model/fraud_model.pkl")
print(f"   Features: {list(X.columns)}")

# ── Accuracy & Performance Metrics ──────────────────────────────
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, f1_score
)

print("\n" + "=" * 55)
print("   MODEL PERFORMANCE ON TEST SET")
print("=" * 55)

y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc     = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)
f1      = f1_score(y_test, y_pred)
cm      = confusion_matrix(y_test, y_pred)

tn, fp, fn, tp = cm.ravel()
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall    = tp / (tp + fn) if (tp + fn) > 0 else 0

print(f"\n  Overall Accuracy      : {acc*100:.2f}%")
print(f"  ROC-AUC Score         : {roc_auc:.4f}")
print(f"  F1 Score (fraud class): {f1:.4f}")
print(f"  Precision (fraud)     : {precision:.4f}")
print(f"  Recall    (fraud)     : {recall:.4f}")

print(f"\n  Confusion Matrix:")
print(f"  ┌─────────────────────────────────┐")
print(f"  │              Predicted          │")
print(f"  │         Legit      Fraud        │")
print(f"  │ Legit   {tn:<10,}  {fp:<10,}   │")
print(f"  │ Fraud   {fn:<10,}  {tp:<10,}   │")
print(f"  └─────────────────────────────────┘")

print(f"\n  Frauds in test set    : {tp + fn}")
print(f"  Frauds caught (TP)    : {tp}  ✅")
print(f"  Frauds missed (FN)    : {fn}  ❌")
print(f"  False alarms  (FP)    : {fp}")

print(f"\n  Detailed Report:")
print(classification_report(y_test, y_pred,
      target_names=["Legitimate", "Fraud"]))
print("=" * 55)
