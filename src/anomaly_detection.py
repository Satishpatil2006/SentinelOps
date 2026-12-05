import os
import joblib
import numpy as np
import json

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

data = np.load("data/processed/processed_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

print("Data loaded successfully!")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# ==========================================
# 2. TRAIN USING NORMAL OPERATIONS ONLY
# ==========================================

X_normal = X_train[y_train == 0]

print("\nNormal training records:", len(X_normal))

# ==========================================
# 3. TRAIN ISOLATION FOREST
# ==========================================

model = IsolationForest(
    n_estimators=300,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

model.fit(X_normal)

print("\nIsolation Forest trained successfully!")

# ==========================================
# 4. DETECT ANOMALIES
# ==========================================

# Isolation Forest:
# 1 = normal
# -1 = anomaly

raw_predictions = model.predict(X_test)

predictions = np.where(raw_predictions == -1, 1, 0)

# Lower decision scores indicate more unusual records
anomaly_scores = -model.decision_function(X_test)

# ==========================================
# 5. EVALUATE AGAINST FAILURE LABELS
# ==========================================

print("\n========== ANOMALY DETECTION RESULTS ==========")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("Precision:", round(
    precision_score(y_test, predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, predictions, zero_division=0), 4
))

print("F1-score:", round(
    f1_score(y_test, predictions, zero_division=0), 4
))

print("PR-AUC:", round(
    average_precision_score(y_test, anomaly_scores), 4
))

# ==========================================
# 6. SAVE MODEL
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/anomaly", exist_ok=True)

joblib.dump(
    model,
    "models/isolation_forest.joblib"
)

# Save anomaly detection results
np.savez_compressed(
    "outputs/anomaly/anomaly_results.npz",
    actual=y_test,
    predicted=predictions,
    anomaly_scores=anomaly_scores
)

print("\nAnomaly detection model saved!")
print("Results saved inside outputs/anomaly/")

