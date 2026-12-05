import os
import json
import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD PROCESSED DATA
# ==========================================

data = np.load("data/processed/processed_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

print("Processed data loaded successfully!")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==========================================
# 2. HANDLE CLASS IMBALANCE
# ==========================================

negative_count = np.sum(y_train == 0)
positive_count = np.sum(y_train == 1)

scale_pos_weight = negative_count / positive_count

print("\nNegative samples:", negative_count)
print("Positive samples:", positive_count)
print("XGBoost scale_pos_weight:", round(scale_pos_weight, 2))


# ==========================================
# 3. INITIALIZE MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=scale_pos_weight,
        reg_lambda=2,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# 4. TRAIN AND EVALUATE MODELS
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

results = {}
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 55)
    print("TRAINING:", name)
    print("=" * 55)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(
            y_test, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            y_test, predictions, zero_division=0
        )),
        "f1_score": float(f1_score(
            y_test, predictions, zero_division=0
        )),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(
            y_test, probabilities
        ))
    }

    results[name] = metrics
    trained_models[name] = model

    print("\nPerformance metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{filename}.joblib"
    )


# ==========================================
# 5. SAVE MODEL COMPARISON RESULTS
# ==========================================

with open("outputs/models/model_comparison.json", "w") as file:
    json.dump(results, file, indent=4)


# ==========================================
# 6. IDENTIFY BEST MODEL BY PR-AUC
# ==========================================

best_model_name = max(
    results,
    key=lambda name: results[name]["pr_auc"]
)

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    "models/best_model.joblib"
)

print("\n" + "=" * 55)
print("MODEL COMPARISON")
print("=" * 55)

for name, metrics in results.items():
    print(
        f"{name}: "
        f"PR-AUC = {metrics['pr_auc']:.4f}, "
        f"Recall = {metrics['recall']:.4f}, "
        f"F1 = {metrics['f1_score']:.4f}"
    )

print("\nBest model based on PR-AUC:", best_model_name)
print("Saved as models/best_model.joblib")

print("\nAll models trained successfully!")


