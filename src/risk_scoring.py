import os
import json
import joblib
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD TRAINED MODELS AND DATA
# ==========================================

xgb_model = joblib.load("models/xgboost.joblib")

anomaly_model = joblib.load(
    "models/isolation_forest.joblib"
)

data = np.load("data/processed/processed_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]
y_test = data["y_test"]

print("Models loaded successfully!")


# ==========================================
# 2. CALCULATE FAILURE SCORES
# ==========================================

failure_scores = (
    xgb_model.predict_proba(X_test)[:, 1] * 100
)


# ==========================================
# 3. CALCULATE ANOMALY SCORES
# ==========================================

# Train reference distribution using normal training records
y_train = data["y_train"]

X_normal = X_train[y_train == 0]

normal_anomaly_scores = -anomaly_model.decision_function(
    X_normal
)

# Calculate anomaly scores for test records
test_anomaly_scores = -anomaly_model.decision_function(
    X_test
)

# Convert anomaly scores into percentile ranks
sorted_reference = np.sort(normal_anomaly_scores)

anomaly_scores = (
    np.searchsorted(
        sorted_reference,
        test_anomaly_scores,
        side="right"
    ) / len(sorted_reference)
) * 100


# ==========================================
# 4. CALCULATE COMBINED RISK SCORE
# ==========================================

risk_scores = (
    0.70 * failure_scores +
    0.30 * anomaly_scores
)

risk_scores = np.clip(risk_scores, 0, 100)


# ==========================================
# 5. CLASSIFY MACHINE RISK
# ==========================================

def classify_risk(score):

    if score >= 75:
        return "Critical"

    elif score >= 50:
        return "High"

    elif score >= 25:
        return "Medium"

    else:
        return "Low"


risk_categories = [
    classify_risk(score)
    for score in risk_scores
]


# ==========================================
# 6. CREATE RISK REPORT
# ==========================================

report = pd.DataFrame({

    "Machine_ID": np.arange(1, len(X_test) + 1),

    "Actual_Failure": y_test,

    "Failure_Score": np.round(failure_scores, 2),

    "Anomaly_Score": np.round(anomaly_scores, 2),

    "Combined_Risk_Score": np.round(risk_scores, 2),

    "Risk_Level": risk_categories

})


# ==========================================
# 7. ADD MAINTENANCE RECOMMENDATIONS
# ==========================================

recommendations = {

    "Low": "Continue routine monitoring.",

    "Medium": "Monitor machine operating conditions.",

    "High": "Schedule a maintenance inspection.",

    "Critical": "Prioritize immediate machine inspection."

}

report["Recommendation"] = report["Risk_Level"].map(
    recommendations
)


# ==========================================
# 8. SAVE REPORT
# ==========================================

os.makedirs("outputs/risk", exist_ok=True)

report.to_csv(
    "outputs/risk/machine_risk_report.csv",
    index=False
)


# ==========================================
# 9. GENERATE SUMMARY
# ==========================================

risk_distribution = (
    report["Risk_Level"]
    .value_counts()
    .reindex(
        ["Low", "Medium", "High", "Critical"],
        fill_value=0
    )
)

summary = {

    "total_machines": int(len(report)),

    "average_risk_score": round(
        float(report["Combined_Risk_Score"].mean()), 2
    ),

    "risk_distribution": {
        key: int(value)
        for key, value in risk_distribution.items()
    }

}

with open("outputs/risk/risk_summary.json", "w") as file:
    json.dump(summary, file, indent=4)


# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n========== SENTINELAI RISK REPORT ==========")

print("\nTotal machines analyzed:", len(report))

print(
    "\nAverage risk score:",
    summary["average_risk_score"]
)

print("\nRisk distribution:")
print(risk_distribution)

print("\nFirst 10 machine assessments:")

print(
    report.head(10).to_string(index=False)
)

print("\nRisk report saved successfully!")

print("Location: outputs/risk/machine_risk_report.csv")

