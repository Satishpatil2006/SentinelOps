import os
import json
import joblib
import numpy as np
import shap
import matplotlib.pyplot as plt

# ==========================================
# 1. LOAD MODEL AND TEST DATA
# ==========================================

model = joblib.load("models/best_model.joblib")

data = np.load("data/processed/processed_data.npz")

X_test = data["X_test"]
y_test = data["y_test"]

with open("models/feature_names.json", "r") as file:
    feature_names = json.load(file)

# ==========================================
# 2. CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs("outputs/shap", exist_ok=True)

# Use a sample for faster explanation
X_sample = X_test[:500]

print("Model loaded successfully!")
print("Explaining", len(X_sample), "test records")

# ==========================================
# 3. CALCULATE SHAP VALUES
# ==========================================

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_sample)

# Handle binary classification output
if isinstance(shap_values, list):
    shap_values = shap_values[1]

elif len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]

print("SHAP values calculated successfully!")
print("SHAP shape:", shap_values.shape)

# ==========================================
# 4. GLOBAL FEATURE IMPORTANCE
# ==========================================

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    plot_type="bar",
    show=False
)

plt.tight_layout()
plt.savefig(
    "outputs/shap/global_feature_importance.png",
    bbox_inches="tight"
)
plt.close()

# ==========================================
# 5. SHAP SUMMARY PLOT
# ==========================================

shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    show=False
)

plt.savefig(
    "outputs/shap/shap_summary.png",
    bbox_inches="tight"
)
plt.close()

# ==========================================
# 6. EXPLAIN ONE MACHINE PREDICTION
# ==========================================

sample_index = 0

machine_prediction = model.predict(
    X_sample[sample_index:sample_index + 1]
)[0]

machine_probability = model.predict_proba(
    X_sample[sample_index:sample_index + 1]
)[0][1]

print("\n========== MACHINE EXPLANATION ==========")

print("Actual failure:", y_test[sample_index])
print("Predicted failure:", machine_prediction)
print("Failure probability:", round(float(machine_probability), 4))

# Waterfall plot
explanation = explainer(
    X_sample[sample_index:sample_index + 1]
)

if len(explanation.shape) == 3:
    explanation = explanation[:, :, 1]

shap.plots.waterfall(
    explanation[0],
    max_display=8,
    show=False
)

plt.savefig(
    "outputs/shap/machine_explanation.png",
    bbox_inches="tight"
)
plt.close()

print("\nSHAP explanation completed!")
print("Charts saved inside outputs/shap/")

