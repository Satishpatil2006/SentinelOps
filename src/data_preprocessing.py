import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/raw/ai4i2020.csv")

print("Dataset loaded successfully:", df.shape)


# ==========================================
# 2. DEFINE TARGET AND FEATURES
# ==========================================

target = "Machine failure"

# Columns that must not be used as predictors
columns_to_remove = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

X = df.drop(columns=columns_to_remove + [target])
y = df[target]

print("\nSelected features:")
print(X.columns.tolist())


# ==========================================
# 3. IDENTIFY FEATURE TYPES
# ==========================================

categorical_features = ["Type"]

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]


# ==========================================
# 4. CREATE PREPROCESSING PIPELINE
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)


# ==========================================
# 5. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 6. FIT ON TRAINING DATA ONLY
# ==========================================

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Convert sparse matrices to dense arrays if necessary
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()


# ==========================================
# 7. SAVE PROCESSED DATA
# ==========================================

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

np.savez_compressed(
    "data/processed/processed_data.npz",
    X_train=X_train_processed,
    X_test=X_test_processed,
    y_train=y_train.to_numpy(),
    y_test=y_test.to_numpy()
)

joblib.dump(
    preprocessor,
    "models/preprocessor.joblib"
)

feature_names = preprocessor.get_feature_names_out().tolist()

with open("models/feature_names.json", "w") as file:
    json.dump(feature_names, file, indent=4)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n========== PREPROCESSING RESULTS ==========")

print("Training feature shape:", X_train_processed.shape)
print("Testing feature shape:", X_test_processed.shape)

print("\nTraining target distribution:")
print(pd.Series(y_train).value_counts())

print("\nTesting target distribution:")
print(pd.Series(y_test).value_counts())

print("\nProcessed feature names:")
print(feature_names)

print("\nPreprocessing completed successfully!")

