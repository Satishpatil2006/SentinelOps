import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output directory
os.makedirs("outputs/eda", exist_ok=True)

# Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

sns.set_theme(style="whitegrid")

# 1. Machine Failure Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Machines")
plt.savefig("outputs/eda/failure_distribution.png")
plt.close()

# 2. Numerical Feature Distributions
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for feature in features:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=feature, hue="Machine failure",
                 kde=True, bins=30)
    plt.title(f"Distribution of {feature}")
    plt.tight_layout()
    filename = feature.replace(" ", "_").replace("[", "").replace("]", "")
    plt.savefig(f"outputs/eda/{filename}.png")
    plt.close()

# 3. Correlation Heatmap
correlation_features = features + ["Machine failure"]

plt.figure(figsize=(10, 7))
correlation = df[correlation_features].corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/eda/correlation_heatmap.png")
plt.close()

# 4. Failure Rate by Machine Type
failure_by_type = df.groupby("Type")["Machine failure"].mean() * 100

plt.figure(figsize=(7, 5))
sns.barplot(x=failure_by_type.index, y=failure_by_type.values)
plt.title("Machine Failure Rate by Product Type")
plt.xlabel("Machine Type")
plt.ylabel("Failure Rate (%)")
plt.tight_layout()
plt.savefig("outputs/eda/failure_by_type.png")
plt.close()

print("EDA completed successfully!")
print("Charts saved inside outputs/eda/")

print("\nFailure rate by machine type:")
print(failure_by_type)

