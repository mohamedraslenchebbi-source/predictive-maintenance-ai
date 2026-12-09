
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load the industrial dataset
data_path = "data/raw/ai4i2020.csv"

df = pd.read_csv(data_path)

# Display basic information
print("\n========== DATASET OVERVIEW ==========")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nMachine failure distribution:")
print(df["Machine failure"].value_counts())

import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create results directory
os.makedirs("results", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Machine failure distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Machine failure",
    hue="Machine failure",
    palette="Set2",
    legend=False
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Observations")
plt.tight_layout()
plt.savefig("results/failure_distribution.png", dpi=300)
plt.show()


# 2. Operating conditions by machine status
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for i, feature in enumerate(features):

    sns.boxplot(
        data=df,
        x="Machine failure",
        y=feature,
        hue="Machine failure",
        palette="Set2",
        legend=False,
        ax=axes[i]
    )

    axes[i].set_title(feature)
    axes[i].set_xlabel("Machine Failure (0 = Normal, 1 = Failure)")

axes[-1].axis("off")

plt.suptitle(
    "Operating Conditions: Normal vs Failed Machines",
    fontsize=16
)

plt.tight_layout()
plt.savefig("results/operating_conditions.png", dpi=300)
plt.show()


# 3. Correlation analysis
numeric_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

plt.figure(figsize=(10, 7))

correlation = df[numeric_features].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Between Operating Parameters")
plt.tight_layout()
plt.savefig("results/correlation_matrix.png", dpi=300)
plt.show()

print("\nEDA visualizations saved successfully!")
