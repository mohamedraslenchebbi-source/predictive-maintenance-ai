
import os
import joblib
import numpy as np
import pandas as pd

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

X_train = joblib.load("data/processed/X_train.pkl")
X_val = joblib.load("data/processed/X_val.pkl")
X_test = joblib.load("data/processed/X_test.pkl")

y_train = joblib.load("data/processed/y_train.pkl")
y_val = joblib.load("data/processed/y_val.pkl")
y_test = joblib.load("data/processed/y_test.pkl")

preprocessor = joblib.load("models/preprocessor.pkl")

print("Data loaded successfully!")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ==========================================
# 2. DEFINE MODELS
# ==========================================

scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# 3. TRAIN AND EVALUATE ON VALIDATION
# ==========================================

results = {}

thresholds = np.arange(0.10, 0.91, 0.05)

print("\n========== VALIDATION RESULTS ==========")

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    val_proba = model.predict_proba(X_val)[:, 1]

    best_threshold = 0.5
    best_f1 = 0

    for threshold in thresholds:

        val_pred = (val_proba >= threshold).astype(int)

        current_f1 = f1_score(
            y_val,
            val_pred,
            zero_division=0
        )

        if current_f1 > best_f1:
            best_f1 = current_f1
            best_threshold = threshold

    val_pred = (val_proba >= best_threshold).astype(int)

    precision = precision_score(
        y_val, val_pred, zero_division=0
    )

    recall = recall_score(
        y_val, val_pred, zero_division=0
    )

    ap = average_precision_score(y_val, val_proba)

    roc = roc_auc_score(y_val, val_proba)

    results[name] = {
        "model": model,
        "threshold": float(best_threshold),
        "precision": precision,
        "recall": recall,
        "f1": best_f1,
        "ap": ap,
        "roc_auc": roc
    }

    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-score: {best_f1:.3f}")
    print(f"Average Precision: {ap:.3f}")
    print(f"ROC-AUC: {roc:.3f}")


# ==========================================
# 4. SELECT BEST MODEL
# ==========================================

best_name = max(
    results,
    key=lambda name: results[name]["f1"]
)

best_model = results[best_name]["model"]
best_threshold = results[best_name]["threshold"]

print("\n========== MODEL SELECTION ==========")
print("Selected model:", best_name)
print(f"Selected threshold: {best_threshold:.2f}")


# ==========================================
# 5. FINAL TEST EVALUATION
# ==========================================

test_proba = best_model.predict_proba(X_test)[:, 1]

test_pred = (test_proba >= best_threshold).astype(int)

print("\n========== FINAL TEST RESULTS ==========")

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_pred))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_pred,
    zero_division=0
))

print("Accuracy:", accuracy_score(y_test, test_pred))
print("Precision:", precision_score(y_test, test_pred, zero_division=0))
print("Recall:", recall_score(y_test, test_pred, zero_division=0))
print("F1-score:", f1_score(y_test, test_pred, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, test_proba))
print("Average Precision:", average_precision_score(y_test, test_proba))


# ==========================================
# 6. SAVE SELECTED MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/best_model.pkl")

joblib.dump(
    {
        "model_name": best_name,
        "threshold": best_threshold
    },
    "models/model_config.pkl"
)

print("\nBest model and configuration saved successfully!")


# ==========================================
# 7. XGBOOST FEATURE IMPORTANCE
# ==========================================

if best_name == "XGBoost":

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": best_model.feature_importances_
    }).sort_values(
        by="Importance",
        ascending=False
    )

    print("\n========== FEATURE IMPORTANCE ==========")
    print(importance_df.to_string(index=False))

