"""
model_dashboard.py
Enterprise-style model evaluation dashboard using PKL artifacts.
Generates performance metrics and explainability visuals.
"""

import joblib
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)

import matplotlib.pyplot as plt
import seaborn as sns

import shap


# -------------------------------------------------------
# Load all artifacts
# -------------------------------------------------------
def load_artifacts():
    root = Path(__file__).resolve().parent.parent.parent

    model = joblib.load(root / "models" / "final_model.pkl")
    scaler = joblib.load(root / "artifacts" / "scaler.pkl")
    features = joblib.load(root / "artifacts" / "model_features.pkl")

    X_test = joblib.load(root / "artifacts" / "X_test.pkl")
    y_test = joblib.load(root / "artifacts" / "y_test.pkl")

    return model, scaler, features, X_test, y_test


# -------------------------------------------------------
# Plot 1: Confusion Matrix
# -------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred):
    plt.figure(figsize=(5, 4))
    cm = confusion_matrix(y_true, y_pred)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# -------------------------------------------------------
# Plot 2: ROC + AUC
# -------------------------------------------------------
def plot_roc_curve(y_true, y_proba):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()


# -------------------------------------------------------
# Plot 3: Precision-Recall Curve
# -------------------------------------------------------
def plot_precision_recall(y_true, y_proba):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision)

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.show()


# -------------------------------------------------------
# Plot 4: Feature Importance (Logistic Regression)
# -------------------------------------------------------
def plot_feature_importance(model, features):
    if not hasattr(model, "coef_"):
        print("⚠️ Feature importance only available for linear models.")
        return

    coef = model.coef_[0]

    importance_df = pd.DataFrame({
        "feature": features,
        "importance": np.abs(coef)
    }).sort_values(by="importance", ascending=False)

    plt.figure(figsize=(7, 8))
    sns.barplot(data=importance_df.head(20), x="importance", y="feature")
    plt.title("Top 20 Feature Importances")
    plt.xlabel("Importance (absolute coefficient)")
    plt.show()


# -------------------------------------------------------
# Plot 5: SHAP Summary Plot
# -------------------------------------------------------
def plot_shap_summary(model, X_test):
    explainer = shap.LinearExplainer(model, X_test, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_test)

    shap.summary_plot(shap_values, X_test, show=True)


# -------------------------------------------------------
# Main
# -------------------------------------------------------
def main():
    print("🔍 Loading artifacts...")
    model, scaler, features, X_test, y_test = load_artifacts()

    # Ensure correct column order
    X_test = X_test.reindex(columns=features, fill_value=0)

    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # --- Plots ---
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_proba)
    plot_precision_recall(y_test, y_proba)
    plot_feature_importance(model, features)
    plot_shap_summary(model, X_test)


if __name__ == "__main__":
    main()
