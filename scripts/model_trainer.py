"""
Module: model_trainer.py

This module handles:
- Train/test split
- Scaling all numeric features
- Training the model
- Saving model/scaler/features PKL artifacts
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib
from pathlib import Path


# -----------------------------------------------------------
# Save train/test PKL artifacts for dashboard
# -----------------------------------------------------------
def save_dataset_splits(X_train, X_test, y_train, y_test):
    """Save train-test split artifacts."""
    project_root = Path(__file__).resolve().parent.parent
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)

    joblib.dump(X_train, artifacts_dir / "X_train.pkl")
    joblib.dump(X_test, artifacts_dir / "X_test.pkl")
    joblib.dump(y_train, artifacts_dir / "y_train.pkl")
    joblib.dump(y_test, artifacts_dir / "y_test.pkl")

    print("✅ Dataset train/test PKL artifacts saved.")


# -----------------------------------------------------------
# Preprocess for training
# -----------------------------------------------------------
def preprocess_for_model(
    df_processed: pd.DataFrame,
    target_col: str,
    test_size: float = 0.2,
    random_state: int = 42
):
    """
    Preprocess the dataset:
    - Train/test split
    - Scale ALL numeric columns (including binaries & one-hot encoded)
    """

    print("\n🔧 Starting preprocessing phase (model_trainer)...")

    # Separate features and target
    X = df_processed.drop(columns=[target_col])
    y = df_processed[target_col]

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"Split completed. Train: {len(X_train)}, Test: {len(X_test)}")

    # Detect numeric columns automatically
    numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    print(f"Numeric columns detected: {len(numeric_cols)}")

    # Scale ALL numeric columns
    scaler = StandardScaler()

    scaler.fit(X_train[numeric_cols])

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numeric_cols] = scaler.transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    print("✅ Scaling completed using ALL numeric features.")

    # Save train/test splits for dashboard
    save_dataset_splits(X_train_scaled, X_test_scaled, y_train, y_test)

    # Save final feature list
    model_features = X_train_scaled.columns.tolist()

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, model_features


# -----------------------------------------------------------
# Train model + save artifacts
# -----------------------------------------------------------
def train_model(X_train, y_train, scaler, model_features):
    """Train Logistic Regression model and save artifacts."""

    # Initialize model
    model = LogisticRegression(
        random_state=42,
        solver='liblinear',
        class_weight='balanced'
    )

    # Train
    model.fit(X_train, y_train)
    print("✅ Model trained successfully.")

    project_root = Path(__file__).resolve().parent.parent

    # Save model
    model_path = project_root / "models" / "final_model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"💾 Model saved at: {model_path}")

    # Save scaler
    scaler_path = project_root / "artifacts" / "scaler.pkl"
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)
    print(f"💾 Scaler saved at: {scaler_path}")

    # Save feature list
    features_path = project_root / "artifacts" / "model_features.pkl"
    features_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_features, features_path)
    print(f"💾 Feature list saved at: {features_path}")

    return model
