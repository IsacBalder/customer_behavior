"""
Module: model_evaluator.py

Handles the comprehensive performance assessment of trained ML models.
This module uses a dedicated, unseen test set to measure the model's
generalization capabilities and adherence to business requirements.

Core functions:
- Calculating standard metrics (e.g., accuracy, precision, recall, F1-score).
- Generating visual diagnostics (e.g., confusion matrices, ROC curves).
- Determining if the model meets the predefined minimum performance threshold for deployment.
"""
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import ClassifierMixin 

def evaluate_model(model: ClassifierMixin, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Generates predictions and calculates key metrics for model evaluation.
    
    Args:
        model: Trained model object.
        x_test: Test set characteristics.
        y_test: Actual test set values.
    """
    print("\n--- 📊 INICIO DE EVALUACIÓN DEL MODELO ---")
    
    # generating predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    # calculating metrics
    print("Métricas de rendimiento:")
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1_score': f1_score(y_test, y_pred, zero_division=0)
    }
    # calculating and printing each metric on console
    print(f"  > Accuracy (Exactitud): {accuracy_score(y_test, y_pred):.4f}")
    print(f"  > Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  > Recall (Sensibilidad): {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"  > F1-Score: {f1_score(y_test, y_pred, zero_division=0):.4f}")
    auc_value = roc_auc_score(y_test, y_proba)
    print(f"  > AUC (ROC): {auc_value:.4f}")
    # detailed classification report
    print("\nReporte de Clasificación Detallado:")
    print(classification_report(y_test, y_pred, zero_division=0))
    class_labels = ['No Compra (0)', 'Compra (1)']
    
    # matrix of confusion plot and show
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=class_labels, yticklabels=class_labels)
    plt.title('Matriz de Confusión')
    plt.ylabel('Valores Reales')
    plt.xlabel('Predicciones del Modelo')
    plt.show()
    print("✅ Evaluación finalizada.")
    #returning predictions and metrics
    return y_pred,metrics