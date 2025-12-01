"""
Module: predict.py

Manages the inference execution phase of the pipeline. Its sole purpose is
to take a clean, pre-processed DataFrame and generate predictions (scores or labels).

Functions within this module:
- Loading the validated production model from the artifact store.
- Executing the model's prediction method on the new data.
- Returning the raw prediction results for downstream reporting.
"""
import pandas as pd
import joblib 
from pathlib import Path
from features import engineer_features  

def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent

def predict(input_data: pd.DataFrame) -> pd.DataFrame:

    root_path = get_project_root()
    SCALER_PATH = root_path / 'artifacts' / 'scaler.pkl'
    MODEL_PATH = root_path / 'models' / 'final_model.pkl'
    FEATURES_PATH = root_path / 'artifacts' / 'model_features.pkl'
    
    print("Iniciando la predicción...")
    df = input_data.copy()
    
    # loading artifacts
    scaler = joblib.load(SCALER_PATH) 
    model = joblib.load(MODEL_PATH)
    MODEL_FEATURES = joblib.load(FEATURES_PATH)

    # feature engineering
    df_engineered = engineer_features(df)
    
    # reindexing to match model features
    X_predict = df_engineered.reindex(columns=MODEL_FEATURES, fill_value=0)

    # scaling numeric columns
    numeric_cols = scaler.feature_names_in_
    X_predict[numeric_cols] = scaler.transform(X_predict[numeric_cols])

    # prediction
    predictions = model.predict(X_predict)
    
    # final results DataFrame
    df_results = pd.DataFrame({
        'customer_id': df_engineered['customerid'],
        'predicted_purchase_status': predictions
    })
    
    print("Predicción terminada. ✅")
    return df_results
