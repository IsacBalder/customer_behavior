"""
Main execution script for the Customer Behavior Prediction Pipeline.

This script orchestrates the entire machine learning workflow:
1. Data ingestion (loading new data for inference).
2. Data preprocessing and feature engineering.
3. Model loading and inference execution.
4. Saving final predictions to a structured output format.

Adheres to internal coding standards (PEP 8) and utilizes standardized
data contracts for all inter-module communication.

Author: Data Science Platform Team
Date: 2025-11-20
Version: 1.0.0
"""
import pandas as pd
from pathlib import Path
from data_loader import load_data
from data_cleaning import clean_data
from features import engineer_features
from model_trainer import preprocess_for_model, train_model
from model_evaluator import evaluate_model
from predict import predict   

# --- Pipeline configuration ---
FILE_NAME = 'customerData_500k.csv'
TARGET_COLUMN = 'purchasestatus'


def load_data_for_prediction():
    """
    
    SIMULATED FUNCTION: Load new customer data for prediction.
    
    """
    data = {
        'annualincome': [95000, 140000, 50000],
        'timespentonwebsite': [250, 150, 400],
        'numberofpurchases': [30, 8, 18],
        'customertenureyears': [7, 3, 5],
        'lastpurchasedaysago': [5, 60, 120],
        'preferreddevice': ['mobile', 'desktop', 'tablet'],
        'customersegment': ['vip', 'regular', 'premium'],
        'region': ['east', 'north', 'south'],
        'loyaltyprogram': [1, 1, 0],
        'referralsource': ['organic', 'paid ads', 'email'],
        'productcategory': ['electronics', 'apparel', 'services'],
        'customerid': [9001, 9002, 9003],
    }
    return pd.DataFrame(data)




def main():
    #Getting path to data file 
    #starting the pipeline
    print("\n=== INICIO DEL PIPELINE  ===")
    project_root = Path(__file__).resolve().parent.parent
    DATA_PATH = project_root / 'data' / 'raw' / FILE_NAME
    
    try:
        """trying to execute the pipeline and catching errors in several steps"""
        # ---------------------------------------------
        #   SEGMENT: LOAD → CLEAN → FEATURE ENGINEERING
        # ---------------------------------------------
        data_raw = load_data(DATA_PATH)
        data_cleaned = clean_data(data_raw)
        data_processed = engineer_features(data_cleaned)

        print("\n✅ PREPROCESAMIENTO COMPLETADO.")
        print(f"DataFrame final después de FE: {data_processed.shape}")
        # showing first 5 rows of processed data
        print(data_processed.head())
        
        # -------------------------------------
        # TRAIN / TEST SPLIT + SCALING
        # -------------------------------------
        # preparing data for model training given the target column defined above
        X_train, X_test, y_train, y_test, scaler, model_features = preprocess_for_model(
            df_processed=data_processed,
            target_col=TARGET_COLUMN
        )

        # --------------------------------------
        # 3. MODEL TRAINING
        # --------------------------------------
        # training the model with training data
        model = train_model(X_train, y_train, scaler, model_features)

        # --------------------------------------
        # 4. MODEL EVALUATION
        # --------------------------------------
        # evaluating the model with test data
        y_pred, metrics = evaluate_model(model, X_test, y_test)
        print(f"\n🏆 Mejor F1-Score obtenido: {metrics['f1_score']:.4f}")

        # --------------------------------------
        # 5. PREDICCIÓN CON NUEVOS DATOS
        # --------------------------------------
        print("\n===  PREDICIENDO NUEVOS CLIENTES ===")
        new_data = load_data_for_prediction()
        prediction_results = predict(new_data)
        print("\n Predicciones generadas:")
        print(prediction_results)

        print("\n=== PIPELINE COMPLETO FINALIZADO ===")

    except FileNotFoundError as e:
        print(f"\n ERROR FATAL: Archivo no encontrado: {e}")

    except Exception as e:
        print(f"\n ERROR EN LA EJECUCIÓN DEL FLUJO: {e}")



if __name__ == '__main__':
    main()
