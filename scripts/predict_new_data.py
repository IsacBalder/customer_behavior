"""
Module: predict_new_data.py

Provides a clean and production-ready interface to generate predictions 
using the pretrained Machine Learning pipeline. This script should be 
executed whenever new customer data needs to be scored, without retraining 
the model.

- Load the pre-trained model artifacts (scaler, model, feature list).
- Load a new dataset containing unseen customer records.
- Apply feature engineering to ensure compatibility with the model.
- Generate predictions and export results as a CSV file.

"""

import pandas as pd
from pathlib import Path
from predict import predict 


def load_new_customer_data(csv_path: Path) -> pd.DataFrame:
    """
    Loads a CSV file containing new customer data that will be used for prediction.

    Parameters:
        csv_path (Path): Absolute or relative path to the CSV file.

    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Ruta de archivo no encontrada: {csv_path}")

    print(f"Cargando nuevos datos de: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Se han cargado {df.shape[0]} filas y {df.shape[1]} columnas.")
    return df


def save_predictions(df_predictions: pd.DataFrame, output_path: Path) -> None:
    """
    Saves the prediction results to a CSV file.

    Parameters:
        df_predictions (pd.DataFrame): DataFrame containing results.
        output_path (Path): Destination file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_predictions.to_csv(output_path, index=False)
    print(f"Prediccion correctamente guardada en: {output_path}")


def main():
    """
    Main entry point for generating predictions from new customer data.
    This script does NOT retrain the model; it only loads artifacts and scores data.
    
    """

    print("\n------ INICIANDO PREDICCION  -------\n")

    # -------------------------------------------------------------------
    # Define input and output paths
    # -------------------------------------------------------------------
    project_root = Path(__file__).resolve().parent.parent

    INPUT_CSV = project_root / "data" / "new" / "new_customers.csv"
    OUTPUT_CSV = project_root / "data" / "predictions" / "predictions_output.csv"

    try:
        # Load new unseen customer data and prepare for prediction
        df_input = load_new_customer_data(INPUT_CSV)
        df_predictions = predict(df_input)
        # Save the results
        save_predictions(df_predictions, OUTPUT_CSV)

        print("\n------ PREDICCION COMPLETADA CORRECTAMENTE ===\n")

    except Exception as e:
        # Catch-all error logging to prevent silent failures
        print(f"\n❌ ERROR DURANTE LA PREDICCION DEL PIPELINE: {e}\n")


if __name__ == "__main__":
    main()
