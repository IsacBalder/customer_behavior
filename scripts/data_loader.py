"""
Module: data_loader.py

Responsible for handling all aspects of data ingestion from source systems.
This module abstracts the connection logic and ensures the required datasets
(both historical training data and new inference data) are retrieved.

Functions within this module manage:
- Database connections or API calls.
- Initial schema validation at the source.
- Loading data into the standardized Pandas DataFrame format.
"""
import pandas as pd
from pathlib import Path

def load_data(file_name: Path) -> pd.DataFrame:
    """
    Load data from a CSV file into a pandas DataFrame.
    args:
        file_name: Path to the CSV file.   
        
    """
    path_origin = Path(__file__).resolve().parent
    file_path = path_origin / '..' / 'data' / 'raw' / file_name
    # Validation of existence (Error control)
    if not file_path.exists():
        raise FileNotFoundError(f"Error: No se encontró el archivo en la ruta: {file_path}")

    # Data Load
    df = pd.read_csv(file_path)
    
    # Return
    print(f"✅ Datos cargados correctamente desde: {file_path}")
    if not file_path.exists():
        raise FileNotFoundError(f"Error: No se encontró el archivo de datos: {file_path}")
    
    print(f"✅ Archivo cargado exitosamente desde: {file_path}")
    
    # Try to read the file
    df = pd.read_csv(file_path)
    return df