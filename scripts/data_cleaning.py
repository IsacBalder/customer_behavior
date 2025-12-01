"""
Module: cleaning_data.py

Contains all core functions dedicated to data cleaning, validation, and
feature engineering. The primary goal is to transform raw data into a clean,
structured format suitable for model training or inference.

Key responsibilities include:
- Handling missing values (imputation strategies).
- Outlier detection and treatment.
- Categorical and numerical transformations (scaling, encoding).
- Ensuring transformation consistency between training and prediction phases.
"""
import pandas as pd
import numpy as np
from pathlib import Path

def clean_data(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    
    Clean the DataFrame by handling missing values and duplicates.
    
    args:
        df_raw: Raw pandas DataFrame.
    """
    # Create a copy of the original DataFrame to avoid modifying it directly
    # Standardize column names
    # Delete duplicates
    df = df_raw.copy()
    df.columns = df.columns.str.strip().str.replace(' ', '_').str.lower()
    df = df.drop_duplicates()
    
    # discover anomalies in 'lastpurchasedaysago' column and design an error percentage
    num_negatives = (df['lastpurchasedaysago'] < 0).sum()
    total_reg = len(df)
    percent_error = (num_negatives / total_reg) * 100
    print(f"Total de registros anómalos: {num_negatives}")
    print(f"Porcentaje de error: {percent_error:.4f}%")
    #Fix of outliers number of purchases
    ColNPurchases= 'numberofpurchases'
    df[ColNPurchases] = np.where(
        df[ColNPurchases] < 0, 
        np.nan, 
        df[ColNPurchases]
    )
    # Iputation with median to the outliers from numberofpurchases
    mNOPurchases = df[ColNPurchases].median()
    df[ColNPurchases]= df[ColNPurchases].fillna(mNOPurchases)
    print(f"La columna '{ColNPurchases}' ha sido imputada con la mediana: {mNOPurchases:.2f}")
    print("✅ Datos limpiados correctamente.")
    
    #Fix of outliers last purchase days ago
    df['lastpurchasedaysago'] = np.where(
        df['lastpurchasedaysago'] < 0, 
        np.nan, 
        df['lastpurchasedaysago']
    )
    
    #imputation with 0 to the outliers from lastpurchasedaysago
    ResetLastPurchase=0
    df['lastpurchasedaysago']=df['lastpurchasedaysago'].fillna(ResetLastPurchase)
    print(f"La columna '{'lastpurchasedaysago'}' ha sido imputada con El valor de: {ResetLastPurchase}")
    #fix of outliers time spent on website and customer tenure years
    df['timespentonwebsite'] = np.where(
        df['timespentonwebsite'] < 0, 
        np.nan, 
        df['timespentonwebsite']
    )
    #imputation with 0 to the outliers from timespentonwebsite
    ResetTSOW=0
    df['timespentonwebsite'] = df['timespentonwebsite'].fillna(ResetTSOW)
    print(f"La columna '{'timespentonwebsite'}' ha sido imputada con El valor de: {ResetTSOW}")

    #fix outliers from customer tenure years
    df['customertenureyears'] = np.where(
        df['customertenureyears'] < 0, 
        np.nan, 
        df['customertenureyears']
    )
    #imputation with 0 to the outliers from customertenureyears
    ResetCTY=0
    df['customertenureyears']=df['customertenureyears'].fillna(ResetCTY)
    print(f"La columna '{'customertenureyears'}' ha sido imputada con El valor de: {ResetCTY}")

    # Standardize categorical variables
    df['productcategory']=df['productcategory'].str.lower().str.strip()
    df['preferreddevice']=df['preferreddevice'].str.lower().str.strip()
    df['region']=df['region'].str.lower().str.strip()
    df['referralsource']=df['referralsource'].str.lower().str.strip()
    df['customersegment']=df['customersegment'].str.lower().str.strip()
    ColToDrop = ['age', 'sessioncount','gender','discountsavailed']
    df = df.drop(columns=ColToDrop, axis=1)

    # ---- EXPORT FROM DATASETS TO CSV ----
    project_root = Path(__file__).resolve().parent.parent 
    EXPORT_DIR = project_root / 'data' / 'exports' 
    EXPORT_DIR.mkdir(parents=True, exist_ok=True) 
    df.to_csv(EXPORT_DIR / 'customer_data_cleaned.csv', index=False)
    return df