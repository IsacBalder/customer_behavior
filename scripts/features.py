import pandas as pd
import numpy as np
from pathlib import Path

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate new features from existing variables to improve the predictive power of the model.
    
    args:
        df: Cleaned pandas DataFrame.
    """
    
    # Making a copy of the original DataFrame to avoid modifying it directly
    #Creation of purchase rate per customer (this metric will help to know when a customer makes more purchases based on their tenure, that is, if the customer is frequent)
    df_engineered = df.copy()
    df_engineered['purchase_rate'] = (df_engineered['numberofpurchases'] / df_engineered['customertenureyears'].replace(0, 1) )
    
    # Binning: Recency Segment
    #----- LAST PURCHASE DAYS AGO CLASIFICACION -----
    # creation of a new column who describe the status from the client, if is active on risk or sleeping from the number of day since the last purchase
    bins = [0, 30, 90, df_engineered['lastpurchasedaysago'].max()]
    labels = ['Activo', 'En_Riesgo', 'Dormido']
    df_engineered['recency_segment'] = pd.cut(
    df_engineered['lastpurchasedaysago'],
    bins=bins,
    labels=labels,
    right=True,
    include_lowest=True)
    #Change the values from the activity status to ordinal coding
    recency_mapping = {'Activo': 3,'En_Riesgo': 2,'Dormido': 1,}
    #Build the new column
    df_engineered['recency_segment_encoded'] = (df_engineered['recency_segment'].map(recency_mapping))
    #Drop recency_segment column
    df_engineered = df_engineered.drop(columns=['recency_segment'], errors='ignore')
    # Creation of loyality purchase rate impact metric
    df_engineered['loyalty_purchase_rate_impact'] = (df_engineered['purchase_rate'] * df_engineered['loyaltyprogram'])

    #-----PREFERRED DEVICE CLASSIFICATION-----
    #Classification for devices
    df_engineered['is_mobile'] = np.where(df_engineered['preferreddevice'] == 'mobile', 1, 0)
    df_engineered['is_desktop'] = np.where(df_engineered['preferreddevice'] == 'desktop', 1, 0)
    df_engineered['is_tablet'] = np.where(df_engineered['preferreddevice'] == 'tablet', 1, 0)

    # Creation of a new metric: mobile_income_impact = is_mobile * annualincome
    df_engineered['mobile_income_impact'] = (df_engineered['is_mobile'] * df_engineered['annualincome'])
    df_engineered['desktop_income_impact'] = (df_engineered['is_desktop'] * df_engineered['annualincome'])
    df_engineered['tablet_income_impact'] = (df_engineered['is_tablet'] * df_engineered['annualincome'])
    df_engineered['device_avg_purchases'] = df.groupby('preferreddevice')['numberofpurchases'].transform('mean')
    
    #----CUSTOMER SEGMENT CLASSIFICATION----
    #Classification for regular clients
    df_engineered['is_regular'] = np.where(df_engineered['customersegment'] == 'regular', 1, 0)
    df_engineered['is_vip'] = np.where(df_engineered['customersegment'] == 'vip', 1, 0)
    df_engineered['is_premium'] = np.where(df_engineered['customersegment'] == 'premium', 1, 0)

    # Creation of a new metric: regular_income_impact = is_regular * annualincome
    df_engineered['regular_income_impact'] = (df_engineered['is_regular'] * df_engineered['annualincome'])
    df_engineered['vip_income_impact'] = (df_engineered['is_vip'] * df_engineered['annualincome'])
    df_engineered['premium_income_impact'] = (df_engineered['is_premium'] * df_engineered['annualincome'])
    
    df_engineered['device_avg_purchases'] = df.groupby('customersegment')['numberofpurchases'].transform('mean')
    df_engineered['segment_avg_purchases'] = (df_engineered.groupby('customersegment')['numberofpurchases'].transform('mean'))
    
    #-----REGION CLASSIFICATION------
    #Classification for region
    df_engineered['is_south'] = np.where(df_engineered['region'] == 'south', 1, 0)
    df_engineered['is_east'] = np.where(df_engineered['region'] == 'east', 1, 0)
    df_engineered['is_west'] = np.where(df_engineered['region'] == 'west', 1, 0)
    df_engineered['is_north'] = np.where(df_engineered['region'] == 'north', 1, 0)
    
    # Creation of a new metric: regular_income_impact = is_regular * annualincome
    df_engineered['south_purchase_rate'] = (df_engineered['is_south'] * df_engineered['purchase_rate'])
    df_engineered['east_purchase_rate'] = (df_engineered['is_east'] * df_engineered['purchase_rate'])
    df_engineered['west_purchase_rate'] = (df_engineered['is_west'] * df_engineered['purchase_rate'])
    df_engineered['north_purchase_rate'] = (df_engineered['is_north'] * df_engineered['purchase_rate'])
    
    # Creation of region average purchases metric
    map_average_purchases = df_engineered.groupby('region')['numberofpurchases'].mean()
    df_engineered['region_avg_purchases'] = (df_engineered['region'].map(map_average_purchases))
    
    # ----- REFERAL SOURCE CLASIFICACION -----
    # Low-frequency grouping + dummies + robust interactions
    #Normalize values from referralsource
    df_engineered.loc[:, 'referralsource_clean'] = (
        df_engineered['referralsource']
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(' ', '_', regex=False)
    )

    #Detect and group rare categories (under 1%)
    umbral_percent = 0.01
    freq = df_engineered['referralsource_clean'].value_counts(normalize=True)
    categorias_raras = freq[freq < umbral_percent].index.tolist()

    # Replace the rare ones using the value of "rare" (use of dummies)
    if categorias_raras:
        df_engineered.loc[:, 'referralsource_clean'] = df_engineered['referralsource_clean'].replace(
            categorias_raras, 'rare'
        )
    df_dummies_ref = pd.get_dummies(df_engineered['referralsource_clean'], prefix='ref', dtype=int)

    # Make sure every dummie column expected  exist
    expected_dummy_cols = [
        'ref_organic',
        'ref_paid_ads',
        'ref_email',
        'ref_social',
        'ref_referral',
        'ref_rare'  # placeholder si aparecen categorías agrupadas como 'rare'
    ]

    for col in expected_dummy_cols:
        if col not in df_dummies_ref.columns:
            df_dummies_ref[col] = 0

    # Order columns
    df_dummies_ref = df_dummies_ref[sorted(df_dummies_ref.columns)]

    # Join dummies to the original DataFrame
    df_engineered = pd.concat([df_engineered, df_dummies_ref], axis=1)

    # Create interactions with purchase_rate (garanting all interaction column exist)
    expected_base_cols = ['organic', 'paid_ads', 'email', 'social', 'referral']
    
    for base in expected_base_cols:
        dummy_col = f"ref_{base}"
        interaction_col = f"{base}_purchase_rate"

        # If for any reason the dummy expected doesnt exist, and concatenate df_dummies_ref and df_engenieered doesnt work, must be created
        if dummy_col not in df_engineered.columns:
            df_engineered.loc[:, dummy_col] = 0

        # If the dummy column exist and pirchase rate doesnt, its gonna send an exception during the execution. 
        df_engineered.loc[:, interaction_col] = df_engineered[dummy_col] * df_engineered['purchase_rate']

    # Creation of a new metric who multiply the value from numberofpurchases average and referralsource_clean
    df_engineered.loc[:, 'source_avg_purchases'] = (
        df_engineered.groupby('referralsource_clean')['numberofpurchases']
        .transform('mean')
    )

    #----CATEGORY PRODUCT CLASIFICACION-----
    df_dummies_categoral = pd.get_dummies(df_engineered['productcategory'], prefix='ref', dtype=int)
    df_engineered = pd.concat([df_engineered, df_dummies_categoral], axis=1)
    # Create the Secure Media Encoding column
    df_engineered['category_avg_purchases'] = (df_engineered.groupby('productcategory')['numberofpurchases'].transform('mean'))
    #Get the names of the binary columns you just created
    binary_cols_cat = df_dummies_categoral.columns.tolist()

    # interaction with PURCHASE RATE (behavior)
    rate_interactions_cat = df_engineered[binary_cols_cat].multiply(df_engineered['purchase_rate'], axis=0)
    rate_interactions_cat.columns = [col + '_pr_impact' for col in binary_cols_cat]
    df_engineered = pd.concat([df_engineered, rate_interactions_cat], axis=1)

    # interactions with ANNUAL INCOME (economy)
    income_interactions_cat = df_engineered[binary_cols_cat].multiply(df_engineered['annualincome'], axis=0)
    income_interactions_cat.columns = [col + '_inc_impact' for col in binary_cols_cat]
    df_engineered = pd.concat([df_engineered, income_interactions_cat], axis=1)

    # Deleting modified columns in one-hot
    ColToDrop = ['preferreddevice', 'region','customersegment','productcategory','referralsource', 'referralsource_clean'] # Ejemplo de columnas que decidiste eliminar
    df_engineered = df_engineered.drop(columns=ColToDrop, axis=1)
    
    
    print("✔️ Ingeniería de Características terminada.")
    print(sorted(df_engineered.columns))
    # ---- EXPORT FROM DATASETS TO CSV ----
    project_root = Path(__file__).resolve().parent.parent
    EXPORT_DIR = project_root / 'data' / 'exports'
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    df_engineered.to_csv(EXPORT_DIR / 'customer_data_processed.csv', index=False)

    print(f"📁 CSV exportados correctamente en: {EXPORT_DIR}")

    return df_engineered