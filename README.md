# Análisis y predicción de comportamiento del cliente.

## Descripción del Proyecto

Pipeline de Machine Learning end-to-end para analizar el comportamiento de clientes en una plataforma de e-commerce y predecir la probabilidad de compra. El proyecto incluye limpieza de datos, ingeniería de características avanzada, modelado predictivo y visualizaciones interactivas.

**Dataset:** 500,000 registros de clientes con 17 variables originales  
**Modelo:** Logistic Regression con feature engineering extensivo  
**Métricas:** Accuracy, Precision, Recall, F1-Score


## Objetivos del Proyecto

### Preguntas de Negocio
- ¿Qué factores influyen más en que una compra sea exitosa?
- ¿Cómo varía el comportamiento de compra según segmento de cliente?
- ¿Qué fuente de referencia genera más compras?
- ¿Qué categorías de producto tienen mejor desempeño en cuanto a compras?
- ¿Cómo influye el dispositivo preferido en las compras?

### Solución Técnica
Pipeline automatizado que transforma datos crudos en predicciones accionables, con dashboards interactivos para análisis de negocio y evaluación de modelo.

## Arquitectura del Pipeline

```
┌─────────────────┐
│   Raw Data      │
│  (500K rows)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Data Cleaning   │  ← Manejo de valores negativos, duplicados
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Feature Eng.    │  ← +60 características generadas
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Model Training  │  ← Logistic Regression + StandardScaler
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Evaluation    │  ← Métricas + SHAP explainability
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Predictions    │  ← Scoring de nuevos clientes
└─────────────────┘
```

## Dashboards

### 1. Dashboard de Ventas (Power BI)

**Características principales:**
- **3 vistas interactivas:** Overview, Ingresos, Compras
- **Métricas clave:** 500K clientes únicos, 6M compras anuales, $42.5M ingresos totales
- **Análisis por:** Región, segmento, dispositivo, categoría de producto, fuente de referencia

#### Vista: Overview
- Distribución de satisfacción del cliente por región
- Recuento de ingresos por tipo de cliente
- Días desde última compra por categoría
- Cantidad de compras por fuente de referencia

#### Vista: Compras
- Status de compra vs clientes sin compra por segmento
- Promedio de satisfacción, cantidad vendida y tipo de producto
- Ingresos anuales por cantidad vendida y dispositivo
- Compras por fuente de referencia

#### Vista: Ingresos
- Ingresos anuales por región y tipo de cliente
- Ingresos por cantidad vendida y tipo de producto
- Ingresos anuales por fuente de referencia
- Desglose por segmento: Premium ($20M), VIP ($12.6M), Regular ($9.6M)

### 2. Dashboard de Evaluación del Modelo

**Visualizaciones generadas:**
- **Confusion Matrix:** Evaluación de predicciones correctas/incorrectas
- **ROC Curve + AUC:** Capacidad de discriminación del modelo
- **Precision-Recall Curve:** Balance entre precisión y cobertura
- **Feature Importance:** Top 20 variables más influyentes
- **SHAP Summary Plot:** Explicabilidad de predicciones individuales


## Estructura del Proyecto

```
CUSTOMER_BEHAVIOR/
│
├── data/
│   ├── raw/                          # Dataset original (500K registros)
│   │   └── customerData_500k.csv
│   ├── exports/                      # Datos procesados
│   │   ├── customer_data_cleaned.csv
│   │   └── customer_data_processed.csv
│   ├── new/                          # Nuevos datos para predicción
│   │   └── new_customers.csv
│   ├── predictions/                  # Resultados de predicciones
│   │   └── predictions_output.csv
│   └── dashboards/                   # Archivos de Power BI
│       ├── analityc_model.pbix
│       └── model_dashboard.py
│
├── scripts/                          # Módulos del pipeline
│   ├── data_loader.py               # Carga de datos
│   ├── data_cleaning.py             # Limpieza y validación
│   ├── features.py                  # Feature engineering
│   ├── model_trainer.py             # Entrenamiento y scaling
│   ├── model_evaluator.py           # Evaluación de métricas
│   ├── predict.py                   # Motor de predicción
│   ├── predict_new_data.py          # Script de scoring
│   └── train_pipeline.py            # Orquestador principal
│
├── models/                           # Modelos entrenados
│   └── final_model.pkl
│
├── artifacts/                        # Artefactos del pipeline
│   ├── scaler.pkl                   # StandardScaler
│   ├── model_features.pkl           # Lista de features
│   ├── X_train.pkl, X_test.pkl      # Splits de datos
│   └── y_train.pkl, y_test.pkl
│
├── notebooks/                        # Jupyter notebooks (exploración)
│
├── docs/                            # Documentación adicional
│   └── images/                      # Screenshots de dashboards
│
├── README.md                        # Este archivo
├── requirements.txt                 # Dependencias del proyecto
└── .gitignore
```

---

## Tecnologías Utilizadas

### Lenguajes y Frameworks
- **Python 3.8+**: Lenguaje principal
- **Pandas**: Manipulación de datos
- **NumPy**: Operaciones numéricas
- **Scikit-learn**: Modelado ML y métricas
- **Matplotlib/Seaborn**: Visualizaciones estáticas
- **SHAP**: Explicabilidad del modelo
- **Joblib**: Serialización de modelos

### Herramientas de BI
- **Power BI**: Dashboards interactivos de negocio

### Desarrollo
- **Jupyter Notebook**: Análisis exploratorio
- **VS Code**: IDE principal

## Instalación y Configuración

### Prerrequisitos
```bash
Python 3.8 o superior
```


### 1. Crear entorno virtual
```bash
python -m venv venv

# Activar el entorno (Windows)
venv\Scripts\activate

# Activar el entorno (Mac/Linux)
source venv/bin/activate
```

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3. Verificar estructura de datos
Asegúrate de tener el archivo `customerData_500k.csv` en `data/raw/`


## Uso del Pipeline

### Entrenamiento Completo del Pipeline

Ejecuta el pipeline completo (carga → limpieza → feature engineering → entrenamiento → evaluación):

```bash
python scripts/train_pipeline.py
```

**Salidas generadas:**
- `data/exports/customer_data_cleaned.csv` - Datos limpios
- `data/exports/customer_data_processed.csv` - Datos con features
- `models/final_model.pkl` - Modelo entrenado
- `artifacts/scaler.pkl` - Escalador ajustado
- `artifacts/model_features.pkl` - Lista de features del modelo
- `artifacts/X_train.pkl`, `X_test.pkl`, `y_train.pkl`, `y_test.pkl` - Splits

### Predicción con Nuevos Datos

Para predecir sobre nuevos clientes:

```bash
python scripts/predict_new_data.py
```

**Entrada:** `data/new/new_customers.csv`  
**Salida:** `data/predictions/predictions_output.csv`

### Dashboard de Evaluación del Modelo

Para generar visualizaciones de rendimiento:

```bash
python data/dashboards/model_dashboard.py
```

**Genera automáticamente:**
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Feature Importance
- SHAP Summary Plot


## Feature Engineering

El pipeline genera **más de 60 características** a partir de las 17 variables originales:

### Variables Originales
- `Age`, `Gender`, `AnnualIncome`, `NumberOfPurchases`
- `TimeSpentOnWebsite`, `CustomerTenureYears`, `LastPurchaseDaysAgo`
- `ProductCategory`, `PreferredDevice`, `Region`, `ReferralSource`
- `CustomerSegment`, `LoyaltyProgram`, `DiscountsAvailed`
- `SessionCount`, `CustomerSatisfaction`, `PurchaseStatus` (target)

### Características Creadas

#### 1. Métricas de Comportamiento
- `purchase_rate`: Compras por año de antigüedad
- `loyalty_purchase_rate_impact`: Interacción lealtad × tasa de compra

#### 2. Segmentación de Recencia
- `recency_segment_encoded`: Clasificación de clientes (Activo=3, En Riesgo=2, Dormido=1)
  - Activo: < 30 días desde última compra
  - En Riesgo: 30-90 días
  - Dormido: > 90 días

#### 3. Encoding de Dispositivos + Interacciones
- One-hot encoding: `is_mobile`, `is_desktop`, `is_tablet`
- Interacciones con ingreso: `mobile_income_impact`, `desktop_income_impact`, `tablet_income_impact`
- Promedio de compras por dispositivo: `device_avg_purchases`

#### 4. Encoding de Segmentos + Interacciones
- One-hot encoding: `is_regular`, `is_vip`, `is_premium`
- Interacciones con ingreso: `regular_income_impact`, `vip_income_impact`, `premium_income_impact`
- Promedio de compras por segmento: `segment_avg_purchases`

#### 5. Encoding de Regiones + Interacciones
- One-hot encoding: `is_south`, `is_east`, `is_west`, `is_north`
- Interacciones con tasa de compra: `south_purchase_rate`, `east_purchase_rate`, etc.
- Promedio de compras por región: `region_avg_purchases`

#### 6. Encoding de Fuentes de Referencia + Interacciones
- One-hot encoding: `ref_organic`, `ref_paid_ads`, `ref_email`, `ref_social`, `ref_referral`
- Agrupación de categorías raras (< 1% frecuencia) → `ref_rare`
- Interacciones con tasa de compra: `organic_purchase_rate`, `paid_ads_purchase_rate`, etc.
- Promedio de compras por fuente: `source_avg_purchases`

#### 7. Encoding de Categorías de Producto + Interacciones
- One-hot encoding para cada categoría
- Interacciones con tasa de compra: `[categoria]_pr_impact`
- Interacciones con ingreso anual: `[categoria]_inc_impact`
- Promedio de compras por categoría: `category_avg_purchases`

### Estrategia de Transformación
- **Variables numéricas:** Escaladas con `StandardScaler`
- **Variables categóricas:** One-hot encoding + interacciones
- **Variables binarias:** También escaladas (0/1 → valores normalizados)

---

## Resultados del Modelo

### Métricas de Rendimiento

```
Accuracy:    [0.9169]%
Precision:   [0.8665]%
Recall:      [0.9472]%
F1-Score:    [0.9050]
AUC (ROC):   [0.9774]
```

### Variables Más Importantes

Según el análisis de coeficientes y SHAP values, las características con mayor poder predictivo son:

1. **Comportamiento de compra:**
   - `purchase_rate` - Frecuencia histórica de compras
   - `loyalty_purchase_rate_impact` - Efecto del programa de lealtad
   - `numberofpurchases` - Total de compras realizadas

2. **Segmentación de cliente:**
   - `is_premium`, `is_vip` - Tipo de cliente
   - `segment_avg_purchases` - Comportamiento promedio del segmento

3. **Recencia:**
   - `recency_segment_encoded` - Qué tan activo está el cliente
   - `lastpurchasedaysago` - Días desde última compra

4. **Factores económicos:**
   - `annualincome` - Poder adquisitivo
   - Interacciones: `mobile_income_impact`, `premium_income_impact`

### Insights de Negocio

**Del Dashboard de Ventas:**
- Los clientes **Premium** generan el 47% de los ingresos totales ($20M)
- La fuente de referencia **Organic** es la más efectiva con $17.7M en ingresos
- El dispositivo **Desktop** es preferido por clientes de mayores ingresos
- La región **South** concentra el mayor volumen de compras (2M+)

**Del Modelo Predictivo:**
- El programa de lealtad aumenta significativamente la probabilidad de compra
- Clientes con alta `purchase_rate` son los más valiosos
- La categoría de producto influye más que el dispositivo utilizado
- Clientes "Dormidos" (>90 días sin compra) tienen baja conversión

---

## Flujo de Trabajo de Datos

### 1. Limpieza de Datos (`data_cleaning.py`)

**Problemas identificados y soluciones:**

| Problema | Columna | Solución Aplicada |
|----------|---------|-------------------|
| Valores negativos | `NumberOfPurchases` | Reemplazo con mediana |
| Valores negativos | `LastPurchaseDaysAgo` | Imputación con 0 |
| Valores negativos | `TimeSpentOnWebsite` | Imputación con 0 |
| Valores negativos | `CustomerTenureYears` | Imputación con 0 |
| Duplicados | Todas | Eliminación |
| Inconsistencias | Variables categóricas | Normalización (lowercase, strip) |

**Columnas eliminadas:**
- `Age`, `Gender`, `SessionCount`, `DiscountsAvailed` (baja correlación con target)

### 2. Ingeniería de Características (`features.py`)

**Proceso:**
1. Cálculo de métricas derivadas (ej. `purchase_rate`)
2. Binning y segmentación (ej. `recency_segment`)
3. One-hot encoding de categóricas
4. Creación de interacciones multiplicativas
5. Agregaciones por grupo (promedios por región, segmento, etc.)

**Output:** DataFrame con ~70 columnas listo para modelado

### 3. Entrenamiento (`model_trainer.py`)

**Proceso:**
1. Split estratificado: 80% train / 20% test
2. Ajuste de `StandardScaler` con datos de entrenamiento
3. Transformación de todas las columnas numéricas (incluyendo binarias)
4. Entrenamiento de `LogisticRegression` con `class_weight='balanced'`
5. Guardado de artefactos: modelo, scaler, lista de features

### 4. Evaluación (`model_evaluator.py`)

**Métricas calculadas:**
- Classification Report completo (precision, recall, f1-score por clase)
- Confusion Matrix
- Accuracy global

### 5. Predicción (`predict.py`, `predict_new_data.py`)

**Proceso:**
1. Carga de artefactos (modelo, scaler, features)
2. Aplicación de feature engineering a nuevos datos
3. Re-indexación para asegurar mismo orden de columnas
4. Escalado con el scaler entrenado
5. Generación de predicciones (0: No compra, 1: Compra)


## Contribuciones

Este es un proyecto personal con fines educativos y de portafolio. Si tienes sugerencias o encuentras algún error, no dudes en dejar tu comentario a mi correo electronico perosnal: isa.balderas1017@gmail.com.


## Autor

**[Balderas Sanchez Isac Alejandro]**
- LinkedIn: [Isac Alejandro Balderas Sanchez](https://www.linkedin.com/in/balderas-sanchez-isac-alejandro-a8a978373/)
- GitHub: [IsacBalder](https://github.com/IsacBalder)
- Email: isac.balderas1017@gmail.com


**Si este proyecto te fue útil, considera darle una estrella en GitHub!**