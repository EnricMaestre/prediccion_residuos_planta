import streamlit as st
import pandas as pd
from pathlib import Path
import joblib
from datetime import datetime
st.set_page_config(page_title="Predicción de Residuos", page_icon="♻️", layout="wide")
st.title("♻️ Predicción de residuos (kg) en planta")
models_dir = Path("../models")
model_path = models_dir/"best_model.joblib"
if not model_path.exists():
    st.warning("No se ha encontrado un modelo entrenado en `models/best_model.joblib`. Entrena primero con `02_model_training.ipynb`.")
    st.stop()
model = joblib.load(model_path)
st.sidebar.header("Parámetros")
fecha_inicio = st.sidebar.date_input("Fecha inicio", datetime.today().date())
dias = st.sidebar.number_input("Días a predecir", 1, 60, 14)
planta = st.sidebar.text_input("Planta destino (opcional)", "")
producto = st.sidebar.text_input("Producto (opcional)", "")
actividad = st.sidebar.text_input("Actividad (opcional)", "")
provincia = st.sidebar.text_input("Provincia (opcional)", "")
ccaa = st.sidebar.text_input("CCAA (opcional)", "")
future_dates = pd.date_range(pd.to_datetime(fecha_inicio), periods=int(dias), freq="D")
df_future = pd.DataFrame({"fecha": future_dates})
df_future["anio"] = df_future["fecha"].dt.year
df_future["mes"] = df_future["fecha"].dt.month
df_future["dia"] = df_future["fecha"].dt.day
df_future["dow"] = df_future["fecha"].dt.dayofweek
df_future["es_fin_de_semana"] = df_future["dow"] >= 5
df_future["semana_iso"] = df_future["fecha"].dt.isocalendar().week.astype(int)
df_future["trimestre"] = df_future["fecha"].dt.quarter
try:
    import holidays
    years = df_future["fecha"].dt.year.unique().tolist()
    es_holidays = holidays.country_holidays("ES", years=years)
    df_future["es_festivo_nacional"] = df_future["fecha"].dt.date.map(lambda x: x in es_holidays)
except Exception:
    df_future["es_festivo_nacional"] = False
for col, val in [("planta_destino", planta or None), ("producto", producto or None),
                 ("actividad", actividad or None), ("provincia", provincia or None), ("ccaa", ccaa or None)]:
    df_future[col] = val
cat_cols = ["planta_destino","producto","actividad","provincia","ccaa","anio","mes","dia","dow","semana_iso","trimestre","es_fin_de_semana","es_festivo_nacional"]
num_cols = []
X = df_future[cat_cols + num_cols].copy()
y_pred = model.predict(X)
df_future["pred_kg"] = y_pred
st.subheader("Predicciones")
st.dataframe(df_future[["fecha","pred_kg","es_fin_de_semana","es_festivo_nacional","dow","mes","trimestre","planta_destino","producto","actividad","provincia","ccaa"]])
st.line_chart(df_future.set_index("fecha")["pred_kg"])
st.download_button("Descargar predicciones CSV", df_future.to_csv(index=False).encode("utf-8"), "predicciones_residuos.csv", "text/csv")
