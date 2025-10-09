# prediccion_residuos_planta

Sistema de **predicción de residuos (kg)** que entran en una planta de reciclaje. Proyecto modular con EDA, features,
entrenamiento, evaluación y despliegue en Streamlit.

## Estructura
```
prediccion_residuos_planta/
├── data/
│   ├── raw/                # CSV original (sube aquí tu 'historico_por_planta.csv')
│   └── processed/          # Parquet intermedios
├── models/                 # Modelos .joblib
├── notebooks/              # 00_setup, 01_eda, 02_model_training, 03_evaluation
├── reports/figures/        # Gráficos e informes
├── src/                    # Módulo interno (data, features, model, utils)
├── streamlit_app/app.py    # Frontend Streamlit
├── requirements.txt
└── .gitignore
```

## Uso rápido
1) Sube tu CSV a `data/raw/historico_por_planta.csv` (si tiene otro nombre, ajusta `RAW_FILENAME` en los notebooks).
2) Abre `notebooks/00_setup.ipynb` y ejecútalo para generar `data/processed/daily_basic.parquet`.
3) Abre `notebooks/01_eda.ipynb`, `02_model_training.ipynb`, `03_evaluation.ipynb`.
4) Lanza Streamlit local: `streamlit run streamlit_app/app.py`.
