from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import HistGradientBoostingRegressor

MODELS_DIR = Path("models")

@dataclass
class TrainResult:
    model_path: str
    metrics: dict

def _build_pipeline(cat_cols: list[str], num_cols: list[str]):
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    try:
        from lightgbm import LGBMRegressor
        reg = LGBMRegressor(random_state=42, n_estimators=400, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9)
    except Exception:
        reg = HistGradientBoostingRegressor(random_state=42)
    pipe = Pipeline([("pre", pre), ("reg", reg)])
    return pipe

def train_time_series(X: pd.DataFrame, y: pd.Series, cat_cols: list[str], num_cols: list[str], n_splits: int = 5) -> TrainResult:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    preds, reals = [], []
    for train_idx, test_idx in tscv.split(X):
        pipe = _build_pipeline(cat_cols, num_cols)
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        p = pipe.predict(X.iloc[test_idx])
        preds.append(p); reals.append(y.iloc[test_idx].values)

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(reals)
    metrics = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(mean_squared_error(y_true, y_pred, squared=False)),
        "MAPE": float(np.mean(np.abs((y_true - y_pred) / np.maximum(1e-6, y_true)))),
    }
    final_pipe = _build_pipeline(cat_cols, num_cols)
    final_pipe.fit(X, y)
    MODELS_DIR.mkdir(exist_ok=True, parents=True)
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(final_pipe, model_path)
    return TrainResult(model_path=str(model_path), metrics=metrics)

def load_model(path: str):
    return joblib.load(path)

def predict(model, X: pd.DataFrame):
    return model.predict(X)
