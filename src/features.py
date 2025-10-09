from __future__ import annotations
import pandas as pd
import numpy as np
import holidays

CCAA_TO_CODE = {
    "Andalucía": "AN", "Aragón": "AR", "Asturias": "AS", "Illes Balears": "IB", "Baleares": "IB",
    "Canarias": "CN", "Cantabria": "CB", "Castilla y León": "CL", "Castilla-La Mancha": "CM",
    "Cataluña": "CT", "Catalunya": "CT", "Comunitat Valenciana": "VC", "Valenciana": "VC",
    "Extremadura": "EX", "Galicia": "GA", "La Rioja": "RI", "Madrid": "MD", "Murcia": "MC",
    "Navarra": "NC", "País Vasco": "PV", "Euskadi": "PV", "Ceuta": "CE", "Melilla": "ML"
}

def add_calendar_features(df: pd.DataFrame, date_col: str = "fecha") -> pd.DataFrame:
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d["anio"] = d[date_col].dt.year
    d["mes"] = d[date_col].dt.month
    d["dia"] = d[date_col].dt.day
    d["dow"] = d[date_col].dt.dayofweek  # 0=Lunes ... 6=Domingo
    d["es_fin_de_semana"] = d["dow"] >= 5
    d["semana_iso"] = d[date_col].dt.isocalendar().week.astype("Int64")
    d["trimestre"] = d[date_col].dt.quarter
    return d

def add_holiday_flag_spain(df: pd.DataFrame, date_col: str = "fecha") -> pd.DataFrame:
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    years = d[date_col].dt.year.dropna().unique().tolist()
    es_holidays = holidays.country_holidays("ES", years=years)
    d["es_festivo_nacional"] = d[date_col].dt.date.map(lambda x: (x in es_holidays) if pd.notna(x) else False)
    return d

def add_holiday_flag_ccaa(df: pd.DataFrame, date_col: str = "fecha", ccaa_col: str = "ccaa") -> pd.DataFrame:
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d["es_festivo_ccaa"] = False
    if ccaa_col not in d.columns:
        return d

    years = d[date_col].dt.year.dropna().unique().tolist()
    calendars = {}
    for name, code in CCAA_TO_CODE.items():
        try:
            calendars[code] = holidays.country_holidays("ES", subdiv=f"ES-{code}", years=years)
        except Exception:
            pass

    def is_holiday_row(row):
        x = row[date_col]
        ccaa_name = row[ccaa_col]
        if pd.isna(x) or pd.isna(ccaa_name):
            return False
        code = CCAA_TO_CODE.get(str(ccaa_name))
        if code and code in calendars:
            return x.date() in calendars[code]
        return False

    d["es_festivo_ccaa"] = d.apply(is_holiday_row, axis=1)
    return d

def add_bridge_days(df: pd.DataFrame, date_col: str = "fecha") -> pd.DataFrame:
    d = df.copy().sort_values(date_col)
    fest = d["es_festivo_nacional"].fillna(False).astype(bool).values
    fin_sem = d["dow"].fillna(0).astype(int).values >= 5
    bridge = np.zeros(len(d), dtype=bool)
    for i in range(len(d)):
        prev_fest = fest[i-1] if i-1 >= 0 else False
        next_fest = fest[i+1] if i+1 < len(d) else False
        prev_weekend = fin_sem[i-1] if i-1 >= 0 else False
        next_weekend = fin_sem[i+1] if i+1 < len(d) else False
        if not fest[i] and not fin_sem[i]:
            if (prev_fest and next_weekend) or (prev_weekend and next_fest):
                bridge[i] = True
    d["es_puente"] = bridge
    return d

def aggregate_daily(df: pd.DataFrame, date_col: str = "fecha", target_col: str = "cantidad_kg", group_cols=None) -> pd.DataFrame:
    group_cols = group_cols or []
    g = df.groupby(group_cols + [pd.Grouper(key=date_col, freq="D")], dropna=False)[target_col].sum()
    out = g.reset_index().rename(columns={target_col: "target_kg"})
    return out

def create_lag_roll_features(df: pd.DataFrame, date_col: str = "fecha", group_cols=None, target_col: str = "target_kg",
                             lags=(1,7,14), rolls=(7,14,28)) -> pd.DataFrame:
    group_cols = group_cols or []
    d = df.sort_values(group_cols + [date_col]).copy()
    for l in lags:
        d[f"lag_{l}"] = d.groupby(group_cols, dropna=False)[target_col].shift(l)
    for w in rolls:
        d[f"roll_mean_{w}"] = d.groupby(group_cols, dropna=False)[target_col].shift(1).rolling(w).mean()
        d[f"roll_sum_{w}"]  = d.groupby(group_cols, dropna=False)[target_col].shift(1).rolling(w).sum()
    return d
