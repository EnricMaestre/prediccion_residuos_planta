from __future__ import annotations
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")

COL_MAP = {
    "Fecha": "fecha",
    "Matricula": "matricula",
    "Cantidad": "cantidad_kg",
    "Actividad": "actividad",
    "Planta_destino": "planta_destino",
    "Producto": "producto",
    "Provincia": "provincia",
    "CCAA": "ccaa",
}

def _read_standard(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")

def _read_with_extra(path: Path) -> pd.DataFrame:
    # CSV con 9 campos (por comas en Producto sin comillas). Insertamos 'Extra1' y reconstruimos.
    names9 = ["Fecha","Matricula","Cantidad","Actividad","Planta_destino","Extra1","Producto","Provincia","CCAA"]
    df9 = pd.read_csv(path, encoding="utf-8-sig", engine="python", names=names9, header=0)
    # Reconstruir columna Producto combinando Producto+Extra1 cuando exista
    prod = df9["Producto"].astype(str).str.strip()
    extra = df9["Extra1"].astype(str).str.strip()
    producto_final = prod.where(prod.notna() & (prod != ""), prod).copy()
    # Si hay valores válidos en Extra1, concatenar
    producto_final = producto_final.mask(extra.notna() & (extra != ""), (producto_final + " " + extra).str.strip())
    out = pd.DataFrame({
        "Fecha": df9["Fecha"],
        "Matricula": df9["Matricula"],
        "Cantidad": df9["Cantidad"],
        "Actividad": df9["Actividad"],
        "Planta_destino": df9["Planta_destino"],
        "Producto": producto_final,
        "Provincia": df9["Provincia"],
        "CCAA": df9["CCAA"],
    })
    return out

def load_raw(filename: str = "historico_por_planta.csv") -> pd.DataFrame:
    """
    Carga datos desde CSV de 8 o 9 columnas, corrige Producto cuando hay comas sin comillas,
    normaliza columnas y convierte fechas/cantidades.
    """
    path = RAW_DIR / filename
    try:
        df = _read_standard(path)
        if df.shape[1] != 8:
            # Fallback a lector con columna extra
            df = _read_with_extra(path)
    except Exception:
        df = _read_with_extra(path)

    # Normaliza nombres
    df = df.rename(columns={c: COL_MAP.get(c, c) for c in df.columns})

    # Fechas: numérico Excel o texto dd/mm/aaaa o mezcla
    if "fecha" in df.columns:
        if pd.api.types.is_numeric_dtype(df["fecha"]):
            df["fecha"] = pd.to_datetime(df["fecha"], origin="1899-12-30", unit="D", errors="coerce")
        else:
            # Mezcla: intento numérico y texto, combinando
            num = pd.to_numeric(df["fecha"], errors="coerce")
            d_num = pd.to_datetime(num, origin="1899-12-30", unit="D", errors="coerce")
            d_txt = pd.to_datetime(df["fecha"], dayfirst=True, errors="coerce")
            df["fecha"] = d_num.fillna(d_txt)

    # Cantidad → float robusto
    if "cantidad_kg" in df.columns:
        df["cantidad_kg"] = (
            df["cantidad_kg"].astype(str)
            .str.replace(",", ".", regex=False)
            .str.replace(" ", "", regex=False)
            .str.extract(r"([-+]?\d*\.?\d+)")[0]
            .astype(float)
        )

    df = df.sort_values("fecha").reset_index(drop=True)
    return df

def save_processed(df: pd.DataFrame, name: str = "dataset.parquet") -> str:
    out = PROC_DIR / name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return str(out)
