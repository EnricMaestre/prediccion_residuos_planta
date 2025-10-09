from __future__ import annotations
import numpy as np, random, time
from contextlib import contextmanager
import pandas as pd

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)

@contextmanager
def timer(name: str):
    t0 = time.time()
    yield
    print(f"[{name}] {time.time() - t0:.2f}s")

def reduce_memory_usage(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes(include=["float", "int"]).columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="float")
        else:
            df[col] = pd.to_numeric(df[col], downcast="integer")
    return df
