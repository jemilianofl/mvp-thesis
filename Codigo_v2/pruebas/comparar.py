import pandas as pd, numpy as np
import sys
A, B = sys.argv[1] + "/v2", sys.argv[2] + "/v2"
for f, k in [("series/serie_observaciones.parquet", None), ("deteccion/detecciones.parquet", None), ("inferencia/riesgo_observaciones.parquet", None)]:
    a = pd.read_parquet(f"{A}/{f}").sort_values(["ID_POLIGONO","FECHA"]).reset_index(drop=True)
    b = pd.read_parquet(f"{B}/{f}").sort_values(["ID_POLIGONO","FECHA"]).reset_index(drop=True)
    print(f, a.shape, b.shape, "llaves iguales:", a[["ID_POLIGONO","FECHA"]].equals(b[["ID_POLIGONO","FECHA"]]))
    peor = []
    for c in a.columns:
        if c not in b.columns: peor.append((c, "falta en B")); continue
        if a[c].dtype.kind in "fi":
            d = np.nanmax(np.abs(a[c].astype(float).values - b[c].astype(float).values)) if len(a) else 0
            nan_diff = (a[c].isna() != b[c].isna()).sum()
            if d > 1e-6 or nan_diff: peor.append((c, d, nan_diff))
        elif not a[c].astype(str).equals(b[c].astype(str)): peor.append((c, "distinto", (a[c].astype(str) != b[c].astype(str)).sum()))
    print("   diferencias:", peor or "ninguna")
