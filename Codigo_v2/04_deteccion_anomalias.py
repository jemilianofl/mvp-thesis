"""
Módulo 04 (v2): detección no supervisada de anomalías (Isolation Forest, LOF y consenso).

Corrige los problemas de la v1:
  * IF y LOF usan exactamente las mismas variables (config.VARIABLES_DETECTORES).
  * Convención única: 1 = anómalo, 0 = normal, en las tres columnas (la v1 mezclaba -1/1 y 1/0,
    por lo que el consenso nunca se activaba).
  * Los detectores aprenden el comportamiento NORMAL de cada celda en el periodo de
    referencia y después evalúan todas las observaciones (modo novedad). Así una
    observación nueva se evalúa con el mismo criterio sin reentrenar, y la fracción de
    anomalías fuera del periodo de referencia ya no está fijada de antemano en 5 %.
  * La unión con las predicciones se hace por llaves (celda y fecha), no por posición.

Modo incremental (por defecto cuando 03 corrió en incremental): sólo se evalúan las
observaciones nuevas (Datos/v2/series/actualizadas.parquet). Los detectores de cada celda
se ajustan únicamente con su periodo de referencia y con semilla fija, por lo que el
resultado es idéntico al de un recálculo completo; sólo se reajustan las celdas que
recibieron observaciones nuevas.
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

import config
from joblib import Parallel, delayed

# Las celdas son independientes: se reparten entre núcleos (resultado idéntico, semilla fija)
N_PROCESOS = int(os.environ.get("SAT_PROCESOS", max(1, (os.cpu_count() or 2) - 1)))


def _en_paralelo(grupos, variables, marcas=None):
    """detectar_celda para cada (celda, filas) en paralelo; conserva los índices originales."""
    tareas = [delayed(detectar_celda)(d, variables, None if marcas is None else marcas.loc[d.index].values)
              for _, d in grupos]
    return Parallel(n_jobs=N_PROCESOS, batch_size=16)(tareas) if tareas else []


def detectar_celda(d, variables=None, evaluar=None):
    """Ajusta IF y LOF con la referencia de la celda y evalúa sus observaciones.
    `evaluar` (máscara booleana) limita qué filas se evalúan (modo incremental)."""
    variables = variables or config.VARIABLES_DETECTORES
    ref = ((d["FECHA"] >= config.REFERENCIA_INICIO) & (d["FECHA"] <= config.REFERENCIA_FIN)).values
    X = d[variables].astype(float).values
    ok_fit = ~np.isnan(X).any(axis=1)
    ok = ok_fit & (np.ones(len(d), bool) if evaluar is None else np.asarray(evaluar))
    res = pd.DataFrame(index=d.index, data={"SCORE_IF": np.nan, "SCORE_LOF": np.nan,
                                            "ANOM_IF": np.nan, "ANOM_LOF": np.nan, "CONSENSO": np.nan})
    entrenamiento = ref & ok_fit
    if entrenamiento.sum() < config.MIN_OBS_REFERENCIA or not ok.any():
        return res
    esc = StandardScaler().fit(X[entrenamiento])
    Xe = esc.transform(X[ok])
    Xr = esc.transform(X[entrenamiento])

    iforest = IsolationForest(n_estimators=200, contamination=config.CONTAMINACION,
                              random_state=config.SEMILLA).fit(Xr)
    k = int(min(20, entrenamiento.sum() - 1))
    lof = LocalOutlierFactor(n_neighbors=k, contamination=config.CONTAMINACION, novelty=True).fit(Xr)

    idx = d.index[ok]
    # decision_function: negativo = anómalo. Se guarda con signo invertido: mayor = más anómalo
    res.loc[idx, "SCORE_IF"] = -iforest.decision_function(Xe)
    res.loc[idx, "SCORE_LOF"] = -lof.decision_function(Xe)
    res.loc[idx, "ANOM_IF"] = (iforest.predict(Xe) == -1).astype(int)
    res.loc[idx, "ANOM_LOF"] = (lof.predict(Xe) == -1).astype(int)
    res.loc[idx, "CONSENSO"] = (res.loc[idx, "ANOM_IF"] * res.loc[idx, "ANOM_LOF"]).astype(int)
    return res


def resumen(out):
    ev = out.dropna(subset=["CONSENSO"])
    ref = (ev["FECHA"] >= config.REFERENCIA_INICIO) & (ev["FECHA"] <= config.REFERENCIA_FIN)
    print(f"Observaciones evaluadas: {len(ev):,}")
    for col in ["ANOM_IF", "ANOM_LOF", "CONSENSO"]:
        print(f"   {col}: referencia {100 * ev.loc[ref, col].mean():.2f} % | "
              f"monitoreo {100 * ev.loc[~ref, col].mean():.2f} %")


def main(variables=None, sufijo="", completo=False):
    config.asegurar_carpetas()
    serie = pd.read_parquet(os.path.join(config.DIR_SERIES, "serie_observaciones.parquet"))
    serie = serie.sort_values(["ID_POLIGONO", "FECHA"]).reset_index(drop=True)
    ruta = os.path.join(config.DIR_DETECCION, f"detecciones{sufijo}.parquet")
    ruta_act = os.path.join(config.DIR_SERIES, "actualizadas.parquet")

    act = pd.read_parquet(ruta_act) if os.path.exists(ruta_act) else None
    incremental = (not completo and os.path.exists(ruta) and act is not None
                   and (act["MODO"] == "incremental").all())
    if incremental:
        previo = pd.read_parquet(ruta)
        llaves = set(zip(act["ID_POLIGONO"], act["FECHA"]))
        # Filas de la serie que todavía no tienen detección (p. ej. si un día falló 04)
        faltan = serie.merge(previo[["ID_POLIGONO", "FECHA"]], on=["ID_POLIGONO", "FECHA"], how="left", indicator=True)
        llaves |= set(zip(*[faltan.loc[faltan["_merge"] == "left_only", c] for c in ["ID_POLIGONO", "FECHA"]]))
        marca = pd.Series([k in llaves for k in zip(serie["ID_POLIGONO"], serie["FECHA"])], index=serie.index)
        celdas = serie.loc[marca, "ID_POLIGONO"].unique()
        print(f"Modo INCREMENTAL: {int(marca.sum()):,} observaciones nuevas en {len(celdas):,} celdas")
        sub = serie[serie["ID_POLIGONO"].isin(celdas)]
        resultados = _en_paralelo(sub.groupby("ID_POLIGONO"), variables, marca)
        det = pd.concat(resultados).loc[marca[marca].index] if resultados else pd.DataFrame()
        nuevas = pd.concat([serie.loc[det.index, ["ID_POLIGONO", "FECHA", "ES_SELVA"]], det], axis=1)
        # Se conservan las detecciones previas que siguen en la serie y no se reevaluaron
        previo = previo.merge(serie[["ID_POLIGONO", "FECHA"]], on=["ID_POLIGONO", "FECHA"], how="inner")
        previo = previo[[k not in llaves for k in zip(previo["ID_POLIGONO"], previo["FECHA"])]]
        out = pd.concat([previo, nuevas], ignore_index=True).sort_values(["ID_POLIGONO", "FECHA"]).reset_index(drop=True)
    else:
        print("Modo COMPLETO: todas las celdas y observaciones")
        print(f"   {serie['ID_POLIGONO'].nunique():,} celdas en {N_PROCESOS} procesos")
        resultados = _en_paralelo(serie.groupby("ID_POLIGONO"), variables)
        det = pd.concat(resultados).sort_index()
        out = pd.concat([serie[["ID_POLIGONO", "FECHA", "ES_SELVA"]], det], axis=1)
    out.to_parquet(ruta, index=False)
    resumen(out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablacion", choices=["completo", "sin_clima", "espectral"], default="completo",
                    help="Experimento E1 (H1). sin_clima: quita lluvia, temperatura, estrés y usa la anomalía "
                         "de una línea base sin clima. espectral: sólo NDVI, BSI y GCI.")
    ap.add_argument("--completo", action="store_true", help="reevaluar todas las observaciones")
    a = ap.parse_args()
    if a.ablacion == "sin_clima":
        main(["NDVI", "BSI", "GCI", "ANOM_NDVI_SIN_CLIMA", "RADAR_VV", "RADAR_VH"], "_sin_clima", completo=a.completo)
    elif a.ablacion == "espectral":
        main(["NDVI", "BSI", "GCI"], "_espectral", completo=a.completo)
    else:
        main(completo=a.completo)
