"""
Módulo 06 (v2): probabilidad por observación y estado diario de cada celda.

Corrige los problemas de la v1:
  * No se inventan datos: se eliminó el relleno con np.random.uniform.
  * Se usa el escalador guardado en el entrenamiento (la v1 reajustaba uno nuevo).
  * La regla de "calibración por NDVI" es opcional (config.APLICAR_REGLA_NDVI) y por
    defecto está desactivada; la probabilidad cruda de la red siempre se conserva.

Resultados diarios: los satélites no observan cada celda todos los días. El estado
de un día es el de la observación más reciente; se reporta su edad en días y, si
supera config.EDAD_MAX_DIAS, la celda queda como SIN_OBS_RECIENTE en lugar de
mostrar un dato viejo como si fuera actual. El clima del día sí es diario.

Modo incremental (por defecto en la rutina diaria): con el mismo modelo, la probabilidad
de una observación sólo depende de sus VENTANA_LSTM observaciones previas y el suavizado
sólo del valor suavizado anterior. Por eso basta calcular las observaciones nuevas
(desde la primera observación actualizada de cada celda) y continuar el suavizado desde
lo ya guardado. Si el modelo cambió (reentrenamiento) se recalcula todo.

Uso:
  python 06_inferencia_diaria.py               # incremental si se puede
  python 06_inferencia_diaria.py --completo    # recalcula todas las probabilidades
"""
import os

import joblib
import numpy as np
import pandas as pd

import config


def regla_ndvi(ndvi, p):
    """Regla de la versión 1, conservada sólo para el experimento E4."""
    cond = [ndvi < 0.12, ndvi >= 0.28, (ndvi >= 0.20) & (ndvi < 0.28), (ndvi >= 0.12) & (ndvi < 0.20)]
    elec = [0.0, np.clip(p * 0.2, 5, 20), np.clip(p * 0.5, 25, 45), np.clip(p, 55, 100)]
    return np.select(cond, elec, default=p)


def nivel(p):
    return np.where(p > config.UMBRAL_CRITICO, "CRITICO", np.where(p > config.UMBRAL_ALERTA, "ALERTA", "ESTABLE"))


RUTA_RIESGO = os.path.join(config.DIR_INFERENCIA, "riesgo_observaciones.parquet")
RUTA_MODELO = os.path.join(config.DIR_MODELO, "modelo_lstm.keras")


def _entradas():
    serie = pd.read_parquet(os.path.join(config.DIR_SERIES, "serie_observaciones.parquet"))
    det = pd.read_parquet(os.path.join(config.DIR_DETECCION, "detecciones.parquet"))
    df = serie.merge(det.drop(columns=["ES_SELVA"]), on=["ID_POLIGONO", "FECHA"], how="left")
    df = df.dropna(subset=config.VARIABLES).sort_values(["ID_POLIGONO", "FECHA"]).reset_index(drop=True)
    df["CONSENSO"] = df["CONSENSO"].fillna(0)  # sólo para construir ventanas; no se usa como entrada
    return df


def _calificar(df, p_lstm, previo_suav=None):
    """Probabilidad cruda, suavizada (continuando desde `previo_suav` por celda) y nivel."""
    df = df.copy()
    df["PROB_LSTM"] = p_lstm
    a = config.ALFA_SUAVIZADO
    suav = np.empty(len(df))
    arr = np.asarray(p_lstm, dtype=float)
    previo_suav = previo_suav or {}
    for cel, idx in df.groupby("ID_POLIGONO", sort=False).indices.items():
        s = previo_suav.get(cel, np.nan)
        for i in idx:                    # equivalente a ewm(alpha=a, adjust=False)
            x = arr[i]
            s = x if np.isnan(s) else a * x + (1 - a) * s
            suav[i] = s
    df["PROB_SUAVIZADA"] = suav
    df["PROBABILIDAD_COLAPSO"] = (regla_ndvi(df["NDVI"].values, df["PROB_SUAVIZADA"].values)
                                  if config.APLICAR_REGLA_NDVI else df["PROB_SUAVIZADA"])
    df["NIVEL_RIESGO"] = nivel(df["PROBABILIDAD_COLAPSO"].values)
    return df


def probabilidades(completo=False):
    import tensorflow as tf
    import importlib
    lstm = importlib.import_module("05_lstm")
    df = _entradas()
    escalador = joblib.load(os.path.join(config.DIR_MODELO, "escalador.joblib"))
    modelo = tf.keras.models.load_model(RUTA_MODELO, compile=False)
    w = config.VENTANA_LSTM

    ruta_act = os.path.join(config.DIR_SERIES, "actualizadas.parquet")
    huella_modelo = os.path.getmtime(RUTA_MODELO)
    estado = {}
    ruta_estado = os.path.join(config.DIR_V2, "estado_ingesta.json")
    if os.path.exists(ruta_estado):
        import json
        with open(ruta_estado, encoding="utf-8") as fh:
            estado = json.load(fh)
    act = pd.read_parquet(ruta_act) if os.path.exists(ruta_act) else None
    incremental = (not completo and os.path.exists(RUTA_RIESGO) and act is not None
                   and (act["MODO"] == "incremental").all()
                   and estado.get("inferencia", {}).get("modelo") == huella_modelo)

    if not incremental:
        print("   Modo COMPLETO: todas las observaciones")
        X, _, meta = lstm.ventanas(df, escalador)
        p = np.full(len(df), np.nan)
        p[meta] = modelo.predict(X, verbose=0, batch_size=2048).ravel() * 100
        return _calificar(df, p), huella_modelo

    previo = pd.read_parquet(RUTA_RIESGO)
    llaves = act[["ID_POLIGONO", "FECHA"]]
    faltan = df.merge(previo[["ID_POLIGONO", "FECHA"]], on=["ID_POLIGONO", "FECHA"], how="left", indicator=True)
    llaves = pd.concat([llaves, faltan.loc[faltan["_merge"] == "left_only", ["ID_POLIGONO", "FECHA"]]])
    # Primera fecha a recalcular en cada celda; de ahí en adelante se recalcula todo (son pocas filas)
    desde = llaves.groupby("ID_POLIGONO")["FECHA"].min()
    df["_DESDE"] = df["ID_POLIGONO"].map(desde)
    objetivo = df["_DESDE"].notna() & (df["FECHA"] >= df["_DESDE"])
    print(f"   Modo INCREMENTAL: {int(objetivo.sum()):,} observaciones en {df.loc[objetivo, 'ID_POLIGONO'].nunique():,} celdas")
    if not objetivo.any():
        return previo, huella_modelo
    # Contexto: las w-1 observaciones previas de cada celda para armar ventanas idénticas al modo completo
    pos = df.groupby("ID_POLIGONO").cumcount()
    primera_pos = pos[objetivo].groupby(df.loc[objetivo, "ID_POLIGONO"]).min()
    contexto = df["ID_POLIGONO"].map(primera_pos)
    usar = contexto.notna() & (pos >= contexto - (w - 1))
    sub = df[usar].drop(columns="_DESDE").reset_index(drop=True)
    obj_sub = objetivo[usar].values
    X, _, meta = lstm.ventanas(sub, escalador)
    sel = obj_sub[meta]
    p = np.full(len(sub), np.nan)
    p[meta[sel]] = modelo.predict(X[sel], verbose=0, batch_size=2048).ravel() * 100
    nuevas = sub[obj_sub].reset_index(drop=True)
    p = p[obj_sub]
    # Valor suavizado previo: última fila guardada antes de la primera fecha recalculada
    prev = previo.merge(desde.rename("_DESDE"), on="ID_POLIGONO", how="inner")
    prev = prev[prev["FECHA"] < prev["_DESDE"]].sort_values("FECHA").groupby("ID_POLIGONO")["PROB_SUAVIZADA"].last()
    nuevas = _calificar(nuevas, p, prev.to_dict())
    previo = previo.merge(desde.rename("_DESDE"), on="ID_POLIGONO", how="left")
    conservar = previo[previo["_DESDE"].isna() | (previo["FECHA"] < previo["_DESDE"])].drop(columns="_DESDE")
    conservar = conservar.merge(df[["ID_POLIGONO", "FECHA"]], on=["ID_POLIGONO", "FECHA"], how="inner")
    obs = pd.concat([conservar, nuevas[[c for c in conservar.columns if c in nuevas.columns]]], ignore_index=True)
    return obs.sort_values(["ID_POLIGONO", "FECHA"]).reset_index(drop=True), huella_modelo


def estado_diario(obs, dias):
    """Una fila por celda y día: última observación conocida + clima del día."""
    fin = pd.Timestamp(config.FECHA_FIN)
    ini = fin - pd.Timedelta(days=dias - 1) if dias > 0 else pd.Timestamp(config.FECHA_INICIO)
    fechas = pd.date_range(ini, fin, freq="D")
    celdas = obs["ID_POLIGONO"].unique()
    base = pd.DataFrame({"ID_POLIGONO": np.repeat(celdas, len(fechas)), "FECHA": np.tile(fechas, len(celdas))})
    cols = ["ID_POLIGONO", "FECHA", "PROBABILIDAD_COLAPSO", "NIVEL_RIESGO", "PROB_LSTM", "ANOM_IF", "ANOM_LOF",
            "CONSENSO", "SENSORES"] + config.VARIABLES
    o = obs[[c for c in cols if c in obs.columns]].rename(columns={"FECHA": "FECHA_ULTIMA_OBS"})
    base = base.sort_values("FECHA")
    o = o.sort_values("FECHA_ULTIMA_OBS")
    est = pd.merge_asof(base, o, left_on="FECHA", right_on="FECHA_ULTIMA_OBS", by="ID_POLIGONO", direction="backward")
    est["EDAD_OBS_DIAS"] = (est["FECHA"] - est["FECHA_ULTIMA_OBS"]).dt.days
    viejo = est["EDAD_OBS_DIAS"].isna() | (est["EDAD_OBS_DIAS"] > config.EDAD_MAX_DIAS)
    est.loc[viejo, "NIVEL_RIESGO"] = "SIN_OBS_RECIENTE"
    # Clima del día (dato diario real) desde la estación asignada
    asign = pd.read_parquet(os.path.join(config.DIR_SERIES, "celda_estacion.parquet"))
    clima = pd.read_parquet(os.path.join(config.DIR_SERIES, "clima_agregado.parquet"),
                            columns=["ESTACION_REF", "FECHA", "PRECIP_DIA", "TMAX_DIA"])
    est = est.merge(asign[["ID_POLIGONO", "ESTACION_REF"]], on="ID_POLIGONO", how="left")
    est = est.merge(clima, on=["ESTACION_REF", "FECHA"], how="left")
    return est.sort_values(["ID_POLIGONO", "FECHA"]).reset_index(drop=True)


COLUMNAS_APP = (["ID_POLIGONO", "FECHA", "PROBABILIDAD_COLAPSO", "NIVEL_RIESGO", "PROB_LSTM", "ANOM_IF",
                 "ANOM_LOF", "CONSENSO", "SENSORES", "NDVI_ESPERADO", "RADAR_IMPUTADO", "ES_SELVA"]
                + config.VARIABLES)


def escribir_historial_app(obs):
    """Historial completo por observación para la app (todas las fechas desde FECHA_INICIO).

    Se guarda compacto (float32 y categorías) porque con el histórico desde 1984 son
    millones de filas; el backend calcula el estado de cualquier día a partir de aquí.
    """
    app = obs[[c for c in COLUMNAS_APP if c in obs.columns]].copy()
    for c in app.columns:
        if c not in ("ID_POLIGONO", "FECHA", "NIVEL_RIESGO", "SENSORES") and app[c].dtype.kind == "f":
            app[c] = app[c].astype("float32")
    for c in ("ID_POLIGONO", "NIVEL_RIESGO", "SENSORES"):
        if c in app.columns:
            app[c] = app[c].astype("category")
    app = app.sort_values(["ID_POLIGONO", "FECHA"])
    os.makedirs(os.path.dirname(config.RUTA_APP_OBS), exist_ok=True)
    app.to_parquet(config.RUTA_APP_OBS, index=False)
    print(f"   Historial para la app: {len(app):,} observaciones, "
          f"{app['FECHA'].min():%Y-%m-%d} a {app['FECHA'].max():%Y-%m-%d}")


def main(dias, completo=False):
    config.asegurar_carpetas()
    print("1/3 Probabilidad por observación...")
    obs, huella_modelo = probabilidades(completo)
    obs.to_parquet(RUTA_RIESGO, index=False)
    escribir_historial_app(obs)
    import json
    ruta_estado = os.path.join(config.DIR_V2, "estado_ingesta.json")
    estado = {}
    if os.path.exists(ruta_estado):
        with open(ruta_estado, encoding="utf-8") as fh:
            estado = json.load(fh)
    estado["inferencia"] = {"modelo": huella_modelo, "ultima_fecha": obs["FECHA"].max().strftime("%Y-%m-%d"),
                            "filas": len(obs)}
    with open(ruta_estado, "w", encoding="utf-8") as fh:
        json.dump(estado, fh, indent=2, ensure_ascii=False)
    print("2/3 Estado diario...")
    est = estado_diario(obs, dias)
    est.to_parquet(os.path.join(config.DIR_INFERENCIA, "estado_diario.parquet"), index=False)
    actual = est[est["FECHA"] == est["FECHA"].max()]
    actual.to_parquet(os.path.join(config.DIR_INFERENCIA, "estado_actual.parquet"), index=False)
    print("3/3 Archivo para la aplicación web...")
    app = est.rename(columns={"FECHA": "FECHA_DIA"}).copy()
    app["FECHA_DIA"] = app["FECHA_DIA"].dt.strftime("%Y-%m-%d")
    app["FECHA_ULTIMA_OBS"] = app["FECHA_ULTIMA_OBS"].dt.strftime("%Y-%m-%d")
    app["PROBABILIDAD_COLAPSO"] = app["PROBABILIDAD_COLAPSO"].where(app["NIVEL_RIESGO"] != "SIN_OBS_RECIENTE")
    app.to_csv(config.RUTA_CSV_APP, index=False)
    print(f"   Último día: {actual['FECHA'].max():%Y-%m-%d}")
    print(actual["NIVEL_RIESGO"].value_counts().to_string())
    print(f"   Mediana de la edad del dato: {actual['EDAD_OBS_DIAS'].median():.0f} días")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dias", type=int, default=config.DIAS_ESTADO_DIARIO,
                    help="días hacia atrás en la salida diaria (0 = todo el periodo)")
    ap.add_argument("--completo", action="store_true", help="recalcular todas las probabilidades")
    a = ap.parse_args()
    main(a.dias, a.completo)
