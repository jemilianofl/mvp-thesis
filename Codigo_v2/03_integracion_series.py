"""
Módulo 03 (v2): integración de observaciones y variables derivadas.

Une, para cada celda, sus observaciones ópticas con el radar más reciente, el clima
de la estación asignada y las variables físicas, y calcula las variables derivadas.

Cambios conceptuales respecto a la v1:
  * La unidad de análisis es la OBSERVACIÓN (una fecha con imagen despejada), no el mes.
    Ya no se interpola: si no hay imagen, no hay fila.
  * La wavelet (que exigía una serie regular y por eso interpolada) se sustituye por una
    línea base estacional armónica con la lluvia acumulada como regresor. La anomalía es
    lo observado menos lo esperado para esa fecha y esas condiciones de lluvia.
  * El clima se agrega en ventanas móviles de 30 y 90 días sobre datos diarios reales.

Modo incremental (por defecto cuando ya existe la serie):
  Los parámetros de cada celda (coeficientes de la línea base, medianas de radar del
  periodo de referencia, etc.) se ajustan SÓLO con el periodo de referencia, así que no
  cambian cuando llegan imágenes nuevas. Se guardan en linea_base_celdas.parquet y las
  observaciones nuevas se procesan con ellos, sin recalcular todo el histórico. Se
  reprocesan también los últimos MARGEN_REPROCESO_DIAS días, porque GEE publica escenas
  con retraso. Las llaves (celda, fecha) actualizadas se guardan en
  actualizadas.parquet para que 04 y 06 procesen sólo eso.
  Se fuerza el modo completo si cambia el periodo de referencia o la malla.

Uso:
  python 03_integracion_series.py              # incremental si se puede, si no completo
  python 03_integracion_series.py --completo   # recalcula todo
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config

OMEGA = 2 * np.pi / 365.25
T0 = pd.Timestamp("2017-01-01")


# ------------------------------------------------------------------ lectura
def leer_parquets(carpeta, prefijo):
    archivos = sorted(glob.glob(os.path.join(carpeta, f"{prefijo}_*.parquet")))
    if not archivos:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in archivos], ignore_index=True)
    df["ID_POLIGONO"] = df["ID_POLIGONO"].astype(str)
    df["FECHA"] = pd.to_datetime(df["FECHA"]).dt.normalize()
    return df


def fusionar_mismo_dia(opt):
    """Varias escenas de la misma celda en el mismo día se promedian ponderando por píxeles válidos."""
    opt = opt[opt["FRAC_VALIDA"] >= config.FRAC_VALIDA_MIN].copy()
    for v in ["NDVI", "BSI", "GCI"]:
        opt[f"{v}_P"] = opt[v] * opt["N_VALIDOS"]
    g = opt.groupby(["ID_POLIGONO", "FECHA"])
    out = g[["NDVI_P", "BSI_P", "GCI_P", "N_VALIDOS"]].sum()
    for v in ["NDVI", "BSI", "GCI"]:
        out[v] = out[f"{v}_P"] / out["N_VALIDOS"]
    out["FRAC_VALIDA"] = g["FRAC_VALIDA"].max().clip(upper=1)
    out["SENSORES"] = g["SENSOR"].agg(lambda s: "+".join(sorted(set(s))))
    return out[["NDVI", "BSI", "GCI", "N_VALIDOS", "FRAC_VALIDA", "SENSORES"]].reset_index()


# ------------------------------------------------------------------ clima
def asignar_estaciones(celdas_xy, est):
    """Estación más cercana a cada centroide, en metros (UTM 16N)."""
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 32616, always_xy=True)
    ex, ey = tr.transform(est["LONGITUD"].values, est["LATITUD"].values)
    cx, cy = tr.transform(celdas_xy["LON"].values, celdas_xy["LAT"].values)
    dist, idx = cKDTree(np.c_[ex, ey]).query(np.c_[cx, cy], k=1)
    return pd.DataFrame({"ID_POLIGONO": celdas_xy["ID_POLIGONO"].values,
                         "ESTACION_REF": est["ESTACION"].values[idx], "DIST_ESTACION_KM": dist / 1000})


def agregar_clima(clima):
    """Ventanas móviles por estación sobre días calendario (no sobre filas)."""
    partes = []
    for est, d in clima.groupby("ESTACION"):
        d = d.sort_values("FECHA").set_index("FECHA")
        r = pd.DataFrame(index=d.index)
        r["PRECIP_DIA"] = d["PRECIP"]
        r["TMAX_DIA"] = d["TMAX"]
        r["PRECIP_30D"] = d["PRECIP"].rolling("30D", min_periods=20).sum()
        r["PRECIP_90D"] = d["PRECIP"].rolling("90D", min_periods=60).sum()
        r["TMAX_30D"] = d["TMAX"].rolling("30D", min_periods=20).mean()
        r["ESTRES_30D"] = r["TMAX_30D"] / (r["PRECIP_30D"] + 1)
        r["ESTACION_REF"] = est
        partes.append(r.reset_index())
    return pd.concat(partes, ignore_index=True)


# ------------------------------------------------------------------ línea base estacional
def matriz_armonica(fechas, p90_z=None):
    t = (fechas - T0).dt.days.values.astype(float)
    cols = [np.ones_like(t), np.cos(OMEGA * t), np.sin(OMEGA * t), np.cos(2 * OMEGA * t), np.sin(2 * OMEGA * t)]
    if p90_z is not None:
        cols.append(p90_z)
    return np.column_stack(cols)


def ajuste_robusto(X, y):
    """Mínimos cuadrados; se descartan residuos > 2.5 desviaciones y se reajusta una vez."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta
    s = np.std(r)
    keep = np.abs(r) <= 2.5 * s if s > 0 else np.ones_like(r, bool)
    if keep.sum() >= X.shape[1] + 2:
        beta = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
    rmse = float(np.sqrt(np.mean((y[keep] - X[keep] @ beta) ** 2)))
    return beta, rmse


def _en_referencia(fechas):
    return (fechas >= config.REFERENCIA_INICIO) & (fechas <= config.REFERENCIA_FIN)


def ajustar_parametros(d):
    """Parámetros fijos de una celda, calculados sólo con el periodo de referencia.

    Como dependen únicamente de la referencia, se pueden guardar y reutilizar para
    las observaciones que lleguen después (modo incremental) con el mismo resultado
    que un recálculo completo.
    """
    ref = _en_referencia(d["FECHA"])
    p = {"N_OBS_REF": int(ref.sum()), "EVALUABLE": False, "RMSE_REF_NDVI": np.nan, "USA_CLIMA_EN_BASE": False,
         "P90_MU": np.nan, "P90_SD": np.nan}
    for v in ["RADAR_VV", "RADAR_VH"]:
        r = d.loc[ref, v].dropna()
        p[f"{v}_REF"] = float(r.median()) if len(r) else float(d[v].median()) if d[v].notna().any() else np.nan
    dt_ref = d.loc[ref, "DT_DIAS"].dropna()
    p["DT_REF"] = float(dt_ref.median()) if len(dt_ref) else float(d["DT_DIAS"].median()) if d["DT_DIAS"].notna().any() else np.nan
    p["ES_SELVA"] = int(d.loc[ref, "NDVI"].median() >= config.UMBRAL_SELVA) if ref.any() else 0
    if ref.sum() < config.MIN_OBS_REFERENCIA:
        return p
    p90 = d["PRECIP_90D"]
    mu, sd = p90[ref].mean(), p90[ref].std()
    usar_clima = bool(sd and sd > 0 and p90[ref].notna().all())
    z = ((p90 - mu) / sd).fillna(0).values if usar_clima else None
    X = matriz_armonica(d["FECHA"], z)
    X_sc = matriz_armonica(d["FECHA"])
    rm = ref.values
    b_ndvi, rmse = ajuste_robusto(X[rm], d["NDVI"].values[rm])
    b_bsi, _ = ajuste_robusto(X[rm], d["BSI"].values[rm])
    b_sc, _ = ajuste_robusto(X_sc[rm], d["NDVI"].values[rm])
    p.update({"EVALUABLE": True, "RMSE_REF_NDVI": rmse, "USA_CLIMA_EN_BASE": usar_clima,
              "P90_MU": float(mu), "P90_SD": float(sd) if usar_clima else np.nan})
    for nombre, b in [("B_NDVI", b_ndvi), ("B_BSI", b_bsi), ("B_SC", b_sc)]:
        for i, v in enumerate(b):
            p[f"{nombre}_{i}"] = float(v)
    return p


def aplicar_parametros(d, p):
    """NDVI_ESPERADO, anomalías, imputación de radar y DT_DIAS con los parámetros de la celda."""
    d = d.copy()
    for c in ["NDVI_ESPERADO", "ANOM_NDVI", "ANOM_BSI", "ANOM_NDVI_SIN_CLIMA"]:
        d[c] = np.nan
    if p.get("EVALUABLE"):
        usar_clima = bool(p.get("USA_CLIMA_EN_BASE"))
        z = ((d["PRECIP_90D"] - p["P90_MU"]) / p["P90_SD"]).fillna(0).values if usar_clima else None
        X = matriz_armonica(d["FECHA"], z)
        X_sc = matriz_armonica(d["FECHA"])
        coef = lambda nombre, n: np.array([p[f"{nombre}_{i}"] for i in range(n)])
        d["NDVI_ESPERADO"] = X @ coef("B_NDVI", X.shape[1])
        d["ANOM_NDVI"] = d["NDVI"] - d["NDVI_ESPERADO"]
        d["ANOM_BSI"] = d["BSI"] - X @ coef("B_BSI", X.shape[1])
        d["ANOM_NDVI_SIN_CLIMA"] = d["NDVI"] - X_sc @ coef("B_SC", X_sc.shape[1])
    # Radar faltante (p. ej. todo lo anterior a oct-2014): mediana de la propia celda en la referencia.
    # Se marca para poder excluirlo en el análisis.
    d["RADAR_IMPUTADO"] = d["RADAR_VV"].isna().astype(int)
    for v in ["RADAR_VV", "RADAR_VH"]:
        # Si la celda no tiene radar en ningún momento se deja en 0 (variable constante, el
        # escalador la neutraliza) para no perder sus observaciones ópticas.
        d[v] = d[v].fillna(p[f"{v}_REF"]).fillna(0.0)
    d["DT_DIAS"] = d["DT_DIAS"].fillna(p["DT_REF"])
    d["ES_SELVA"] = p["ES_SELVA"]
    return d


# ------------------------------------------------------------------ preparación común
def preparar_observaciones(opt, malla, rad, clima_ag, asign, desde=None):
    """Fusiona escenas del mismo día y une clima y radar. Con `desde` sólo devuelve
    observaciones posteriores a esa fecha (las demás no se tocan)."""
    if desde is not None:
        opt = opt[opt["FECHA"] > desde]
    obs = fusionar_mismo_dia(opt)
    fuera = ~obs["ID_POLIGONO"].isin(malla["ID_POLIGONO"])
    if fuera.any():
        print(f"    Se descartan {fuera.sum():,} observaciones de {obs.loc[fuera, 'ID_POLIGONO'].nunique():,} "
              f"celdas fuera de la península")
        obs = obs[~fuera]
    obs = obs.merge(asign, on="ID_POLIGONO", how="left")
    obs = obs.merge(clima_ag, on=["ESTACION_REF", "FECHA"], how="left")
    if not rad.empty:
        r = rad.groupby(["ID_POLIGONO", "FECHA"])[["RADAR_VV", "RADAR_VH"]].mean().reset_index()
        r = r.rename(columns={"FECHA": "FECHA_RADAR"}).sort_values("FECHA_RADAR")
        obs = obs.sort_values("FECHA")
        obs = pd.merge_asof(obs, r, left_on="FECHA", right_on="FECHA_RADAR", by="ID_POLIGONO",
                            direction="backward", tolerance=pd.Timedelta(days=config.TOLERANCIA_RADAR_DIAS))
    else:
        obs["RADAR_VV"] = obs["RADAR_VH"] = np.nan
        obs["FECHA_RADAR"] = pd.NaT
    return obs.sort_values(["ID_POLIGONO", "FECHA"]).reset_index(drop=True)


def resumen_desde_serie(serie, params):
    g = serie.groupby("ID_POLIGONO")
    r = pd.DataFrame({"N_OBS": g.size(), "PRIMERA_OBS": g["FECHA"].min(), "ULTIMA_OBS": g["FECHA"].max(),
                      "DIAS_ENTRE_OBS_MEDIANA": g["DT_DIAS"].median(),
                      "PCT_RADAR_IMPUTADO": 100 * g["RADAR_IMPUTADO"].mean()}).reset_index()
    cols = ["ID_POLIGONO", "N_OBS_REF", "EVALUABLE", "RMSE_REF_NDVI", "USA_CLIMA_EN_BASE", "ES_SELVA"]
    return r.merge(params[cols], on="ID_POLIGONO", how="left")


def _huella_malla(malla):
    return int(pd.util.hash_pandas_object(malla["ID_POLIGONO"].sort_values(), index=False).sum() % (2 ** 31))


def leer_estado():
    if os.path.exists(RUTA_ESTADO):
        with open(RUTA_ESTADO, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def guardar_estado(estado):
    with open(RUTA_ESTADO, "w", encoding="utf-8") as fh:
        json.dump(estado, fh, indent=2, ensure_ascii=False, default=str)


RUTA_SERIE = os.path.join(config.DIR_SERIES, "serie_observaciones.parquet")
RUTA_PARAMS = os.path.join(config.DIR_SERIES, "linea_base_celdas.parquet")
RUTA_RESUMEN = os.path.join(config.DIR_SERIES, "resumen_celdas.parquet")
RUTA_ACTUALIZADAS = os.path.join(config.DIR_SERIES, "actualizadas.parquet")
RUTA_ESTADO = os.path.join(config.DIR_V2, "estado_ingesta.json")


# ------------------------------------------------------------------ principal
def main(completo=False):
    config.asegurar_carpetas()
    print("1/6 Observaciones ópticas...")
    opt = leer_parquets(config.DIR_OPTICAS, "opticas")
    if opt.empty:
        raise SystemExit("No hay observaciones ópticas; ejecuta 02a primero.")

    print("2/6 Clima y asignación de estaciones...")
    import geopandas as gpd
    malla = gpd.read_file(config.RUTA_MALLA)
    malla["ID_POLIGONO"] = malla["ID_POLIGONO"].astype(str)
    c = malla.to_crs(6372).centroid.to_crs(4326)
    celdas_xy = pd.DataFrame({"ID_POLIGONO": malla["ID_POLIGONO"], "LON": c.x, "LAT": c.y})
    est = pd.read_parquet(os.path.join(config.DIR_CLIMA, "estaciones.parquet"))
    clima = pd.read_parquet(os.path.join(config.DIR_CLIMA, "clima_diario_estaciones.parquet"))
    clima["FECHA"] = pd.to_datetime(clima["FECHA"])
    asign = asignar_estaciones(celdas_xy, est[est["ESTACION"].isin(clima["ESTACION"].unique())])
    asign.to_parquet(os.path.join(config.DIR_SERIES, "celda_estacion.parquet"), index=False)
    clima_ag = agregar_clima(clima)
    clima_ag.to_parquet(os.path.join(config.DIR_SERIES, "clima_agregado.parquet"), index=False)
    rad = leer_parquets(config.DIR_RADAR, "radar")

    estado = leer_estado()
    firma = {"referencia": [config.REFERENCIA_INICIO, config.REFERENCIA_FIN], "malla": _huella_malla(malla)}
    puede_incremental = (not completo and os.path.exists(RUTA_SERIE) and os.path.exists(RUTA_PARAMS)
                         and estado.get("serie", {}).get("firma") == firma)
    if not completo and not puede_incremental:
        print("    No hay serie previa compatible (o cambió la referencia o la malla): recálculo completo.")

    ruta_f = os.path.join(config.DIR_FISICAS, "variables_fisicas.parquet")
    fisicas = pd.read_parquet(ruta_f) if os.path.exists(ruta_f) else None

    if puede_incremental:
        serie_prev = pd.read_parquet(RUTA_SERIE)
        params = pd.read_parquet(RUTA_PARAMS)
        ultima = serie_prev["FECHA"].max()
        desde = ultima - pd.Timedelta(days=config.MARGEN_REPROCESO_DIAS)
        print(f"3/6 Modo INCREMENTAL: última fecha integrada {ultima:%Y-%m-%d}; "
              f"se procesan observaciones posteriores a {desde:%Y-%m-%d}")
        nuevas = preparar_observaciones(opt, malla, rad, clima_ag, asign, desde=desde)
        conservar = serie_prev[serie_prev["FECHA"] <= desde]
        celdas_sin_param = set(nuevas["ID_POLIGONO"]) - set(params["ID_POLIGONO"])
        if celdas_sin_param:
            # Celdas sin ninguna observación válida en el histórico (casi siempre costeras). No tienen
            # datos en la referencia, así que un recálculo completo les daría lo mismo: parámetros
            # "no evaluables" (sin línea base) y radar de referencia con la mediana de lo disponible.
            print(f"    {len(celdas_sin_param)} celdas con su primera observación válida: se agregan sin línea base")
            filas = []
            for cel in sorted(celdas_sin_param):
                d = nuevas[nuevas["ID_POLIGONO"] == cel].sort_values("FECHA").reset_index(drop=True)
                d["DT_DIAS"] = d["FECHA"].diff().dt.days
                filas.append({"ID_POLIGONO": cel, **ajustar_parametros(d)})
            params = pd.concat([params, pd.DataFrame(filas)], ignore_index=True)
            params.to_parquet(RUTA_PARAMS, index=False)
        print("4/6 Anomalías con la línea base guardada (sin reajustar)...")
        # DT_DIAS necesita la observación anterior, que puede estar en la serie ya integrada
        prev = conservar.groupby("ID_POLIGONO")["FECHA"].max().rename("FECHA_PREVIA")
        nuevas = nuevas.merge(prev, on="ID_POLIGONO", how="left")
        nuevas["DT_DIAS"] = nuevas.groupby("ID_POLIGONO")["FECHA"].diff().dt.days
        primera = nuevas["DT_DIAS"].isna()
        nuevas.loc[primera, "DT_DIAS"] = (nuevas.loc[primera, "FECHA"] - nuevas.loc[primera, "FECHA_PREVIA"]).dt.days
        nuevas = nuevas.drop(columns="FECHA_PREVIA")
        p_idx = params.set_index("ID_POLIGONO")
        partes = [aplicar_parametros(d, p_idx.loc[cel].to_dict()) for cel, d in nuevas.groupby("ID_POLIGONO")]
        nuevas = pd.concat(partes, ignore_index=True) if partes else nuevas.iloc[0:0]
        if fisicas is not None and len(nuevas):
            nuevas = nuevas.merge(fisicas, on="ID_POLIGONO", how="left")
        serie = pd.concat([conservar, nuevas[[c for c in conservar.columns if c in nuevas.columns]]], ignore_index=True)
        # Sólo cuentan como actualizadas las filas nuevas o cuyas variables cambiaron dentro del
        # margen (p. ej. llegó una escena tardía o Daymet reemplazó la normal climatológica).
        # Así 04 y 06 no reprocesan cada día los 30 días del margen en todas las celdas.
        antes = serie_prev[serie_prev["FECHA"] > desde]
        comp = nuevas.merge(antes[["ID_POLIGONO", "FECHA"] + config.VARIABLES], on=["ID_POLIGONO", "FECHA"],
                            how="left", suffixes=("", "_ANT"), indicator=True)
        cambio = comp["_merge"] == "left_only"
        for v in config.VARIABLES:
            a, b = comp[v].astype(float), comp[f"{v}_ANT"].astype(float)
            cambio |= ~(np.isclose(a, b, rtol=0, atol=1e-9) | (a.isna() & b.isna()))
        actualizadas = comp.loc[cambio, ["ID_POLIGONO", "FECHA"]]
        print(f"    De ellas, {len(actualizadas):,} son nuevas o cambiaron")
        print(f"    {len(nuevas):,} observaciones procesadas en {nuevas['ID_POLIGONO'].nunique():,} celdas "
              f"(la serie tiene {len(serie):,})")
    else:
        print("3/6 Modo COMPLETO: integrando todo el histórico...")
        obs = preparar_observaciones(opt, malla, rad, clima_ag, asign)
        print(f"    {len(opt):,} escenas-celda -> {len(obs):,} observaciones válidas")
        print("4/6 Línea base estacional y anomalías por celda...")
        partes, filas_p = [], []
        for cel, d in obs.groupby("ID_POLIGONO"):
            d = d.sort_values("FECHA").reset_index(drop=True)
            d["DT_DIAS"] = d["FECHA"].diff().dt.days
            p = ajustar_parametros(d)
            partes.append(aplicar_parametros(d, p))
            filas_p.append({"ID_POLIGONO": cel, **p})
        serie = pd.concat(partes, ignore_index=True)
        params = pd.DataFrame(filas_p)
        params.to_parquet(RUTA_PARAMS, index=False)
        if fisicas is not None:
            serie = serie.merge(fisicas, on="ID_POLIGONO", how="left")
        actualizadas = serie[["ID_POLIGONO", "FECHA"]]

    print("5/6 Resumen por celda...")
    serie = serie.sort_values(["ID_POLIGONO", "FECHA"]).reset_index(drop=True)
    resumen = resumen_desde_serie(serie, params)
    if fisicas is not None:
        resumen = resumen.merge(fisicas, on="ID_POLIGONO", how="left")

    print("6/6 Guardando...")
    serie.to_parquet(RUTA_SERIE, index=False)
    resumen.to_parquet(RUTA_RESUMEN, index=False)
    actualizadas.assign(MODO="incremental" if puede_incremental else "completo").to_parquet(RUTA_ACTUALIZADAS, index=False)
    estado["serie"] = {"firma": firma, "ultima_fecha": serie["FECHA"].max().strftime("%Y-%m-%d"),
                       "primera_fecha": serie["FECHA"].min().strftime("%Y-%m-%d"),
                       "modo": "incremental" if puede_incremental else "completo", "filas_actualizadas": len(actualizadas)}
    guardar_estado(estado)
    print(f"    {len(serie):,} observaciones en {serie['ID_POLIGONO'].nunique():,} celdas "
          f"({serie['FECHA'].min():%Y-%m-%d} a {serie['FECHA'].max():%Y-%m-%d}); "
          f"evaluables: {int(resumen['EVALUABLE'].sum()):,}; de vegetación: {int(resumen['ES_SELVA'].sum()):,}")
    print(f"    Mediana de días entre observaciones: {resumen['DIAS_ENTRE_OBS_MEDIANA'].median():.1f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--completo", action="store_true", help="recalcular todo el histórico")
    main(ap.parse_args().completo)
