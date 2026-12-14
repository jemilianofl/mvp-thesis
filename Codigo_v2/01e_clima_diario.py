"""
Módulo 01e (v2): clima diario completo por estación (estaciones SMN + Daymet vía PyDaymet).

Para cada estación y cada día se usa, en este orden:
  1. el dato de la estación (SMN), si existe;
  2. Daymet corregido por el sesgo mensual de esa estación (escalamiento lineal), si la
     estación tiene al menos un año de días en común con Daymet;
  3. Daymet sin corregir, si no hay suficientes días en común;
  4. la normal climatológica de la estación (promedio de ese día del año, suavizado
     ±7 días), sólo para los días posteriores a la última publicación anual de Daymet en
     que la estación tampoco reportó.
El origen se registra por separado para temperatura y lluvia.

Cambios respecto a 01b de la v1: el origen se registra por variable (la v1 lo decidía
sólo con TMAX) y los días recientes sin dato ya no quedan vacíos ni se rellenan con 0.

Entrada: tablas `estaciones` y `lecturas` del módulo 01a (PostgreSQL) o, si no hay
base de datos, Datos/v2/clima/estaciones.parquet y lecturas.parquet.

Uso:
  python 01e_clima_diario.py             # descarga de Daymet lo que falte y regenera la tabla final
  python 01e_clima_diario.py --sin-daymet  # sólo recalcula la fusión con lo ya descargado
"""
import argparse
import os
from datetime import datetime

import numpy as np
import pandas as pd

import config

RUTA_DAYMET = os.path.join(config.DIR_CLIMA, "daymet_en_estaciones.parquet")
RUTA_SALIDA = os.path.join(config.DIR_CLIMA, "clima_diario_estaciones.parquet")
RUTA_ESTACIONES = os.path.join(config.DIR_CLIMA, "estaciones.parquet")
MIN_DIAS_TRASLAPE = 365
FACTOR_MAX_LLUVIA = 5.0
VENTANA_NORMAL_DIAS = 7


# ------------------------------------------------------------------ lectura de estaciones
def leer_estaciones():
    try:
        from dotenv import load_dotenv
        from sqlalchemy import create_engine
        load_dotenv()
        motor = create_engine(os.environ["DB_CONNECTION_STRING"])
        est = pd.read_sql('SELECT "ESTACION","LATITUD","LONGITUD","ESTADO" FROM estaciones', motor)
        lec = pd.read_sql('SELECT "ESTACION","FECHA","PRECIP","TMAX","TMIN" FROM lecturas WHERE "FECHA" >= %(f)s',
                          motor, params={"f": config.FECHA_INICIO})
    except Exception as e:
        print(f"   Sin base de datos ({type(e).__name__}); se leen los parquet de {config.DIR_CLIMA}")
        est = pd.read_parquet(RUTA_ESTACIONES)
        ruta_lec = os.path.join(config.DIR_CLIMA, "lecturas.parquet")
        if os.path.exists(ruta_lec):
            lec = pd.read_parquet(ruta_lec)
        elif os.path.exists(RUTA_SALIDA):
            # Sin base de datos: se reutilizan los días que en la tabla anterior venían de la estación
            print("   Sin lecturas.parquet: se reutilizan los datos de estación de la tabla de clima anterior")
            c = pd.read_parquet(RUTA_SALIDA)
            lec = c[["ESTACION", "FECHA"]].copy()
            lec["TMAX"] = c["TMAX"].where(c["ORIGEN_T"] == "ESTACION")
            lec["TMIN"] = c["TMIN"].where(c["ORIGEN_T"] == "ESTACION")
            lec["PRECIP"] = c["PRECIP"].where(c["ORIGEN_P"] == "ESTACION")
            lec = lec.dropna(subset=["TMAX", "TMIN", "PRECIP"], how="all")
        else:
            raise SystemExit("No hay base de datos, ni lecturas.parquet, ni tabla de clima previa.")
    est = est[est["ESTADO"].str.contains("YUC|CAMP|QUIN|ROO", case=False, na=False)].copy()
    est.to_parquet(RUTA_ESTACIONES, index=False)
    lec["FECHA"] = pd.to_datetime(lec["FECHA"])
    return est, lec[lec["ESTACION"].isin(est["ESTACION"])]


# ------------------------------------------------------------------ Daymet
def _limpiar_daymet(df):
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    col_fecha = next((c for c in ["time", "date", "index", "datetime"] if c in df.columns), df.columns[0])
    out = pd.DataFrame({"FECHA": pd.to_datetime(df[col_fecha]).dt.tz_localize(None).dt.normalize()})
    for var, nombre in [("tmax", "TMAX_G"), ("tmin", "TMIN_G"), ("prcp", "PRECIP_G")]:
        col = next((c for c in df.columns if c.startswith(var)), None)
        out[nombre] = df[col].values if col else np.nan
    return out


COLUMNAS_DAYMET = ["FECHA", "TMAX_G", "TMIN_G", "PRECIP_G", "ESTACION"]


def descargar_daymet_gee(est, ini, lote=12, hilos=6, fin=None):
    """Descarga Daymet V4 desde Google Earth Engine (colección NASA/ORNL/DAYMET_V4) en las
    coordenadas de cada estación. Es el mismo producto que distribuye el ORNL DAAC; se usa
    cuando el servicio de PyDaymet no responde. Un lote de 12 estaciones por año queda por
    debajo del límite de 5 000 elementos por consulta de Earth Engine."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import ee
    import utils_gee as ug
    ug.inicializar()
    col = ee.ImageCollection("NASA/ORNL/DAYMET_V4").select(["tmax", "tmin", "prcp"])
    estaciones = [(r.ESTACION, float(r.LONGITUD), float(r.LATITUD)) for r in est.itertuples()]
    lotes = [estaciones[i:i + lote] for i in range(0, len(estaciones), lote)]

    def consulta(anio, grupo):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lon, lat]), {"ESTACION": n}) for n, lon, lat in grupo])
        c = col.filterDate(max(ini, f"{anio}-01-01"), min(f"{anio + 1}-01-01", fin_excl))

        def por_imagen(img):
            fecha = img.date().format("YYYY-MM-dd")
            return img.reduceRegions(fc, ee.Reducer.first(), 1000).map(lambda f: f.set("FECHA", fecha))
        for intento in range(3):
            try:
                feats = c.map(por_imagen).flatten().getInfo()["features"]
                return [f["properties"] for f in feats]
            except Exception as e:
                ultimo = e
        raise ultimo

    fin = fin or config.FECHA_FIN
    fin_excl = (pd.Timestamp(fin) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    filas = []
    for anio in range(int(ini[:4]), int(fin[:4]) + 1):
        if col.filterDate(f"{anio}-01-01", f"{anio + 1}-01-01").size().getInfo() == 0:
            print(f"   Daymet (Earth Engine) disponible hasta {anio - 1}", flush=True)
            break
        with ThreadPoolExecutor(hilos) as ex:
            for fut in as_completed([ex.submit(consulta, anio, g) for g in lotes]):
                filas.extend(fut.result())
        print(f"   Daymet (Earth Engine): {anio} listo", flush=True)
    if not filas:
        return pd.DataFrame(columns=COLUMNAS_DAYMET)
    d = pd.DataFrame(filas).rename(columns={"tmax": "TMAX_G", "tmin": "TMIN_G", "prcp": "PRECIP_G"})
    d["FECHA"] = pd.to_datetime(d["FECHA"])
    for c in ["TMAX_G", "TMIN_G", "PRECIP_G"]:
        if c not in d:
            d[c] = np.nan
    return d[COLUMNAS_DAYMET].dropna(subset=["TMAX_G", "TMIN_G", "PRECIP_G"], how="all")


def descargar_daymet(est, ini, fin=None):
    """Descarga Daymet en las coordenadas de cada estación desde `ini` hasta el último día publicado.

    Primero prueba el servicio de PyDaymet con la primera estación. Daymet se publica por año
    completo y con meses de retraso, y PyDaymet rechaza las fechas posteriores al último año
    disponible, por lo que se prueba hasta hoy y hasta el 31 de diciembre de los tres años
    anteriores. Si PyDaymet no responde, se usa la copia de Daymet V4 en Google Earth Engine.
    """
    hoy = fin or config.FECHA_FIN
    anio = int(hoy[:4])
    candidatos = [f for f in [hoy] + [f"{anio - k}-12-31" for k in (1, 2, 3)] if f >= ini]
    try:
        import pydaymet as daymet
    except Exception as e:
        print(f"   PyDaymet no disponible ({type(e).__name__}); se usa Earth Engine.", flush=True)
        return descargar_daymet_gee(est, ini, fin=fin)

    primera = est.iloc[0]
    fin_valido, error = None, None
    for fin in candidatos:
        try:
            daymet.get_bycoords((float(primera.LONGITUD), float(primera.LATITUD)), dates=(ini, fin),
                                variables=["tmax", "tmin", "prcp"])
            fin_valido = fin
            break
        except Exception as e:
            error = f"{type(e).__name__}: {str(e)[:300]}"
    if fin_valido is None:
        print(f"   PyDaymet no respondió ({error}).", flush=True)
        print("   Se descarga Daymet V4 desde Google Earth Engine.", flush=True)
        return descargar_daymet_gee(est, ini, fin=fin)

    partes, total = [], len(est)
    for i, r in enumerate(est.itertuples(), 1):
        try:
            df = daymet.get_bycoords((float(r.LONGITUD), float(r.LATITUD)), dates=(ini, fin_valido),
                                     variables=["tmax", "tmin", "prcp"])
        except Exception as e:
            print(f"   [!] sin Daymet para {r.ESTACION} ({type(e).__name__})", flush=True)
            continue
        d = _limpiar_daymet(df)
        d["ESTACION"] = r.ESTACION
        partes.append(d)
        if i % 10 == 0 or i == total:
            print(f"   Daymet (PyDaymet): {i}/{total} estaciones, hasta {fin_valido}", flush=True)
    return pd.concat(partes, ignore_index=True) if partes else pd.DataFrame(columns=COLUMNAS_DAYMET)


def actualizar_daymet(est, rellenar_historico=False):
    """Incremental: descarga sólo lo posterior al último día guardado. Con
    rellenar_historico=True también lo que falta antes del primer día guardado (p. ej. para
    llevar el clima a 1984 cuando se descargue ese histórico satelital)."""
    previo = pd.read_parquet(RUTA_DAYMET) if os.path.exists(RUTA_DAYMET) else pd.DataFrame()
    inicio = max(config.FECHA_INICIO, config.FUENTES["DAYMET"][1])
    tramos = []
    if len(previo):
        previo["FECHA"] = pd.to_datetime(previo["FECHA"])
        primero, ultimo = previo["FECHA"].min(), previo["FECHA"].max()
        if rellenar_historico and inicio < primero.strftime("%Y-%m-%d"):
            tramos.append((inicio, (primero - pd.Timedelta(days=1)).strftime("%Y-%m-%d")))
        tramos.append(((ultimo + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), None))
    else:
        tramos.append((inicio, None))
    nuevos = []
    for ini, fin in tramos:
        if ini > (fin or config.FECHA_FIN):
            continue
        print(f"   Daymet: descargando {ini} a {fin or 'último publicado'}")
        d = descargar_daymet(est, ini, fin)
        if d.empty:
            print(f"   Daymet no tiene datos en ese tramo (publicación anual).")
        else:
            nuevos.append(d)
    if not nuevos:
        return previo
    d = pd.concat([previo] + nuevos).drop_duplicates(["ESTACION", "FECHA"], keep="last")
    d.to_parquet(RUTA_DAYMET, index=False)
    return d


# ------------------------------------------------------------------ fusión
def normal_climatologica(serie, fechas):
    """Promedio histórico del día del año (ventana de ±7 días) para las fechas pedidas."""
    s = serie.dropna()
    if s.empty:
        return pd.Series(np.nan, index=fechas)
    doy = np.minimum(s.index.dayofyear, 365)
    media = s.groupby(doy).mean().reindex(range(1, 366))
    ext = pd.concat([media.iloc[-VENTANA_NORMAL_DIAS:], media, media.iloc[:VENTANA_NORMAL_DIAS]])
    suav = ext.rolling(2 * VENTANA_NORMAL_DIAS + 1, center=True, min_periods=1).mean().iloc[VENTANA_NORMAL_DIAS:-VENTANA_NORMAL_DIAS]
    suav.index = range(1, 366)
    return pd.Series(suav.reindex(np.minimum(fechas.dayofyear, 365)).values, index=fechas)


def corregir_y_fusionar(lec, dm):
    # La tabla arranca donde empiezan los datos reales (estación o Daymet), no en FECHA_INICIO:
    # así no se inventan décadas de clima con la normal climatológica.
    # Si hay Daymet, manda su primer día (al rellenar el histórico la tabla se extiende sola).
    if len(dm):
        primero = pd.to_datetime(dm["FECHA"]).min()
    elif len(lec):
        primero = pd.to_datetime(lec["FECHA"]).min()
    else:
        primero = pd.Timestamp(config.FECHA_INICIO)
    inicio = max(pd.Timestamp(config.FECHA_INICIO), primero)
    fechas = pd.date_range(inicio, config.FECHA_FIN, freq="D")
    salida = []
    if dm.empty:
        dm = pd.DataFrame(columns=COLUMNAS_DAYMET)
        print("   [!] Sin datos de Daymet: los huecos se llenan sólo con la normal climatológica.")
    for est in sorted(set(lec["ESTACION"]) | set(dm["ESTACION"])):
        d = pd.DataFrame(index=fechas)
        d = d.join(lec[lec.ESTACION == est].set_index("FECHA")[["TMAX", "TMIN", "PRECIP"]])
        d = d.join(dm[dm.ESTACION == est].set_index("FECHA")[["TMAX_G", "TMIN_G", "PRECIP_G"]])
        d["MES"] = d.index.month
        for var, var_g, aditiva in [("TMAX", "TMAX_G", True), ("TMIN", "TMIN_G", True), ("PRECIP", "PRECIP_G", False)]:
            ambos = d.dropna(subset=[var, var_g])
            if len(ambos) >= MIN_DIAS_TRASLAPE:
                m_obs, m_g = ambos.groupby("MES")[var].mean(), ambos.groupby("MES")[var_g].mean()
                if aditiva:
                    corr = d[var_g] + d["MES"].map(m_obs - m_g).fillna(0)
                else:
                    f = (m_obs / m_g.replace(0, np.nan)).clip(upper=FACTOR_MAX_LLUVIA).fillna(1.0)
                    corr = d[var_g] * d["MES"].map(f).fillna(1.0)
                etiqueta = "DAYMET_CORREGIDO"
            else:
                corr, etiqueta = d[var_g], "DAYMET_SIN_CORREGIR"
            origen = np.where(d[var].notna(), "ESTACION", np.where(corr.notna(), etiqueta, "NORMAL_CLIMATOLOGICA"))
            d[var] = d[var].fillna(corr)
            d[var] = d[var].fillna(normal_climatologica(d[var], d.index))
            if var == "TMAX":
                d["ORIGEN_T"] = origen
            elif var == "PRECIP":
                d["ORIGEN_P"] = origen
        d["ESTACION"] = est
        salida.append(d.reset_index(names="FECHA"))
    out = pd.concat(salida, ignore_index=True)
    return out[["ESTACION", "FECHA", "TMAX", "TMIN", "PRECIP", "ORIGEN_T", "ORIGEN_P"]]


def main(sin_daymet, rellenar_historico=False):
    config.asegurar_carpetas()
    print("Leyendo estaciones...")
    est, lec = leer_estaciones()
    if sin_daymet:
        dm = pd.read_parquet(RUTA_DAYMET) if os.path.exists(RUTA_DAYMET) else pd.DataFrame(columns=COLUMNAS_DAYMET)
    else:
        dm = actualizar_daymet(est, rellenar_historico)
    clima = corregir_y_fusionar(lec, dm)
    clima.to_parquet(RUTA_SALIDA, index=False)
    print(f"Clima diario: {clima['ESTACION'].nunique()} estaciones, "
          f"{clima['FECHA'].min():%Y-%m-%d} a {clima['FECHA'].max():%Y-%m-%d}")
    if len(dm):
        print(f"Último día con Daymet: {pd.to_datetime(dm['FECHA']).max():%Y-%m-%d}")
    print(clima["ORIGEN_P"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-daymet", action="store_true")
    ap.add_argument("--rellenar-historico", action="store_true",
                    help="descargar también el Daymet anterior a lo guardado (hasta FECHA_INICIO)")
    a = ap.parse_args()
    main(a.sin_daymet, a.rellenar_historico)
