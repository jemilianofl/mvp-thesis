"""
Módulo 02a (v2): observaciones satelitales por celda y por escena.

Sustituye a 02a_extraccion_gee.py. Diferencias principales:
  * No se limita a octubre de 2026 (la v1 tenía range(2017, 2027) y meses_fin = 11).
  * Usa cada escena de Landsat 8, Landsat 9 y Sentinel-2 en lugar de una mediana mensual.
  * Enmascara nubes por píxel y registra la fracción de la celda que estaba despejada.
  * Extrae Sentinel-1 (VV, VH) para llenar las variables de radar.

Uso:
  python 02a_observaciones_satelitales.py historico            # crea tareas de exportación a Drive
  python 02a_observaciones_satelitales.py consolidar           # convierte los CSV bajados de Drive a parquet
  python 02a_observaciones_satelitales.py incremental [--dias 30]   # sólo fechas posteriores a lo guardado
  python 02a_observaciones_satelitales.py historico --desde 1984 --hasta 2016  # extender hacia atrás
"""
import argparse
import glob
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import config
import utils_gee as ug

SENSORES_OPTICOS = config.SENSORES_OPTICOS          # L5, L7, L8, L9, S2
BANDAS_OPT = ["NDVI", "BSI", "GCI"]
BANDAS_RAD = ["VV", "VH"]


def _region(fc):
    return fc.geometry().bounds()


# ------------------------------------------------------------------ histórico
def anios_descargados():
    """{(sensor, año)} que ya están en los parquet (para no volver a exportarlos)."""
    hechos = set()
    for carpeta, prefijo in [(config.DIR_OPTICAS, "opticas"), (config.DIR_RADAR, "radar")]:
        for f in glob.glob(os.path.join(carpeta, f"{prefijo}_*.parquet")):
            cols = ["FECHA", "SENSOR"] if prefijo == "opticas" else ["FECHA"]
            d = pd.read_parquet(f, columns=cols)
            if d.empty:
                continue
            anio = int(pd.to_datetime(d["FECHA"]).dt.year.iloc[0])
            for s in (d["SENSOR"].unique() if prefijo == "opticas" else ["S1"]):
                hechos.add((s, anio))
    return hechos


def historico(desde=None, hasta=None, sensores=None, todo=False):
    """Crea una tarea de exportación por sensor, año y lote de celdas.

    Por defecto sólo exporta las combinaciones (sensor, año) que todavía no están en
    Datos/v2/opticas y Datos/v2/radar, así que sirve tanto para la primera descarga como
    para extender el histórico hacia atrás (p. ej. agregar 1984-2016) sin repetir lo ya bajado.
    El año en curso nunca se exporta aquí: lo cubre el modo incremental.
    """
    ug.inicializar()
    malla = ug.cargar_malla()
    desde = desde or int(config.FECHA_INICIO[:4])
    anio_actual = int(config.FECHA_FIN[:4])
    hasta = min(hasta or anio_actual - 1, anio_actual - 1)
    sensores = sensores or (SENSORES_OPTICOS + ["S1"])
    hechos = set() if todo else anios_descargados()
    lotes = [malla.iloc[i:i + config.GEE_LOTE_EXPORT] for i in range(0, len(malla), config.GEE_LOTE_EXPORT)]
    n, omitidas = 0, 0
    for k, lote in enumerate(lotes):
        fc = ug.a_feature_collection(lote)
        region = _region(fc)
        for anio in range(desde, hasta + 1):
            ini = max(f"{anio}-01-01", config.FECHA_INICIO)
            fin = f"{anio + 1}-01-01"
            for s in sensores:
                if not config.sensor_activo(s, ini, fin):
                    continue
                if (s, anio) in hechos:
                    omitidas += 1
                    continue
                if s == "S1":
                    col = ug.coleccion_radar(region, ini, fin)
                    red = ug.reducir_coleccion(col, fc, BANDAS_RAD, "VV", 30)
                    sel = ug.columnas_salida(BANDAS_RAD, "VV")
                else:
                    col = ug.coleccion_optica(s, region, ini, fin)
                    red = ug.reducir_coleccion(col, fc, BANDAS_OPT, "NDVI", config.ESCALA_OPTICA_M)
                    sel = ug.columnas_salida(BANDAS_OPT, "NDVI")
                ug.exportar_drive(red, f"obs_{s}_{anio}_lote{k}", sel)
                n += 1
    print(f"Periodo {desde}-{hasta}: {n} tareas nuevas en la carpeta de Drive '{config.GEE_CARPETA_DRIVE}' "
          f"({omitidas // max(len(lotes), 1)} combinaciones sensor-año ya descargadas se omitieron).")
    print("Al terminar (ver https://code.earthengine.google.com/tasks), descarga los CSV a:")
    print(f"   {config.DIR_DESCARGAS_GEE}\ny ejecuta:  python 02a_observaciones_satelitales.py consolidar")


# ------------------------------------------------------------------ limpieza común
def limpiar_opticas(df, escala=config.ESCALA_OPTICA_M):
    """De la tabla cruda de GEE a observaciones con fracción válida."""
    df = df.rename(columns={"NDVI_mean": "NDVI", "BSI_mean": "BSI", "GCI_mean": "GCI", "NDVI_count": "N_VALIDOS"})
    df["ID_POLIGONO"] = df["ID_POLIGONO"].astype(str)
    df["FECHA"] = pd.to_datetime(df["FECHA"])
    # Cada píxel de 30 m cubre 900 m2
    df["FRAC_VALIDA"] = (df["N_VALIDOS"] * escala ** 2 / df["AREA_M2"]).clip(upper=1.0)
    df = df.dropna(subset=["NDVI"])
    return df[["ID_POLIGONO", "FECHA", "SENSOR", "NDVI", "BSI", "GCI", "N_VALIDOS", "FRAC_VALIDA"]]


def limpiar_radar(df):
    df = df.rename(columns={"VV_mean": "VV_LIN", "VH_mean": "VH_LIN", "VV_count": "N_VALIDOS"})
    df["ID_POLIGONO"] = df["ID_POLIGONO"].astype(str)
    df["FECHA"] = pd.to_datetime(df["FECHA"])
    # Regreso a decibeles después de promediar en escala lineal
    df["RADAR_VV"] = 10 * np.log10(df["VV_LIN"].clip(lower=1e-6))
    df["RADAR_VH"] = 10 * np.log10(df["VH_LIN"].clip(lower=1e-6))
    return df[["ID_POLIGONO", "FECHA", "RADAR_VV", "RADAR_VH", "N_VALIDOS"]]


def _guardar(df, carpeta, prefijo):
    """Un parquet por año; si ya existe se combina sin duplicar (idempotente)."""
    if df.empty:
        return 0
    os.makedirs(carpeta, exist_ok=True)
    llaves = ["ID_POLIGONO", "FECHA"] + (["SENSOR"] if "SENSOR" in df.columns else [])
    for anio, parte in df.groupby(df["FECHA"].dt.year):
        ruta = os.path.join(carpeta, f"{prefijo}_{anio}.parquet")
        if os.path.exists(ruta):
            parte = pd.concat([pd.read_parquet(ruta), parte])
        parte.drop_duplicates(subset=llaves, keep="last").sort_values(llaves).to_parquet(ruta, index=False)
    return len(df)


def consolidar():
    """CSV de Drive -> parquet por año. No descarga nada.

    Se procesa archivo por archivo (y año por año) para no cargar todos los CSV en memoria,
    y se descartan las celdas que quedaron fuera de la malla recortada a la península.
    Es idempotente: volver a correrlo no duplica observaciones.
    """
    archivos = sorted(glob.glob(os.path.join(config.DIR_DESCARGAS_GEE, "obs_*.csv")))
    if not archivos:
        print(f"No hay CSV en {config.DIR_DESCARGAS_GEE}")
        return
    import geopandas as gpd
    ids = set(gpd.read_file(config.RUTA_MALLA)["ID_POLIGONO"].astype(str)) if os.path.exists(config.RUTA_MALLA) else None
    print(f"Consolidando {len(archivos)} CSV de {config.DIR_DESCARGAS_GEE}")
    n1 = n2 = 0
    # Agrupados por sensor y año (obs_S2_2021_lote0..3) para escribir cada parquet una vez por grupo
    grupos = {}
    for f in archivos:
        clave = re.sub(r"_lote\d+$", "", os.path.splitext(os.path.basename(f))[0])
        grupos.setdefault(clave, []).append(f)
    for clave, fs in grupos.items():
        partes = []
        for f in fs:
            try:
                df = pd.read_csv(f)
            except pd.errors.EmptyDataError:
                continue
            if df.empty:
                continue
            df["ID_POLIGONO"] = df["ID_POLIGONO"].astype(str)
            if ids is not None:
                df = df[df["ID_POLIGONO"].isin(ids)]
            partes.append(df)
        if not partes:
            print(f"   {clave}: vacío")
            continue
        df = pd.concat(partes, ignore_index=True)
        if "VV_mean" in df.columns:
            n = _guardar(limpiar_radar(df), config.DIR_RADAR, "radar")
            n2 += n
        else:
            n = _guardar(limpiar_opticas(df), config.DIR_OPTICAS, "opticas")
            n1 += n
        print(f"   {clave}: {n:,} observaciones")
    print(f"Observaciones ópticas: {n1:,} | radar: {n2:,}")


# ------------------------------------------------------------------ incremental
def ultima_fecha(carpeta, prefijo):
    archivos = sorted(glob.glob(os.path.join(carpeta, f"{prefijo}_*.parquet")))
    if not archivos:
        return None
    return pd.read_parquet(archivos[-1], columns=["FECHA"])["FECHA"].max()


def _tramos(ini, fin, dias):
    """Divide [ini, fin) en tramos de `dias` días (consultas getInfo pequeñas)."""
    t = pd.Timestamp(ini)
    fin = pd.Timestamp(fin)
    while t < fin:
        u = min(t + pd.Timedelta(days=dias), fin)
        yield t.strftime("%Y-%m-%d"), u.strftime("%Y-%m-%d")
        t = u


def _consulta(lote, tipo, sensor, ini, fin, nivel=0):
    """getInfo de un lote de celdas; si GEE rechaza la consulta (más de 5 000 elementos o
    tiempo de espera) se parte el lote a la mitad y se reintenta. Si el rechazo es por
    cuota se detiene todo (partir el lote sólo gastaría más cuota)."""
    fc = ug.a_feature_collection(lote)
    region = _region(fc)
    escala = config.ESCALA_INCREMENTAL_M
    try:
        if tipo == "radar":
            col = ug.coleccion_radar(region, ini, fin)
            return ug.obtener_directo(ug.reducir_coleccion(col, fc, BANDAS_RAD, "VV", escala), reintentos=2)
        col = ug.coleccion_optica(sensor, region, ini, fin, nubes_max=config.NUBES_MAX_ESCENA)
        return ug.obtener_directo(ug.reducir_coleccion(col, fc, BANDAS_OPT, "NDVI", escala), reintentos=2)
    except ug.CuotaAgotada:
        raise
    except Exception as e:
        if ug.es_error_cuota(e):
            raise ug.CuotaAgotada(str(e)[:300]) from e
        if len(lote) <= 10 or nivel > 6:
            print(f"   [!] {tipo} {sensor or ''} {ini}: se omite un lote de {len(lote)} celdas ({str(e)[:120]})", flush=True)
            return pd.DataFrame()
        m = len(lote) // 2
        return pd.concat([_consulta(lote.iloc[:m], tipo, sensor, ini, fin, nivel + 1),
                          _consulta(lote.iloc[m:], tipo, sensor, ini, fin, nivel + 1)], ignore_index=True)


def incremental(margen_dias, hilos=None):
    """Descarga SÓLO las escenas posteriores a lo que ya está guardado (sin Drive).

    Arranca en (última fecha guardada - margen_dias), porque GEE publica escenas con
    algunos días de retraso, y avanza hasta hoy en tramos de VENTANA_INCREMENTAL_DIAS.
    Las consultas por lote de celdas se hacen en paralelo. Lo ya guardado no se vuelve a
    pedir salvo ese margen; _guardar elimina duplicados. Óptico y radar llevan su propia
    última fecha. Se guarda tramo por tramo: si se corta, la siguiente corrida sigue.
    """
    from concurrent.futures import ThreadPoolExecutor
    hilos = hilos or config.GEE_HILOS
    ug.inicializar()
    malla = ug.cargar_malla()
    fin = (datetime.strptime(config.FECHA_FIN, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    inicios = {}
    for clave, carpeta, prefijo in [("opticas", config.DIR_OPTICAS, "opticas"), ("radar", config.DIR_RADAR, "radar")]:
        ult = ultima_fecha(carpeta, prefijo)
        if ult is None:
            raise SystemExit(f"No hay {clave} guardadas: ejecuta primero el modo 'historico' y 'consolidar'.")
        inicios[clave] = (pd.Timestamp(ult) - pd.Timedelta(days=margen_dias)).strftime("%Y-%m-%d")
        print(f"   {clave}: última fecha guardada {pd.Timestamp(ult):%Y-%m-%d}")
        if (pd.Timestamp(fin) - pd.Timestamp(ult)).days > 400:
            print(f"   [!] {clave}: faltan más de 400 días; conviene 'historico' para los años completos.")
    print(f"Escenas nuevas: ópticas desde {inicios['opticas']}, radar desde {inicios['radar']}, hasta {fin} "
          f"({len(malla):,} celdas en lotes de {config.GEE_LOTE_CELDAS}, {hilos} consultas en paralelo, "
          f"escala {config.ESCALA_INCREMENTAL_M} m, escenas con menos de {config.NUBES_MAX_ESCENA:.0f}% de nubes)", flush=True)

    lotes = [malla.iloc[i:i + config.GEE_LOTE_CELDAS] for i in range(0, len(malla), config.GEE_LOTE_CELDAS)]
    total_o, total_r = 0, 0
    for t_ini, t_fin in _tramos(min(inicios.values()), fin, config.VENTANA_INCREMENTAL_DIAS):
        tareas = []
        if t_fin > inicios["opticas"]:
            ini_o = max(t_ini, inicios["opticas"])
            tareas += [(l, "opticas", s, ini_o, t_fin) for l in lotes for s in SENSORES_OPTICOS
                       if config.sensor_activo(s, ini_o, t_fin)]
        if t_fin > inicios["radar"]:
            ini_r = max(t_ini, inicios["radar"])
            tareas += [(l, "radar", None, ini_r, t_fin) for l in lotes]
        try:
            with ThreadPoolExecutor(hilos) as ex:
                res = list(ex.map(lambda a: (a[1], _consulta(*a)), tareas))
        except ug.CuotaAgotada as e:
            print(f"\n   [!] GEE rechazó las consultas por CUOTA ({str(e)[:160]}).\n"
                  f"       Se conserva todo lo guardado hasta {t_ini}. La cuota mensual se renueva el día 1;\n"
                  f"       vuelve a correr el modo diario entonces y seguirá desde aquí.", flush=True)
            break
        opt = [d for t, d in res if t == "opticas" and not d.empty]
        rad = [d for t, d in res if t == "radar" and not d.empty]
        n1 = _guardar(limpiar_opticas(pd.concat(opt), config.ESCALA_INCREMENTAL_M), config.DIR_OPTICAS, "opticas") if opt else 0
        n2 = _guardar(limpiar_radar(pd.concat(rad)), config.DIR_RADAR, "radar") if rad else 0
        total_o, total_r = total_o + n1, total_r + n2
        print(f"   {t_ini} a {t_fin}: ópticas {n1:,} | radar {n2:,}", flush=True)
    print(f"Observaciones ópticas recibidas: {total_o:,} | radar: {total_r:,} (incluye el margen de {margen_dias} días)")
    for clave, carpeta, prefijo in [("opticas", config.DIR_OPTICAS, "opticas"), ("radar", config.DIR_RADAR, "radar")]:
        ult = ultima_fecha(carpeta, prefijo)
        print(f"   {clave}: ahora llega hasta {pd.Timestamp(ult):%Y-%m-%d}")


if __name__ == "__main__":
    config.asegurar_carpetas()
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["historico", "consolidar", "incremental"])
    ap.add_argument("--dias", type=int, default=config.MARGEN_REPROCESO_DIAS,
                    help="incremental: días hacia atrás desde la última fecha guardada (escenas publicadas tarde)")
    ap.add_argument("--desde", type=int, help="histórico: primer año (por defecto el de config.FECHA_INICIO)")
    ap.add_argument("--hasta", type=int, help="histórico: último año (por defecto el año pasado)")
    ap.add_argument("--sensores", nargs="+", choices=SENSORES_OPTICOS + ["S1"])
    ap.add_argument("--todo", action="store_true", help="histórico: exportar aunque ya esté descargado")
    a = ap.parse_args()
    if a.modo == "historico":
        historico(a.desde, a.hasta, a.sensores, a.todo)
    elif a.modo == "consolidar":
        consolidar()
    else:
        incremental(a.dias)
