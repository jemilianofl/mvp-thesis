"""
Inventario de los datos que ya están en disco (no descarga nada ni usa Google Earth Engine).

Dice qué hay de cada fuente (sensores, años, celdas, rango de fechas), cuántas celdas de
la malla recortada a la península tienen observaciones y qué pasos del pipeline se pueden
correr con lo que hay.

Uso (desde Codigo_v2/):
    python inventario_datos.py
"""
import glob
import os
import re

import pandas as pd

import config


def _rango(f):
    return f"{f.min():%Y-%m-%d} a {f.max():%Y-%m-%d}" if len(f) else "—"


def main():
    print(f"Carpeta de datos: {config.DIR_DATOS}\n")
    ok = {}

    # ---------------------------------------------------------------- malla
    ids_malla = set()
    if os.path.exists(config.RUTA_MALLA):
        import geopandas as gpd
        m = gpd.read_file(config.RUTA_MALLA)
        ids_malla = set(m["ID_POLIGONO"].astype(str))
        recortada = "FRAC_TIERRA" in m.columns
        print(f"[malla] {len(m):,} celdas -> {'recortada a la península' if recortada else 'VERSIÓN ANTERIOR (rectángulo)'}")
        if not recortada:
            print("        Ejecuta: python ../Codigo/00b_generador_malla.py")
    else:
        print("[malla] NO EXISTE. Ejecuta: python ../Codigo/00b_generador_malla.py")

    # ---------------------------------------------------------------- CSV de Drive
    csv = glob.glob(os.path.join(config.DIR_DESCARGAS_GEE, "obs_*.csv"))
    if csv:
        nombres = [re.match(r"obs_(\w+?)_(\d{4})_lote(\d+)", os.path.basename(f)) for f in csv]
        df = pd.DataFrame([n.groups() for n in nombres if n], columns=["SENSOR", "ANIO", "LOTE"])
        print(f"\n[CSV de GEE sin consolidar] {len(csv):,} archivos en {config.DIR_DESCARGAS_GEE}")
        if len(df):
            print(df.groupby("SENSOR")["ANIO"].agg(lambda s: f"{s.min()}-{s.max()} ({s.nunique()} años)").to_string())
    else:
        print(f"\n[CSV de GEE sin consolidar] ninguno en {config.DIR_DESCARGAS_GEE}")

    # ---------------------------------------------------------------- ópticas y radar
    for nombre, carpeta, prefijo in [("ópticas", config.DIR_OPTICAS, "opticas"), ("radar", config.DIR_RADAR, "radar")]:
        archivos = sorted(glob.glob(os.path.join(carpeta, f"{prefijo}_*.parquet")))
        if not archivos:
            print(f"\n[{nombre}] sin parquet en {carpeta}")
            ok[prefijo] = False
            continue
        cols = ["ID_POLIGONO", "FECHA"] + (["SENSOR"] if prefijo == "opticas" else [])
        d = pd.concat([pd.read_parquet(f, columns=cols) for f in archivos], ignore_index=True)
        d["FECHA"] = pd.to_datetime(d["FECHA"])
        d["ID_POLIGONO"] = d["ID_POLIGONO"].astype(str)
        dentro = d["ID_POLIGONO"].isin(ids_malla) if ids_malla else pd.Series(True, index=d.index)
        print(f"\n[{nombre}] {len(d):,} registros, {d['ID_POLIGONO'].nunique():,} celdas, {_rango(d['FECHA'])}")
        if ids_malla:
            print(f"        dentro de la península: {d.loc[dentro, 'ID_POLIGONO'].nunique():,} de {len(ids_malla):,} celdas "
                  f"({100 * dentro.mean():.0f} % de los registros)")
        if prefijo == "opticas":
            t = d.groupby([d["FECHA"].dt.year.rename("AÑO"), "SENSOR"]).size().unstack(fill_value=0)
            print(t.to_string())
        ok[prefijo] = True

    # ---------------------------------------------------------------- clima y físicas
    ruta_c = os.path.join(config.DIR_CLIMA, "clima_diario_estaciones.parquet")
    ruta_e = os.path.join(config.DIR_CLIMA, "estaciones.parquet")
    if os.path.exists(ruta_c) and os.path.exists(ruta_e):
        c = pd.read_parquet(ruta_c, columns=["ESTACION", "FECHA"])
        print(f"\n[clima] {c['ESTACION'].nunique()} estaciones, {_rango(pd.to_datetime(c['FECHA']))}")
        ok["clima"] = True
    else:
        print("\n[clima] falta clima_diario_estaciones.parquet o estaciones.parquet -> correr 01e_clima_diario.py")
        ok["clima"] = False
    ruta_f = os.path.join(config.DIR_FISICAS, "variables_fisicas.parquet")
    print(f"\n[variables físicas] {'sí' if os.path.exists(ruta_f) else 'no (opcional; 02d las calcula con GEE)'}")

    # ---------------------------------------------------------------- resultados previos
    for nombre, ruta in [("serie integrada", os.path.join(config.DIR_SERIES, "serie_observaciones.parquet")),
                         ("detecciones", os.path.join(config.DIR_DETECCION, "detecciones.parquet")),
                         ("modelo LSTM", os.path.join(config.DIR_MODELO, "modelo_lstm.keras")),
                         ("historial para la app", config.RUTA_APP_OBS)]:
        print(f"[{nombre}] {'sí' if os.path.exists(ruta) else 'no'}")

    # ---------------------------------------------------------------- qué se puede correr
    print("\n" + "=" * 60)
    if (ok.get("opticas") or csv) and ok.get("clima"):
        print("Con lo que tienes YA puedes correr el modelo completo sin descargar nada:")
        print("    cd ../Codigo")
        print("    python orquestador_global.py local")
        if not ok.get("radar"):
            print("  (sin radar: RADAR_VV/VH quedarán imputados; funciona pero conviene mencionarlo)")
    else:
        print("Faltan datos mínimos: se necesitan observaciones ópticas (CSV o parquet) y clima.")


if __name__ == "__main__":
    main()
